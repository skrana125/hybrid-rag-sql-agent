import logging
import time
import uuid
from contextlib import asynccontextmanager

import duckdb
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from agent import build_agent_graph
from config import ALLOWED_TABLES, DOCS_DIR, DUCKDB_PATH, QDRANT_COLLECTION
from ingest import ingest_documents
from retrieval import RetrievalMode, get_qdrant_client

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("hybrid-rag-sql-agent")

agent_graph = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global agent_graph
    agent_graph = build_agent_graph()
    logger.info("Compiled LangGraph agent successfully.")
    yield


app = FastAPI(title="Hybrid-RAG & Text-to-SQL Agentic Assistant", version="0.1.0", lifespan=lifespan)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    retrieval_mode: RetrievalMode = "hybrid_rerank"


class QueryResponse(BaseModel):
    request_id: str
    question: str
    route: str
    retrieval_mode: str
    answer: str
    citations: list[str]
    contexts: list[dict]
    sql_query: str
    sql_rows: list[dict]
    sql_error: str
    sql_attempts: int
    latency_ms: float
    stage_timings_ms: dict[str, float]


@app.get("/health")
def health():
    qdrant_ok = False
    doc_chunks = 0
    try:
        client = get_qdrant_client()
        if client.collection_exists(QDRANT_COLLECTION):
            doc_chunks = client.count(collection_name=QDRANT_COLLECTION).count
        qdrant_ok = True
    except Exception as exc:
        logger.warning("Qdrant health check failed: %s", exc)

    duckdb_ok = False
    tables: list[str] = []
    try:
        con = duckdb.connect(DUCKDB_PATH, read_only=True)
        tables = [r[0] for r in con.execute("SHOW TABLES").fetchall()]
        con.close()
        duckdb_ok = True
    except Exception as exc:
        logger.warning("DuckDB health check failed: %s", exc)

    return {
        "status": "ok" if (qdrant_ok and duckdb_ok) else "degraded",
        "qdrant_connected": qdrant_ok,
        "indexed_chunks": doc_chunks,
        "duckdb_connected": duckdb_ok,
        "tables": [t for t in tables if t in ALLOWED_TABLES],
    }


@app.post("/ingest")
def trigger_ingest():
    try:
        count = ingest_documents(DOCS_DIR, recreate=True)
        return {"status": "indexed", "collection": QDRANT_COLLECTION, "chunks_indexed": count}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/query", response_model=QueryResponse)
def query_agent(req: QueryRequest):
    if agent_graph is None:
        raise HTTPException(status_code=503, detail="Agent graph not initialized.")

    req_id = uuid.uuid4().hex[:8]
    t0 = time.perf_counter()
    try:
        result = agent_graph.invoke(
            {
                "question": req.question,
                "retrieval_mode": req.retrieval_mode,
                "route": "docs",
                "doc_contexts": [],
                "sql_query": "",
                "sql_error": "",
                "sql_attempts": 0,
                "sql_columns": [],
                "sql_rows": [],
                "answer": "",
                "stage_timings_ms": {},
            }
        )
    except Exception as exc:
        logger.exception("[%s] Query execution failed", req_id)
        text = str(exc)
        if "RESOURCE_EXHAUSTED" in text or "429" in text:
            raise HTTPException(
                status_code=429,
                detail="LLM quota exhausted for all configured models. Retry later or add LLM_FALLBACK_MODELS.",
            ) from exc
        if "UNAVAILABLE" in text or "503" in text:
            raise HTTPException(
                status_code=503, detail="The LLM service is temporarily unavailable. Please retry."
            ) from exc
        raise HTTPException(status_code=500, detail=text) from exc

    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    citations = sorted({c["source"] for c in result.get("doc_contexts", [])})

    logger.info(
        "[%s] route=%s mode=%s sql_attempts=%d latency_ms=%.1f",
        req_id,
        result["route"],
        req.retrieval_mode,
        result.get("sql_attempts", 0),
        latency_ms,
    )

    return QueryResponse(
        request_id=req_id,
        question=req.question,
        route=result["route"],
        retrieval_mode=req.retrieval_mode,
        answer=result["answer"],
        citations=citations,
        contexts=result.get("doc_contexts", []),
        sql_query=result.get("sql_query", ""),
        sql_rows=result.get("sql_rows", []),
        sql_error=result.get("sql_error", ""),
        sql_attempts=result.get("sql_attempts", 0),
        latency_ms=latency_ms,
        stage_timings_ms=result.get("stage_timings_ms", {}),
    )