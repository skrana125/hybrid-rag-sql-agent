import time
from decimal import Decimal
from typing import Literal, TypedDict

import duckdb
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from config import (
    ALLOWED_TABLES,
    DUCKDB_PATH,
    MAX_SQL_LIMIT,
    MAX_SQL_RETRIES,
    get_llm,
    message_text,
)
from retrieval import RetrievalMode, retrieve_docs
from sql_guardrails import SQLGuardrailError, validate_sql


class AgentState(TypedDict):
    question: str
    retrieval_mode: RetrievalMode
    route: Literal["docs", "sql", "hybrid"]
    doc_contexts: list[dict]
    sql_query: str
    sql_error: str
    sql_attempts: int
    sql_columns: list[str]
    sql_rows: list[dict]
    answer: str
    stage_timings_ms: dict[str, float]


def _json_safe(val):
    if isinstance(val, Decimal):
        return float(val)
    if hasattr(val, "isoformat"):
        return val.isoformat()
    return val


def get_schema_context(db_path: str = DUCKDB_PATH) -> str:
    con = duckdb.connect(db_path, read_only=True)
    try:
        blocks = []
        for table in sorted(ALLOWED_TABLES):
            cols = con.execute(f"DESCRIBE {table}").fetchall()
            col_lines = ", ".join(f"{c[0]} ({c[1]})" for c in cols)
            sample = con.execute(f"SELECT * FROM {table} LIMIT 2").fetchall()
            col_names = [c[0] for c in cols]
            sample_dicts = [{k: _json_safe(v) for k, v in zip(col_names, row)} for row in sample]
            blocks.append(f"Table: {table}\nColumns: {col_lines}\nSample rows: {sample_dicts}")
        return "\n\n".join(blocks)
    finally:
        con.close()


def execute_sql_readonly(sql: str, db_path: str = DUCKDB_PATH) -> tuple[list[str], list[dict]]:
    con = duckdb.connect(db_path, read_only=True)
    try:
        rel = con.execute(sql)
        cols = [d[0] for d in rel.description]
        rows = [{k: _json_safe(v) for k, v in zip(cols, r)} for r in rel.fetchall()]
        return cols, rows
    finally:
        con.close()


def route_query(state: AgentState) -> dict:
    t0 = time.perf_counter()
    llm = get_llm(temperature=0.0)
    resp = llm.invoke(
        [
            SystemMessage(
                content=(
                    "Classify the user question into exactly ONE word:\n"
                    "- docs: schema explanation, SLA definitions, alert rules, runbook steps\n"
                    "- sql: counts, sums, averages, rankings, filters, or lookups on table rows\n"
                    "- hybrid: needs BOTH docs (rules/definitions/runbook) AND live SQL numbers\n"
                    "Reply with only: docs, sql, or hybrid."
                )
            ),
            HumanMessage(content=state["question"]),
        ]
    )
    words = message_text(resp).lower().split()
    label = words[0].strip(".,:") if words else ""
    if label not in ("docs", "sql", "hybrid"):
        q = state["question"].lower()
        has_data = any(w in q for w in ("how many", "count", "sum", "top", "average", "avg", "max", "list", "show"))
        has_doc = any(w in q for w in ("rule", "sla", "runbook", "trigger", "define", "what is", "why", "schema"))
        label = "hybrid" if (has_data and has_doc) else ("sql" if has_data else "docs")

    timings = dict(state.get("stage_timings_ms", {}))
    timings["route_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return {"route": label, "stage_timings_ms": timings}


def node_retrieve_docs(state: AgentState) -> dict:
    t0 = time.perf_counter()
    contexts = retrieve_docs(state["question"], mode=state["retrieval_mode"], top_k=5)
    timings = dict(state.get("stage_timings_ms", {}))
    timings["retrieve_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return {"doc_contexts": contexts, "stage_timings_ms": timings}


def node_generate_sql(state: AgentState) -> dict:
    t0 = time.perf_counter()
    schema_ctx = get_schema_context()
    retry_note = ""
    if state.get("sql_error"):
        retry_note = (
            f"\nPrevious SQL failed:\n{state.get('sql_query', '')}\n"
            f"Error: {state['sql_error']}\nFix the query."
        )

    llm = get_llm(temperature=0.0)
    resp = llm.invoke(
        [
            SystemMessage(
                content=(
                    "You are a DuckDB SQL generator. Return ONLY a single valid read-only SELECT query "
                    f"(no explanation, no comments, LIMIT <= {MAX_SQL_LIMIT}). "
                    f"Use ONLY these tables: {sorted(ALLOWED_TABLES)}.\n\n{schema_ctx}{retry_note}"
                )
            ),
            HumanMessage(content=state["question"]),
        ]
    )
    timings = dict(state.get("stage_timings_ms", {}))
    timings["sql_gen_ms"] = round(timings.get("sql_gen_ms", 0.0) + (time.perf_counter() - t0) * 1000, 1)
    return {"sql_query": message_text(resp), "stage_timings_ms": timings}


def node_validate_and_execute_sql(state: AgentState) -> dict:
    t0 = time.perf_counter()
    attempts = state.get("sql_attempts", 0) + 1
    timings = dict(state.get("stage_timings_ms", {}))

    try:
        safe_sql = validate_sql(state["sql_query"])
        cols, rows = execute_sql_readonly(safe_sql)
        timings["sql_exec_ms"] = round(timings.get("sql_exec_ms", 0.0) + (time.perf_counter() - t0) * 1000, 1)
        return {
            "sql_query": safe_sql,
            "sql_columns": cols,
            "sql_rows": rows,
            "sql_error": "",
            "sql_attempts": attempts,
            "stage_timings_ms": timings,
        }
    except (SQLGuardrailError, duckdb.Error) as exc:
        timings["sql_exec_ms"] = round(timings.get("sql_exec_ms", 0.0) + (time.perf_counter() - t0) * 1000, 1)
        return {
            "sql_columns": [],
            "sql_rows": [],
            "sql_error": str(exc),
            "sql_attempts": attempts,
            "stage_timings_ms": timings,
        }


def node_synthesize(state: AgentState) -> dict:
    t0 = time.perf_counter()
    parts = [f"Question: {state['question']}"]

    if state.get("doc_contexts"):
        formatted = "\n\n".join(
            f"[{c['source']} | Section: {c['section']}]\n{c['text']}"
            for c in state["doc_contexts"]
        )
        parts.append(f"Retrieved Documentation:\n{formatted}")

    if state.get("sql_query") and state["route"] in ("sql", "hybrid"):
        if state.get("sql_error"):
            parts.append(f"SQL Error (after {state.get('sql_attempts', 0)} attempts): {state['sql_error']}")
        else:
            parts.append(
                f"Executed SQL:\n{state['sql_query']}\n"
                f"SQL Results ({len(state.get('sql_rows', []))} rows): {state.get('sql_rows', [])[:30]}"
            )

    llm = get_llm(temperature=0.0)
    resp = llm.invoke(
        [
            SystemMessage(
                content=(
                    "Answer the question strictly using the provided documentation and/or SQL results. "
                    "Cite documentation sources in brackets like [lakehouse_schema.md]. "
                    "Never invent numbers or claim facts missing from the provided evidence."
                )
            ),
            HumanMessage(content="\n\n".join(parts)),
        ]
    )
    timings = dict(state.get("stage_timings_ms", {}))
    timings["synthesize_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return {"answer": message_text(resp), "stage_timings_ms": timings}


def _route_after_classifier(state: AgentState) -> str:
    return "generate_sql" if state["route"] == "sql" else "retrieve_docs"


def _route_after_retrieve(state: AgentState) -> str:
    return "generate_sql" if state["route"] == "hybrid" else "synthesize"


def _route_after_sql(state: AgentState) -> str:
    if state.get("sql_error") and state.get("sql_attempts", 0) < MAX_SQL_RETRIES:
        return "generate_sql"
    return "synthesize"


def build_agent_graph():
    graph = StateGraph(AgentState)
    graph.add_node("route_query", route_query)
    graph.add_node("retrieve_docs", node_retrieve_docs)
    graph.add_node("generate_sql", node_generate_sql)
    graph.add_node("validate_and_execute_sql", node_validate_and_execute_sql)
    graph.add_node("synthesize", node_synthesize)

    graph.add_edge(START, "route_query")
    graph.add_conditional_edges("route_query", _route_after_classifier)
    graph.add_conditional_edges("retrieve_docs", _route_after_retrieve)
    graph.add_edge("generate_sql", "validate_and_execute_sql")
    graph.add_conditional_edges("validate_and_execute_sql", _route_after_sql)
    graph.add_edge("synthesize", END)
    return graph.compile()