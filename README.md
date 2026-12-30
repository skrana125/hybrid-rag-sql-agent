# Hybrid-RAG & Text-to-SQL Agentic Assistant

Containerized FastAPI microservice combining **Qdrant hybrid retrieval** (dense embeddings + BM25 sparse vectors fused via Reciprocal Rank Fusion and cross-encoder reranking) with **schema-aware Text-to-SQL** over DuckDB, protected by `sqlglot` AST guardrails and automatic error-recovery retries.

Pairs with [`realtime-medallion-lakehouse`](https://github.com/<your-username>/realtime-medallion-lakehouse) by importing its Silver and Gold Delta tables into DuckDB.

## Architecture

```mermaid
flowchart LR
    U[Client / curl] --> API[FastAPI Service]
    API --> R[LangGraph Router]
    R -->|docs / hybrid| RET[Qdrant Hybrid Search\nDense + BM25 RRF + Rerank]
    R -->|sql| GEN[Schema-Aware\nText-to-SQL Generator]
    RET -->|hybrid| GEN
    GEN --> G[sqlglot AST Guardrail\nRead-Only, Allowlist, LIMIT]
    G -->|valid| DB[(DuckDB\nSilver & Gold Tables)]
    G -->|error / retry| GEN
    DB --> SYN[Grounded Synthesizer\nwith Citations]
    RET -->|docs| SYN
    SYN --> API
```

## Quick Start

```bash
cp .env.example .env       # Set LLM_PROVIDER=openai | google_genai | ollama
python data/seed_db.py     # Or add --from-lakehouse ../realtime-medallion-lakehouse/lakehouse_data
docker compose up --build -d
curl -X POST http://localhost:8000/ingest
```

### Web UI (Streamlit)

```bash
pip install -e ".[ui]"
streamlit run streamlit_app.py     # set API_URL if the backend isn't at http://localhost:8000
```

The chat UI shows each answer with its route, generated SQL and result rows, retrieved doc chunks, and stage timings. The sidebar switches the retrieval mode, checks backend health, and re-indexes the docs.

### Example Query

```bash
curl -s http://localhost:8000/query -H "Content-Type: application/json" \
  -d '{"question": "What triggers an anomaly alert and how many occurred per category?", "retrieval_mode": "hybrid_rerank"}' | python -m json.tool
```

## Evaluation (Ragas v0.4.x + SQL Execution Accuracy)

Evaluated on 30 benchmark questions (`eval/benchmark.json`: 12 docs, 14 SQL, 4 hybrid) using `ragas.metrics.collections` (`Faithfulness`, `ContextPrecision`) and deterministic DuckDB execution-match grading:

```bash
pytest -v                                                  # guardrail tests, no API keys needed
python eval/run_eval.py --limit 4 --modes hybrid_rerank    # quick smoke test
python eval/run_eval.py --modes dense,bm25,hybrid,hybrid_rerank
python eval/run_eval.py --skip-ragas                       # SQL accuracy only, no judge calls
```

The judge runs on `LLM_PROVIDER` / `LLM_MODEL` (OpenAI, Gemini via its OpenAI-compatible endpoint, or Ollama) and needs the `openai` package.

| Retrieval Mode | Faithfulness | Context Precision | SQL Exec Accuracy | RAG n | SQL n |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `dense` | `<fill>` | `<fill>` | `<fill>` | 16 | 18 |
| `bm25` | `<fill>` | `<fill>` | `<fill>` | 16 | 18 |
| `hybrid` | `<fill>` | `<fill>` | `<fill>` | 16 | 18 |
| `hybrid_rerank` | `<fill>` | `<fill>` | `<fill>` | 16 | 18 |

*Judge model:* `<LLM_PROVIDER / LLM_MODEL>`

## Safety & Guardrails
* AST-level SQL validation via `sqlglot` allows a single read-only `SELECT`/`UNION` query only.
* Strict table allowlist (`silver_events`, `gold_category_metrics`, `gold_anomaly_alerts`); external schemas and file-reading table functions (`read_parquet`, `read_csv_auto`, `glob`) are blocked; `LIMIT` is injected or capped.
* DuckDB connections are opened with `read_only=True` at query time.