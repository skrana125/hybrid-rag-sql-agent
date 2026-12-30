import argparse
import asyncio
import json
import os
import statistics
import sys
from decimal import Decimal
from pathlib import Path

import duckdb
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import ContextPrecision, Faithfulness

# Allow importing modules from ../src when invoked directly
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from agent import build_agent_graph  # noqa: E402
from config import DUCKDB_PATH, LLM_MODEL, LLM_PROVIDER  # noqa: E402

GEMINI_OPENAI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


def build_ragas_judge(provider: str, model: str):
    """Builds a Ragas v0.4.x judge LLM using OpenAI-compatible AsyncOpenAI clients."""
    provider = provider.lower()
    if provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError("OPENAI_API_KEY is required when LLM_PROVIDER=openai")
        client = AsyncOpenAI(api_key=api_key)
    elif provider == "google_genai":
        api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise EnvironmentError("GOOGLE_API_KEY (or GEMINI_API_KEY) is required for google_genai")
        client = AsyncOpenAI(api_key=api_key, base_url=GEMINI_OPENAI_URL)
    elif provider == "ollama":
        base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        # Replace Docker-internal hostname automatically if running locally outside Docker
        if "host.docker.internal" in base and not Path("/.dockerenv").exists():
            base = "http://localhost:11434"
        client = AsyncOpenAI(api_key="ollama", base_url=f"{base}/v1")
    else:
        raise ValueError(f"Unsupported provider={provider!r}. Use openai, google_genai, or ollama.")

    return llm_factory(model, provider="openai", client=client, max_tokens=2048)


def _normalize_val(v):
    if isinstance(v, (float, Decimal)):
        return round(float(v), 2)
    if hasattr(v, "isoformat"):
        return v.isoformat()
    if isinstance(v, str):
        return v.strip().lower()
    return v


def _execute_rows(sql: str, db_path: str) -> list[tuple]:
    con = duckdb.connect(db_path, read_only=True)
    try:
        rows = con.execute(sql).fetchall()
        return [tuple(_normalize_val(v) for v in row) for row in rows]
    finally:
        con.close()


def check_sql_execution_accuracy(
    gt_sql: str, pred_sql: str, pred_error: str, db_path: str
) -> tuple[bool, str]:
    """Deterministic execution-match grading comparing normalized result tuples."""
    if pred_error or not pred_sql.strip():
        return False, f"SQL error: {pred_error or 'empty query'}"
    try:
        gt_rows = _execute_rows(gt_sql, db_path)
        pred_rows = _execute_rows(pred_sql, db_path)
    except duckdb.Error as exc:
        return False, f"Execution failed: {exc}"

    if "order by" in gt_sql.lower():
        matched = gt_rows == pred_rows
    else:
        matched = sorted(gt_rows, key=str) == sorted(pred_rows, key=str)

    if matched:
        return True, "ok"
    return False, f"expected={gt_rows[:3]} got={pred_rows[:3]}"


async def evaluate_mode(
    graph,
    benchmark: list[dict],
    mode: str,
    faithfulness_scorer: Faithfulness | None,
    cp_scorer: ContextPrecision | None,
    db_path: str,
    skip_ragas: bool,
) -> dict:
    faith_scores: list[float] = []
    cp_scores: list[float] = []
    sql_hits: list[int] = []
    details: list[dict] = []

    print(f"\n--- Evaluating retrieval_mode='{mode}' ({len(benchmark)} questions) ---")
    for item in benchmark:
        qid = item["id"]
        qtype = item["type"]
        question = item["question"]

        out = await asyncio.to_thread(
            graph.invoke,
            {
                "question": question,
                "retrieval_mode": mode,
                "route": "docs",
                "doc_contexts": [],
                "sql_query": "",
                "sql_error": "",
                "sql_attempts": 0,
                "sql_columns": [],
                "sql_rows": [],
                "answer": "",
                "stage_timings_ms": {},
            },
        )

        record = {
            "id": qid,
            "type": qtype,
            "predicted_route": out["route"],
            "sql_attempts": out.get("sql_attempts", 0),
        }

        # Ragas metrics on docs & hybrid questions
        if qtype in ("docs", "hybrid"):
            contexts = [c["text"] for c in out.get("doc_contexts", [])]
            if not contexts:
                f_val, cp_val = 0.0, 0.0
            elif skip_ragas:
                f_val, cp_val = None, None
            else:
                f_res = await faithfulness_scorer.ascore(
                    user_input=question,
                    response=out["answer"],
                    retrieved_contexts=contexts,
                )
                cp_res = await cp_scorer.ascore(
                    user_input=question,
                    reference=item["reference"],
                    retrieved_contexts=contexts,
                )
                f_val = float(f_res.value)
                cp_val = float(cp_res.value)

            if f_val is not None:
                faith_scores.append(f_val)
            if cp_val is not None:
                cp_scores.append(cp_val)
            record["faithfulness"] = f_val
            record["context_precision"] = cp_val

        # Deterministic SQL execution accuracy on sql & hybrid questions
        if qtype in ("sql", "hybrid"):
            ok, note = check_sql_execution_accuracy(
                gt_sql=item["ground_truth_sql"],
                pred_sql=out.get("sql_query", ""),
                pred_error=out.get("sql_error", ""),
                db_path=db_path,
            )
            sql_hits.append(1 if ok else 0)
            record["sql_match"] = ok
            record["sql_note"] = note
            record["predicted_sql"] = out.get("sql_query", "")

        details.append(record)
        summary = {k: v for k, v in record.items() if k not in ("id", "predicted_sql")}
        print(f"  [{qid}] route={out['route']:<6} {summary}")

    return {
        "mode": mode,
        "faithfulness": round(statistics.mean(faith_scores), 3) if faith_scores else None,
        "context_precision": round(statistics.mean(cp_scores), 3) if cp_scores else None,
        "sql_execution_accuracy": round(statistics.mean(sql_hits), 3) if sql_hits else None,
        "rag_samples": len(faith_scores),
        "sql_samples": len(sql_hits),
        "details": details,
    }


def print_markdown_table(summaries: list[dict]) -> None:
    print("\n## Benchmark Summary (copy into README.md)\n")
    print("| Retrieval Mode | Faithfulness | Context Precision | SQL Exec Accuracy | RAG n | SQL n |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for s in summaries:
        f_str = f"{s['faithfulness']:.3f}" if s["faithfulness"] is not None else "n/a"
        c_str = f"{s['context_precision']:.3f}" if s["context_precision"] is not None else "n/a"
        acc = s["sql_execution_accuracy"]
        q_str = f"{acc * 100:.1f}%" if acc is not None else "n/a"
        print(f"| `{s['mode']}` | {f_str} | {c_str} | {q_str} | {s['rag_samples']} | {s['sql_samples']} |")


async def async_main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Hybrid-RAG & Text-to-SQL with Ragas v0.4.x")
    parser.add_argument("--benchmark", default=str(ROOT_DIR / "eval" / "benchmark.json"))
    parser.add_argument(
        "--modes",
        default="dense,bm25,hybrid,hybrid_rerank",
        help="Comma-separated retrieval modes to compare",
    )
    parser.add_argument("--limit", type=int, default=0, help="Cap on benchmark items for smoke tests")
    parser.add_argument("--skip-ragas", action="store_true", help="Skip judge calls; score SQL only")
    parser.add_argument("--judge-provider", default=LLM_PROVIDER)
    parser.add_argument("--judge-model", default=LLM_MODEL)
    parser.add_argument("--out", default=str(ROOT_DIR / "eval" / "results.json"))
    args = parser.parse_args()

    benchmark = json.loads(Path(args.benchmark).read_text(encoding="utf-8"))
    if args.limit > 0:
        benchmark = benchmark[: args.limit]

    graph = build_agent_graph()
    faithfulness_scorer = None
    cp_scorer = None

    if not args.skip_ragas:
        judge_llm = build_ragas_judge(args.judge_provider, args.judge_model)
        faithfulness_scorer = Faithfulness(llm=judge_llm)
        cp_scorer = ContextPrecision(llm=judge_llm)

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    summaries = []
    for mode in modes:
        summaries.append(
            await evaluate_mode(
                graph=graph,
                benchmark=benchmark,
                mode=mode,
                faithfulness_scorer=faithfulness_scorer,
                cp_scorer=cp_scorer,
                db_path=DUCKDB_PATH,
                skip_ragas=args.skip_ragas,
            )
        )

    print_markdown_table(summaries)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(f"\nSaved detailed report to {out_path}")


if __name__ == "__main__":
    asyncio.run(async_main())