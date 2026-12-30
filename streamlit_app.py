import os

import httpx
import pandas as pd
import streamlit as st

DEFAULT_API_URL = os.getenv("API_URL", "http://localhost:8000")
MODES = ["hybrid_rerank", "hybrid", "dense", "bm25"]
EXAMPLES = [
    "What triggers an anomaly alert according to the runbook?",
    "How many purchase events exist in silver_events?",
    "Count anomaly alerts by alert_reason, sorted descending.",
    "What is the amount threshold for alerts, and how many Silver events meet or exceed it?",
]

st.set_page_config(page_title="Hybrid RAG + SQL agent", page_icon=":material/database_search:", layout="wide")

if "messages" not in st.session_state:
    st.session_state.messages = []


def api_call(method: str, path: str, **kwargs) -> dict:
    url = f"{st.session_state.api_url.rstrip('/')}{path}"
    resp = httpx.request(method, url, timeout=kwargs.pop("timeout", 120), **kwargs)
    resp.raise_for_status()
    return resp.json()


def render_details(result: dict) -> None:
    """Show the evidence behind an answer: SQL, rows, retrieved docs, timings."""
    cols = st.columns(4)
    cols[0].metric("Route", result["route"])
    cols[1].metric("Latency", f"{result['latency_ms'] / 1000:.1f} s")
    cols[2].metric("SQL attempts", result["sql_attempts"])
    cols[3].metric("Doc chunks", len(result["contexts"]))

    if result["citations"]:
        st.caption("Sources: " + ", ".join(f"`{c}`" for c in result["citations"]))

    if result["sql_query"]:
        with st.expander("Generated SQL", icon=":material/code:"):
            st.code(result["sql_query"], language="sql")
            if result["sql_error"]:
                st.error(result["sql_error"], title="SQL error")
            elif result["sql_rows"]:
                st.dataframe(pd.DataFrame(result["sql_rows"]), alt="SQL result rows")
            else:
                st.info("Query returned no rows.")

    if result["contexts"]:
        with st.expander("Retrieved documentation", icon=":material/description:"):
            for c in result["contexts"]:
                st.markdown(f"**{c['source']}** · {c['section']} · score `{c['score']}`")
                st.text(c["text"])

    with st.expander("Stage timings", icon=":material/timer:"):
        st.json(result["stage_timings_ms"])


with st.sidebar:
    st.header("Settings")
    st.text_input("Backend URL", value=DEFAULT_API_URL, key="api_url")
    st.selectbox("Retrieval mode", MODES, key="retrieval_mode")

    if st.button("Check backend health", width="stretch", icon=":material/monitor_heart:"):
        try:
            health = api_call("GET", "/health", timeout=10)
            (st.success if health["status"] == "ok" else st.warning)(
                f"Status: {health['status']}",
                title="Backend",
            )
            st.write(
                {
                    "qdrant_connected": health["qdrant_connected"],
                    "indexed_chunks": health["indexed_chunks"],
                    "duckdb_connected": health["duckdb_connected"],
                    "tables": health["tables"],
                }
            )
        except httpx.HTTPError as exc:
            st.error(str(exc), title="Backend unreachable")

    if st.button("Re-index documents", width="stretch", icon=":material/refresh:"):
        with st.spinner("Indexing docs into Qdrant..."):
            try:
                out = api_call("POST", "/ingest", timeout=600)
                st.success(f"{out['chunks_indexed']} chunks in `{out['collection']}`")
            except httpx.HTTPError as exc:
                st.error(str(exc), title="Ingest failed")

    if st.button("Clear chat", width="stretch", icon=":material/delete:"):
        st.session_state.messages = []
        st.rerun()

st.title("Hybrid RAG + text-to-SQL agent")
st.caption("Ask about lakehouse docs, live table data, or both.")

if not st.session_state.messages:
    st.write("Try an example:")
    picked = st.pills("Examples", EXAMPLES, label_visibility="collapsed", key="example_pick")
else:
    picked = None

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("result"):
            render_details(msg["result"])

question = st.chat_input("Ask a question...") or picked

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                result = api_call(
                    "POST",
                    "/query",
                    json={"question": question, "retrieval_mode": st.session_state.retrieval_mode},
                )
            except httpx.HTTPStatusError as exc:
                result = None
                status = exc.response.status_code
                try:
                    detail = exc.response.json().get("detail", exc.response.text)
                except ValueError:
                    detail = exc.response.text
                if status in (429, 503):
                    st.warning(detail, title="Model unavailable", icon=":material/hourglass_top:")
                else:
                    st.error(detail, title=f"Backend error {status}")
            except httpx.HTTPError as exc:
                result = None
                st.error(str(exc), title="Cannot reach backend")

        if result:
            st.markdown(result["answer"])
            render_details(result)
            st.session_state.messages.append(
                {"role": "assistant", "content": result["answer"], "result": result}
            )
