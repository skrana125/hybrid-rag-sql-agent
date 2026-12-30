import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "tech_docs")
# When set, Qdrant runs embedded on this folder (no server/Docker) and QDRANT_URL is ignored.
_qdrant_path = os.getenv("QDRANT_PATH", "").strip()
QDRANT_PATH = str(BASE_DIR / _qdrant_path) if _qdrant_path and not Path(_qdrant_path).is_absolute() else _qdrant_path

DENSE_MODEL = os.getenv("DENSE_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
SPARSE_MODEL = os.getenv("SPARSE_MODEL", "Qdrant/bm25")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")

def _resolve(value: str) -> Path:
    """Resolve relative paths against the project root so the cwd doesn't matter."""
    p = Path(value)
    return p if p.is_absolute() else BASE_DIR / p


DUCKDB_PATH = str(_resolve(os.getenv("DUCKDB_PATH", "data/lakehouse.duckdb")))
DOCS_DIR = _resolve(os.getenv("DOCS_DIR", "data/docs"))

ALLOWED_TABLES = frozenset({"silver_events", "gold_category_metrics", "gold_anomaly_alerts"})
MAX_SQL_LIMIT = int(os.getenv("MAX_SQL_LIMIT", "100"))
MAX_SQL_RETRIES = int(os.getenv("MAX_SQL_RETRIES", "2"))

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai").lower()
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
# Comma-separated models tried in order if LLM_MODEL keeps failing (e.g. 503 on preview models).
LLM_FALLBACK_MODELS = [m.strip() for m in os.getenv("LLM_FALLBACK_MODELS", "").split(",") if m.strip()]
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "60"))
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "2"))


def message_text(message) -> str:
    """Flatten a chat message's content; Gemini 3.x returns a list of content blocks."""
    content = message.content
    if isinstance(content, str):
        return content.strip()
    parts = [b if isinstance(b, str) else b.get("text", "") for b in content if isinstance(b, (str, dict))]
    return "".join(parts).strip()


def _build_llm(model: str, temperature: float):
    if LLM_PROVIDER == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model, temperature=temperature, timeout=LLM_TIMEOUT, max_retries=LLM_MAX_RETRIES)
    if LLM_PROVIDER == "google_genai":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model, temperature=temperature, timeout=LLM_TIMEOUT, max_retries=LLM_MAX_RETRIES
        )
    if LLM_PROVIDER == "ollama":
        from langchain_ollama import ChatOllama

        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        return ChatOllama(model=model, base_url=base_url, temperature=temperature)
    raise ValueError(f"Unsupported LLM_PROVIDER={LLM_PROVIDER!r}. Use openai, google_genai, or ollama.")


def get_llm(temperature: float = 0.0):
    """Lazy provider factory (only the SDK you use is imported) with optional model fallbacks."""
    primary = _build_llm(LLM_MODEL, temperature)
    if not LLM_FALLBACK_MODELS:
        return primary
    return primary.with_fallbacks([_build_llm(m, temperature) for m in LLM_FALLBACK_MODELS])