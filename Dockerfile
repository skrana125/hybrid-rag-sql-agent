FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

COPY pyproject.toml ./
# Swap [openai] for [google] or [ollama] to match your LLM_PROVIDER
RUN pip install --no-cache-dir ".[openai]"

COPY src ./src
COPY data ./data

EXPOSE 8000
CMD ["sh", "-c", "test -f data/lakehouse.duckdb || python data/seed_db.py && uvicorn api:app --host 0.0.0.0 --port 8000"]