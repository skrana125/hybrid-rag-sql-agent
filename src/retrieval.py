from functools import lru_cache
from typing import Literal

from fastembed import SparseTextEmbedding, TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from qdrant_client import QdrantClient, models

from config import (
    DENSE_MODEL,
    QDRANT_COLLECTION,
    QDRANT_PATH,
    QDRANT_URL,
    RERANKER_MODEL,
    SPARSE_MODEL,
)

RetrievalMode = Literal["dense", "bm25", "hybrid", "hybrid_rerank"]


@lru_cache(maxsize=1)
def get_qdrant_client() -> QdrantClient:
    if QDRANT_PATH:
        return QdrantClient(path=QDRANT_PATH)
    return QdrantClient(url=QDRANT_URL)


@lru_cache(maxsize=1)
def get_dense_model() -> TextEmbedding:
    return TextEmbedding(model_name=DENSE_MODEL)


@lru_cache(maxsize=1)
def get_sparse_model() -> SparseTextEmbedding:
    return SparseTextEmbedding(model_name=SPARSE_MODEL)


@lru_cache(maxsize=1)
def get_reranker() -> TextCrossEncoder:
    return TextCrossEncoder(model_name=RERANKER_MODEL)


def _format_points(points) -> list[dict]:
    results = []
    for p in points:
        payload = p.payload or {}
        results.append(
            {
                "score": round(float(p.score), 4),
                "source": payload.get("source", "unknown"),
                "section": payload.get("section", "General"),
                "chunk_id": payload.get("chunk_id", -1),
                "text": payload.get("text", ""),
            }
        )
    return results


def retrieve_docs(query: str, mode: RetrievalMode = "hybrid_rerank", top_k: int = 5) -> list[dict]:
    client = get_qdrant_client()

    if mode == "dense":
        q_dense = next(get_dense_model().embed([query])).tolist()
        resp = client.query_points(
            collection_name=QDRANT_COLLECTION,
            query=q_dense,
            using="dense",
            limit=top_k,
            with_payload=True,
        )
        return _format_points(resp.points)

    if mode == "bm25":
        q_sparse = next(get_sparse_model().embed([query]))
        resp = client.query_points(
            collection_name=QDRANT_COLLECTION,
            query=models.SparseVector(indices=q_sparse.indices.tolist(), values=q_sparse.values.tolist()),
            using="bm25",
            limit=top_k,
            with_payload=True,
        )
        return _format_points(resp.points)

    # hybrid or hybrid_rerank: fuse dense + BM25 using Reciprocal Rank Fusion
    candidate_k = max(top_k * 3, 12) if mode == "hybrid_rerank" else top_k
    q_dense = next(get_dense_model().embed([query])).tolist()
    q_sparse = next(get_sparse_model().embed([query]))

    resp = client.query_points(
        collection_name=QDRANT_COLLECTION,
        prefetch=[
            models.Prefetch(query=q_dense, using="dense", limit=candidate_k),
            models.Prefetch(
                query=models.SparseVector(indices=q_sparse.indices.tolist(), values=q_sparse.values.tolist()),
                using="bm25",
                limit=candidate_k,
            ),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=candidate_k,
        with_payload=True,
    )
    candidates = _format_points(resp.points)

    if mode == "hybrid" or len(candidates) <= 1:
        return candidates[:top_k]

    reranker = get_reranker()
    docs = [c["text"] for c in candidates]
    scores = list(reranker.rerank(query, docs))
    for item, score in zip(candidates, scores):
        item["score"] = round(float(score), 4)
    candidates.sort(key=lambda x: x["score"], reverse=True)
    return candidates[:top_k]