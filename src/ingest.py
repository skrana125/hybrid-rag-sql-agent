import argparse
import re
import uuid
from pathlib import Path

from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import models

from config import DENSE_MODEL, DOCS_DIR, QDRANT_COLLECTION, SPARSE_MODEL
from retrieval import get_qdrant_client


def chunk_markdown(text: str, source: str, max_chars: int = 800, overlap: int = 120) -> list[dict]:
    """Splits markdown by section headings while preserving heading context."""
    sections = re.split(r"(?m)^(?=#{1,3}\s+)", text)
    chunks: list[dict] = []
    chunk_id = 0

    for sec in sections:
        sec = sec.strip()
        if not sec:
            continue
        lines = sec.splitlines()
        heading = lines[0].lstrip("#").strip() if lines[0].startswith("#") else "General"
        body = "\n".join(lines[1:]).strip() if lines[0].startswith("#") else sec
        if not body:
            continue

        start = 0
        while start < len(body):
            piece = body[start : start + max_chars].strip()
            if piece:
                chunks.append(
                    {
                        "chunk_id": chunk_id,
                        "source": source,
                        "section": heading,
                        "text": f"[{heading}]\n{piece}",
                    }
                )
                chunk_id += 1
            if start + max_chars >= len(body):
                break
            start += max(max_chars - overlap, 1)

    return chunks


def load_chunks_from_dir(docs_dir: Path) -> list[dict]:
    all_chunks: list[dict] = []
    for path in sorted(docs_dir.rglob("*.md")):
        content = path.read_text(encoding="utf-8")
        all_chunks.extend(chunk_markdown(content, source=path.name))
    for path in sorted(docs_dir.rglob("*.txt")):
        content = path.read_text(encoding="utf-8")
        all_chunks.extend(chunk_markdown(content, source=path.name))
    return all_chunks


def ingest_documents(docs_dir: Path = DOCS_DIR, recreate: bool = True) -> int:
    chunks = load_chunks_from_dir(docs_dir)
    if not chunks:
        raise ValueError(f"No .md or .txt documents found under {docs_dir}")

    texts = [c["text"] for c in chunks]
    dense_model = TextEmbedding(model_name=DENSE_MODEL)
    sparse_model = SparseTextEmbedding(model_name=SPARSE_MODEL)

    dense_vecs = [vec.tolist() for vec in dense_model.embed(texts)]
    sparse_vecs = list(sparse_model.embed(texts))
    vector_dim = len(dense_vecs[0])

    client = get_qdrant_client()
    exists = client.collection_exists(QDRANT_COLLECTION)
    if exists and recreate:
        client.delete_collection(QDRANT_COLLECTION)
        exists = False

    if not exists:
        client.create_collection(
            collection_name=QDRANT_COLLECTION,
            vectors_config={
                "dense": models.VectorParams(size=vector_dim, distance=models.Distance.COSINE),
            },
            sparse_vectors_config={
                "bm25": models.SparseVectorParams(modifier=models.Modifier.IDF),
            },
        )

    points = [
        models.PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{c['source']}:{c['chunk_id']}")),
            vector={
                "dense": d_vec,
                "bm25": models.SparseVector(
                    indices=s_vec.indices.tolist(),
                    values=s_vec.values.tolist(),
                ),
            },
            payload=c,
        )
        for c, d_vec, s_vec in zip(chunks, dense_vecs, sparse_vecs)
    ]

    client.upsert(collection_name=QDRANT_COLLECTION, points=points, wait=True)
    print(f"Indexed {len(points)} chunks into Qdrant collection '{QDRANT_COLLECTION}' (dim={vector_dim})")
    return len(points)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest technical docs into Qdrant dense + BM25 index")
    parser.add_argument("--docs-dir", default=str(DOCS_DIR))
    parser.add_argument("--append", action="store_true", help="Keep existing collection instead of recreating")
    args = parser.parse_args()
    ingest_documents(Path(args.docs_dir), recreate=not args.append)


if __name__ == "__main__":
    main()