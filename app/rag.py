"""Document store: chunking, ingestion and retrieval on Qdrant."""
import hashlib
import uuid
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from .cache import delete_all_points

COLLECTION = "docs"


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Split on paragraphs, then pack paragraphs into chunks of ~size chars."""
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks, current = [], ""
    for para in paras:
        if current and len(current) + len(para) + 2 > size:
            chunks.append(current)
            current = current[-overlap:] + "\n\n" + para if overlap else para
        else:
            current = f"{current}\n\n{para}" if current else para
    if current:
        chunks.append(current)
    return chunks


class DocStore:
    def __init__(self, client: QdrantClient, embedder, chunk_size: int = 800, overlap: int = 120):
        self.client = client
        self.embedder = embedder
        self.chunk_size = chunk_size
        self.overlap = overlap
        self._ensure()

    def _ensure(self):
        if not self.client.collection_exists(COLLECTION):
            self.client.create_collection(
                COLLECTION, vectors_config=VectorParams(size=self.embedder.dim, distance=Distance.COSINE)
            )

    def ingest_dir(self, docs_dir: Path) -> tuple[int, str]:
        """Re-index every .md/.txt file. Returns (num_chunks, corpus_version)."""
        delete_all_points(self.client, COLLECTION)  # see cache.py: safe on Windows

        files = sorted([*docs_dir.glob("**/*.md"), *docs_dir.glob("**/*.txt")])
        hasher = hashlib.sha256()
        points = []
        for f in files:
            text = f.read_text(encoding="utf-8")
            hasher.update(f.name.encode() + text.encode())
            doc_id = f.relative_to(docs_dir).as_posix()
            chunks = chunk_text(text, self.chunk_size, self.overlap)
            vectors = self.embedder.embed(chunks) if chunks else []
            for i, (chunk, vec) in enumerate(zip(chunks, vectors)):
                chunk_id = f"{doc_id}#{i}"
                points.append(PointStruct(
                    id=str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id)),
                    vector=vec,
                    payload={"doc_id": doc_id, "chunk_id": chunk_id, "text": chunk},
                ))
        if points:
            self.client.upsert(COLLECTION, points=points)
        # Content hash: any edit to the docs changes the version and invalidates the cache.
        return len(points), hasher.hexdigest()[:12]

    def search(self, vector: list[float], k: int = 4) -> list[dict]:
        res = self.client.query_points(COLLECTION, query=vector, limit=k, with_payload=True).points
        return [{**p.payload, "score": p.score} for p in res]