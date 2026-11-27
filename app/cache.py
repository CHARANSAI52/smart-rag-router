"""Semantic cache: reuse answers for queries that mean the same thing.

Naive similarity caching is dangerous: "storage price in the EU region?" and
"storage price in the US region?" embed very close together but need different
answers. So a hit requires ALL of:
  1. cosine similarity >= threshold
  2. same corpus version (docs changed -> old answers are invalid)
  3. the retrieved chunks overlap enough (same evidence -> same answer)
  4. entry is not older than the TTL (if a TTL is set)
"""
import time
import uuid
from dataclasses import dataclass

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, FieldCondition, Filter, MatchValue, PointIdsList, PointStruct, VectorParams,
)

COLLECTION = "semantic_cache"


def delete_all_points(client: QdrantClient, collection: str) -> None:
    """Remove every point but keep the collection.

    Deleting and recreating the collection is unreliable on Windows: the embedded
    store's files can stay locked, the folder delete silently fails, and the old
    points come back when the collection is recreated.
    """
    while True:
        points, _ = client.scroll(collection, limit=1000, with_payload=False, with_vectors=False)
        if not points:
            return
        client.delete(collection, points_selector=PointIdsList(points=[p.id for p in points]))


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


@dataclass
class CacheHit:
    answer: str
    cached_query: str
    similarity: float
    doc_overlap: float
    tier: str
    prompt_tokens: int
    completion_tokens: int


class SemanticCache:
    def __init__(self, client: QdrantClient, dim: int, threshold: float = 0.9,
                 min_doc_overlap: float = 0.5, ttl_seconds: int = 0):
        self.client = client
        self.dim = dim
        self.threshold = threshold
        self.min_doc_overlap = min_doc_overlap
        self.ttl_seconds = ttl_seconds
        self._ensure()

    def _ensure(self):
        if not self.client.collection_exists(COLLECTION):
            self.client.create_collection(
                COLLECTION, vectors_config=VectorParams(size=self.dim, distance=Distance.COSINE)
            )

    def lookup(self, vector: list[float], chunk_ids: list[str], corpus_version: str) -> CacheHit | None:
        candidates = self.client.query_points(
            COLLECTION,
            query=vector,
            limit=5,
            score_threshold=self.threshold,
            query_filter=Filter(must=[
                FieldCondition(key="corpus_version", match=MatchValue(value=corpus_version))
            ]),
            with_payload=True,
        ).points
        now = time.time()
        for p in candidates:
            pl = p.payload
            if self.ttl_seconds and now - pl["created_at"] > self.ttl_seconds:
                continue
            overlap = jaccard(set(chunk_ids), set(pl["chunk_ids"]))
            if overlap < self.min_doc_overlap:
                continue
            return CacheHit(
                answer=pl["answer"], cached_query=pl["query"], similarity=p.score,
                doc_overlap=overlap, tier=pl["tier"],
                prompt_tokens=pl["prompt_tokens"], completion_tokens=pl["completion_tokens"],
            )
        return None

    def store(self, vector, query, answer, tier, chunk_ids, corpus_version,
              prompt_tokens=0, completion_tokens=0):
        self.client.upsert(COLLECTION, points=[PointStruct(
            id=str(uuid.uuid4()),
            vector=vector,
            payload={
                "query": query, "answer": answer, "tier": tier,
                "chunk_ids": list(chunk_ids), "corpus_version": corpus_version,
                "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                "created_at": time.time(),
            },
        )])

    def clear(self):
        delete_all_points(self.client, COLLECTION)

    def size(self) -> int:
        return self.client.count(COLLECTION).count