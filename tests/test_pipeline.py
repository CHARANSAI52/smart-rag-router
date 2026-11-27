"""Fast tests that run without Ollama or sentence-transformers (fakes for both)."""
import hashlib
from dataclasses import replace

import numpy as np
import pytest
from qdrant_client import QdrantClient

from app.cache import SemanticCache, jaccard
from app.config import Settings, cost_usd
from app.llm import LLMResult
from app.metrics import Metrics, percentile
from app.rag import DocStore, chunk_text
from app.router import RuleRouter, needs_escalation
from app.service import QueryService


class FakeEmbedder:
    """Bag-of-words hashing embedder: similar wording -> similar vectors."""
    dim = 256

    def embed_one(self, text):
        v = np.zeros(self.dim)
        for w in text.lower().replace("?", "").split():
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1
        n = np.linalg.norm(v)
        return (v / n if n else v).tolist()

    def embed(self, texts):
        return [self.embed_one(t) for t in texts]


class FakeLLM:
    def __init__(self, weak_small=False):
        self.calls = []
        self.weak_small = weak_small

    def chat(self, model, system, user):
        self.calls.append(model)
        text = "I don't know." if (self.weak_small and model == "small-m") else f"answer from {model}"
        return LLMResult(text, model, prompt_tokens=500, completion_tokens=100, latency_ms=10)


# ---------- unit tests ----------

def test_chunking_respects_size():
    text = "\n\n".join(["word " * 50] * 10)
    chunks = chunk_text(text, size=600, overlap=50)
    assert len(chunks) > 1
    assert all(len(c) < 900 for c in chunks)


def test_router_simple_vs_hard():
    r = RuleRouter(threshold=0.5)
    docs = [{"doc_id": "a", "score": 0.8}]
    assert r.route("What is the rate limit?", docs).tier == "small"
    hard = r.route("Compare the Business and Enterprise plans and explain why one is better?", docs)
    assert hard.tier == "large"
    assert any("compare" in x for x in hard.reasons)


def test_escalation_detector():
    assert needs_escalation("I don't know.")
    assert needs_escalation("That is not mentioned in the context.")
    assert needs_escalation("Not specified in the context.")
    assert not needs_escalation("Standard storage in the US costs $0.020 per GB per month.")


def test_cost_and_percentiles():
    prices = {"small": {"in": 1, "out": 2}, "large": {"in": 10, "out": 20}}
    assert cost_usd("large", 1_000_000, 0, prices) == 10
    assert percentile([1, 2, 3, 4, 5], 50) == 3
    assert jaccard({"a", "b"}, {"b", "c"}) == pytest.approx(1 / 3)


def test_cache_requires_same_evidence_and_version():
    emb = FakeEmbedder()
    cache = SemanticCache(QdrantClient(":memory:"), emb.dim, threshold=0.8, min_doc_overlap=0.5)
    v = emb.embed_one("price of storage in the US region")
    cache.store(v, "q", "A", "small", ["pricing#0"], "v1")
    assert cache.lookup(v, ["pricing#0"], "v1") is not None          # same evidence -> hit
    assert cache.lookup(v, ["pricing#1"], "v1") is None              # different evidence -> miss
    assert cache.lookup(v, ["pricing#0"], "v2") is None              # docs changed -> miss


# ---------- end-to-end with fakes ----------

@pytest.fixture
def svc(tmp_path):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "a.md").write_text("Standard storage in the US costs 0.020 per GB.\n\nEU costs 0.023 per GB.")
    (docs_dir / "b.md").write_text("Starter rate limit is 100 requests per second.")
    s = replace(Settings(), docs_dir=docs_dir, version_file=tmp_path / "v.txt",
                small_model="small-m", large_model="large-m", top_k=2)
    emb = FakeEmbedder()
    client = QdrantClient(":memory:")
    service = QueryService(
        s, emb, DocStore(client, emb, 800, 0),
        SemanticCache(client, emb.dim, threshold=0.85, min_doc_overlap=0.5),
        RuleRouter(0.5), FakeLLM(), Metrics(tmp_path / "m.db"),
    )
    service.ingest()
    return service


def test_repeat_query_hits_cache(svc):
    first = svc.answer("What is the Starter rate limit?")
    second = svc.answer("What is the Starter rate limit?")
    assert first["cache_hit"] == 0 and first["tier"] == "small"
    assert second["cache_hit"] == 1 and second["cost_usd"] == 0
    assert second["baseline_cost_usd"] > 0
    assert svc.llm.calls == ["small-m"]


def test_baseline_bypasses_cache_and_uses_large(svc):
    svc.answer("What is the Starter rate limit?", mode="baseline")
    svc.answer("What is the Starter rate limit?", mode="baseline")
    assert svc.llm.calls == ["large-m", "large-m"]


def test_cascade_escalates_weak_small_answer(svc):
    svc.llm = FakeLLM(weak_small=True)
    out = svc.answer("What is the Starter rate limit?")
    assert out["escalated"] == 1 and out["tier"] == "large"
    assert svc.llm.calls == ["small-m", "large-m"]


def test_reingest_invalidates_cache(svc):
    svc.answer("What is the Starter rate limit?")
    (svc.s.docs_dir / "b.md").write_text("Starter rate limit is 200 requests per second.")
    svc.ingest()
    again = svc.answer("What is the Starter rate limit?")
    assert again["cache_hit"] == 0


def test_summary_reports_savings(svc):
    for _ in range(3):
        svc.answer("What is the Starter rate limit?", run_id="r1")
    s = svc.metrics.summary("r1")
    assert s["requests"] == 3 and s["cache_hit_rate"] == pytest.approx(0.667, abs=0.01)
    assert s["savings_pct"] > 90
