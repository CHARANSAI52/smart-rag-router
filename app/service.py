"""The request pipeline: embed -> retrieve -> cache -> route -> generate -> (escalate) -> log."""
import time

from .cache import SemanticCache
from .config import cost_usd
from .router import RouteDecision, RuleRouter, needs_escalation

SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the question using ONLY the provided context. "
    "Be concise and specific. If the context does not contain the answer, say you don't know."
)


def build_prompt(query: str, retrieved: list[dict]) -> str:
    ctx = "\n\n---\n\n".join(f"[{r['chunk_id']}]\n{r['text']}" for r in retrieved)
    return f"Context:\n{ctx}\n\nQuestion: {query}\nAnswer:"


class QueryService:
    def __init__(self, settings, embedder, docs, cache: SemanticCache, router: RuleRouter, llm, metrics):
        self.s = settings
        self.embedder, self.docs, self.cache = embedder, docs, cache
        self.router, self.llm, self.metrics = router, llm, metrics
        self.corpus_version = self._read_version()

    def _read_version(self) -> str:
        try:
            return self.s.version_file.read_text().strip()
        except FileNotFoundError:
            return "none"

    def ingest(self) -> dict:
        n, version = self.docs.ingest_dir(self.s.docs_dir)
        self.s.version_file.parent.mkdir(parents=True, exist_ok=True)
        self.s.version_file.write_text(version)
        self.corpus_version = version
        return {"chunks": n, "corpus_version": version}

    def answer(self, query: str, mode: str = "smart", run_id: str | None = None) -> dict:
        """mode='smart' uses cache + routing; mode='baseline' always calls the large model, no cache."""
        t0 = time.perf_counter()
        vec = self.embedder.embed_one(query)
        retrieved = self.docs.search(vec, self.s.top_k)
        chunk_ids = [r["chunk_id"] for r in retrieved]
        retrieval_ms = (time.perf_counter() - t0) * 1000

        # 1) Semantic cache
        if mode == "smart":
            hit = self.cache.lookup(vec, chunk_ids, self.corpus_version)
            if hit:
                latency = (time.perf_counter() - t0) * 1000
                row = dict(
                    run_id=run_id, mode=mode, query=query, answer=hit.answer,
                    cache_hit=1, similarity=hit.similarity, cached_query=hit.cached_query,
                    tier="cache", model="cache", route_score=None, route_reasons=["cache hit"],
                    escalated=0, prompt_tokens=0, completion_tokens=0, cost_usd=0.0,
                    baseline_cost_usd=cost_usd("large", hit.prompt_tokens, hit.completion_tokens, self.s.prices),
                    latency_ms=latency, retrieval_ms=retrieval_ms, llm_ms=0.0,
                )
                self.metrics.log(**row)
                return {**row, "sources": chunk_ids}

        # 2) Route
        if mode == "smart":
            decision = self.router.route(query, retrieved)
        else:
            decision = RouteDecision("large", 1.0, ["baseline: always large"])

        # 3) Generate
        prompt = build_prompt(query, retrieved)
        model = self.s.small_model if decision.tier == "small" else self.s.large_model
        res = self.llm.chat(model, SYSTEM_PROMPT, prompt)
        tier, llm_ms = decision.tier, res.latency_ms
        cost = cost_usd(tier, res.prompt_tokens, res.completion_tokens, self.s.prices)
        pt, ct = res.prompt_tokens, res.completion_tokens
        escalated = 0

        # 4) Cascade: small model gave up -> retry on large (we pay for both calls)
        if mode == "smart" and tier == "small" and self.s.enable_cascade and needs_escalation(res.text):
            res = self.llm.chat(self.s.large_model, SYSTEM_PROMPT, prompt)
            cost += cost_usd("large", res.prompt_tokens, res.completion_tokens, self.s.prices)
            llm_ms += res.latency_ms
            tier, escalated = "large", 1
            decision.reasons.append("escalated: weak small-model answer")

        # 5) Store in cache
        if mode == "smart":
            self.cache.store(vec, query, res.text, tier, chunk_ids, self.corpus_version,
                             res.prompt_tokens, res.completion_tokens)

        latency = (time.perf_counter() - t0) * 1000
        row = dict(
            run_id=run_id, mode=mode, query=query, answer=res.text,
            cache_hit=0, similarity=None, cached_query=None,
            tier=tier, model=res.model, route_score=decision.score, route_reasons=decision.reasons,
            escalated=escalated, prompt_tokens=pt, completion_tokens=ct, cost_usd=cost,
            baseline_cost_usd=cost_usd("large", pt, ct, self.s.prices),
            latency_ms=latency, retrieval_ms=retrieval_ms, llm_ms=llm_ms,
        )
        self.metrics.log(**row)
        return {**row, "sources": chunk_ids}
