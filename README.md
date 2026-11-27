# Smart RAG Router: semantic caching + cost-aware model routing

A cost and latency layer for a RAG service, built entirely on free local tools. It:

- **Caches answers by meaning** (embedding similarity), not exact text, with guards against wrong answers
- **Routes** simple questions to a small model and hard ones to a large model, with a **cascade** that escalates when the small model gives up
- **Tracks cost and latency per request** and shows them on a dashboard
- **Benchmarks** itself against an "always use the large model" baseline, including answer quality

```
query ─► embed ─► retrieve top-k chunks ─► semantic cache?
                                              ├─ HIT  ─► return cached answer ($0, ~ms)
                                              └─ MISS ─► router ─┬─ simple ─► small model ─┐
                                                                 └─ hard   ─► large model ─┤
                                                     weak small answer? ─► escalate to large
                                                                             ─► store in cache
every request ─► SQLite (tokens, notional cost, latency) ─► Streamlit dashboard
```

## Results

Benchmark: 36 questions (lookups, paraphrases, near-miss pairs, multi-step questions), smart mode vs. an always-large-model baseline. Models: qwen2.5:1.5b (small) and qwen2.5:3b (large), CPU only.

| Metric | Baseline (always large, no cache) | Smart (cache + routing) |
|---|---|---|
| Cost per 1k requests (simulated USD) | 2.26 | 0.79 (**−65%**) |
| p50 latency | 19.0 s | 8.3 s (**−56%**) |
| p95 latency | 33.7 s | 17.7 s (**−48%**) |
| Cache hit rate | – | 6% |
| Model calls sent to the small model | 0% | 74% |
| Escalation rate | – | 3% |
| Answer agreement (LLM-as-judge) | reference | 97% |
| Cache false-hit rate | – | 0% |

Most savings come from routing. The benchmark has few repeated questions, so the cache contributes little here; both cache hits were correct, and the EU/US near-miss was correctly rejected.
Costs are simulated: real token counts × configurable hosted-model prices.

## Design decisions

**Why the cache doesn't just use similarity.** "Standard storage price in the US?" and "...in the EU?" embed almost identically but need different answers. A cache hit requires all of these:
1. cosine similarity ≥ `CACHE_THRESHOLD` (default 0.90)
2. the **same corpus version**, a content hash of the docs. Editing any doc invalidates every cached answer.
3. **overlapping evidence**: the Jaccard overlap of retrieved chunk IDs ≥ `CACHE_MIN_DOC_OVERLAP`. Same evidence leads to the same answer.
4. an optional TTL

Retrieval runs *before* the cache lookup. That costs a few milliseconds locally, and it's what makes guard #3 possible.

Testing showed a limit of guard #3: the US and EU questions shared 3 of 5 retrieved chunks (60% overlap), because all regional prices sit in one chunk. The similarity threshold is what kept them apart. A key-term guard (matching regions, plan names and numbers) is on the roadmap.

**Why rule-based routing first.** Every routing decision is explainable, and the reasons appear on the dashboard. Signals used: query length, reasoning cues (why/compare/explain/trade-offs/estimate), multi-part questions, evidence spread across several docs, and weak retrieval scores. The cascade catches the router's mistakes.

**Why "notional" cost.** Local models are free, so cost is simulated: tokens × configurable per-1M-token prices for a small and a large hosted model (`app/config.py`). Token counts come straight from Ollama, so swapping in real API prices later gives real numbers.

**Baseline cost of a cache hit** is estimated from the token counts stored with the cached entry, priced at large-model rates.

## A bug worth mentioning

The first benchmark reported a 17% cache hit rate and 70% cost savings, but question #1 was a cache hit 41 ms after the cache had been cleared, which is impossible. On Windows, Qdrant's embedded files stayed locked, so deleting the collection folder silently failed and old entries survived. The fix deletes cache entries in batches instead, and the benchmark now verifies the cache is empty before the smart run and aborts if it isn't. The clean re-run gave the honest numbers above.

## Setup (Windows)

1. Get the code:
   ```
   git clone https://github.com/CHARANSAI52/smart-rag-router.git
   cd smart-rag-router
   ```
   (Or click **Code → Download ZIP** on GitHub and unzip it.)

2. Install [Ollama](https://ollama.com), then pull a small and a large model:
   ```
   ollama pull qwen2.5:1.5b
   ollama pull qwen2.5:3b
   ```
   With a GPU you can try a bigger "large" model, e.g. `set LARGE_MODEL=qwen2.5:7b` before starting the server.

3. Create the venv and install (Command Prompt; in PowerShell use `.venv\Scripts\Activate.ps1`):
   ```
   python -m venv .venv
   .venv\Scripts\activate.bat
   pip install -r requirements.txt
   ```

4. Run the tests (they use fakes, so they don't need Ollama):
   ```
   pytest -q
   ```

5. **Terminal 1:** start the API and leave it running. The first start downloads the embedding model (~90 MB):
   ```
   uvicorn app.main:app --reload
   ```
   Wait for `Application startup complete.`, then check http://localhost:8000/health shows `"ok": true`.

6. **Terminal 2** (activate the venv first): index the sample docs, then run the benchmark:
   ```
   python scripts\ingest.py
   python scripts\benchmark.py --judge
   ```
   Or open http://localhost:8000/docs to send questions to `/query` by hand.

7. **Terminal 3** (activate the venv first): open the dashboard:
   ```
   streamlit run dashboard.py
   ```

Change any setting with environment variables, e.g. `set CACHE_THRESHOLD=0.85` (cmd) or `$env:CACHE_THRESHOLD="0.85"` (PowerShell).

## Project layout

```
app/
  config.py      settings + notional pricing
  embeddings.py  sentence-transformers (local)
  rag.py         chunking, ingestion, retrieval (Qdrant embedded mode, no Docker)
  cache.py       semantic cache with evidence + version guards
  router.py      rule-based router + cascade check
  llm.py         Ollama client (returns tokens + latency)
  metrics.py     SQLite logging, p50/p95, savings
  service.py     the request pipeline
  main.py        FastAPI endpoints
dashboard.py     Streamlit dashboard
scripts/         ingest + benchmark (baseline vs smart, LLM-as-judge)
data/docs/       sample corpus (fictional "Nimbus Storage" docs)
data/benchmark.jsonl  36 queries: lookups, paraphrases, near-misses, hard questions
results/         saved benchmark results (Markdown + JSON)
tests/           pytest suite with fake LLM/embedder
```

## Tech stack

Python · FastAPI · uvicorn · Qdrant (embedded) · sentence-transformers (all-MiniLM-L6-v2) · Ollama (Qwen 2.5) · SQLite · pandas · Streamlit · pytest

