"""Baseline vs smart benchmark. Produces the numbers for your README and resume.

    python scripts/benchmark.py                 # run both modes, print comparison
    python scripts/benchmark.py --judge         # also grade answer quality with the large model

Requires the API to be running (uvicorn app.main:app).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.config import settings  # noqa: E402

JUDGE_PROMPT = """You are grading a candidate answer against a reference answer for the same question.
Question: {q}
Reference answer: {ref}
Candidate answer: {cand}
Does the candidate give the same essential facts as the reference, with nothing contradictory?
Reply with exactly one word: PASS or FAIL."""


def run(api: httpx.Client, queries: list[dict], mode: str, run_id: str) -> list[dict]:
    out = []
    for i, q in enumerate(queries, 1):
        r = api.post("/query", json={"query": q["query"], "mode": mode, "run_id": run_id})
        r.raise_for_status()
        out.append({**q, **r.json()})
        print(f"  [{mode}] {i}/{len(queries)} {out[-1]['tier']:<6} {out[-1]['latency_ms']:>7.0f} ms  {q['query'][:60]}")
    return out


def judge(ollama: httpx.Client, q: str, ref: str, cand: str) -> bool:
    r = ollama.post("/api/chat", json={
        "model": settings.large_model, "stream": False, "options": {"temperature": 0},
        "messages": [{"role": "user", "content": JUDGE_PROMPT.format(q=q, ref=ref, cand=cand)}],
    })
    r.raise_for_status()
    return "PASS" in r.json()["message"]["content"].upper()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--queries", default=str(ROOT / "data" / "benchmark.jsonl"))
    ap.add_argument("--judge", action="store_true", help="grade smart answers vs baseline answers")
    args = ap.parse_args()

    queries = [json.loads(line) for line in Path(args.queries).read_text(encoding="utf-8").splitlines() if line.strip()]
    api = httpx.Client(base_url=args.api, timeout=600)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    base_id, smart_id = f"baseline-{stamp}", f"smart-{stamp}"

    print(f"Running {len(queries)} queries in baseline mode...")
    base = run(api, queries, "baseline", base_id)
    print("Clearing cache, then running smart mode...")
    api.post("/cache/clear").raise_for_status()
    left = api.get("/health").json().get("cache_entries", 0)
    if left:
        sys.exit(f"Cache still has {left} entries after clearing; results would be invalid. Aborting.")
    smart = run(api, queries, "smart", smart_id)

    sb = api.get("/stats", params={"run_id": base_id}).json()
    ss = api.get("/stats", params={"run_id": smart_id}).json()

    quality = None
    if args.judge:
        print("Judging answer quality...")
        ollama = httpx.Client(base_url=settings.ollama_url, timeout=600)
        results = []
        for b, s in zip(base, smart):
            ok = judge(ollama, b["query"], b["answer"], s["answer"])
            results.append({"query": b["query"], "tier": s["tier"], "pass": ok})
        n = len(results)
        hits = [r for r in results if r["tier"] == "cache"]
        small = [r for r in results if r["tier"] == "small"]
        quality = {
            "agreement_with_baseline": round(sum(r["pass"] for r in results) / n, 3),
            "cache_false_hit_rate": round(sum(not r["pass"] for r in hits) / len(hits), 3) if hits else 0,
            "small_model_agreement": round(sum(r["pass"] for r in small) / len(small), 3) if small else None,
            "failures": [r for r in results if not r["pass"]],
        }

    rows = [
        ("Cost per 1k requests (USD)", sb["cost_per_1k_usd"], ss["cost_per_1k_usd"]),
        ("p50 latency (ms)", sb["p50_latency_ms"], ss["p50_latency_ms"]),
        ("p95 latency (ms)", sb["p95_latency_ms"], ss["p95_latency_ms"]),
        ("Cache hit rate", "-", f"{ss['cache_hit_rate']:.0%}"),
        ("Misses routed to small model", "0%", f"{ss['small_share_of_misses']:.0%}"),
        ("Escalation rate (cascade)", "-", f"{ss['escalation_rate']:.0%}"),
    ]
    if quality:
        rows.append(("Answer agreement with baseline", "100% (ref)", f"{quality['agreement_with_baseline']:.0%}"))
        rows.append(("Cache false-hit rate", "-", f"{quality['cache_false_hit_rate']:.0%}"))

    table = "| Metric | Baseline (always large, no cache) | Smart (cache + routing) |\n|---|---|---|\n"
    table += "\n".join(f"| {a} | {b} | {c} |" for a, b, c in rows)
    table += f"\n\n**Cost reduction: {100 * (1 - ss['total_cost_usd'] / sb['total_cost_usd']):.1f}%** "
    table += f"over {len(queries)} queries (notional prices from app/config.py)."

    print("\n" + table)
    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    (results_dir / f"{stamp}.md").write_text(table + "\n", encoding="utf-8")
    (results_dir / f"{stamp}.json").write_text(json.dumps(
        {"baseline": sb, "smart": ss, "quality": quality}, indent=2), encoding="utf-8")
    print(f"\nSaved results/{stamp}.md and .json")


if __name__ == "__main__":
    main()