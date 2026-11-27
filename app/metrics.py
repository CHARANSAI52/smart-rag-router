"""Per-request logging to SQLite, plus summary stats (cost, latency percentiles, hit rate)."""
import json
import sqlite3
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL, run_id TEXT, mode TEXT, query TEXT, answer TEXT,
    cache_hit INTEGER, similarity REAL, cached_query TEXT,
    tier TEXT, model TEXT, route_score REAL, route_reasons TEXT, escalated INTEGER,
    prompt_tokens INTEGER, completion_tokens INTEGER,
    cost_usd REAL, baseline_cost_usd REAL,
    latency_ms REAL, retrieval_ms REAL, llm_ms REAL
);
"""


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * pct / 100
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


class Metrics:
    def __init__(self, db_path: Path):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.execute(SCHEMA)
        self.conn.commit()

    def log(self, **row):
        row.setdefault("ts", time.time())
        if isinstance(row.get("route_reasons"), list):
            row["route_reasons"] = json.dumps(row["route_reasons"])
        cols = ", ".join(row)
        qs = ", ".join("?" for _ in row)
        self.conn.execute(f"INSERT INTO requests ({cols}) VALUES ({qs})", list(row.values()))
        self.conn.commit()

    def summary(self, run_id: str | None = None) -> dict:
        sql = "SELECT cache_hit, tier, escalated, cost_usd, baseline_cost_usd, latency_ms FROM requests"
        args = ()
        if run_id:
            sql += " WHERE run_id = ?"
            args = (run_id,)
        rows = self.conn.execute(sql, args).fetchall()
        n = len(rows)
        if not n:
            return {"requests": 0}
        hits = sum(r[0] for r in rows)
        misses = n - hits
        cost = sum(r[3] for r in rows)
        base = sum(r[4] for r in rows)
        lat = [r[5] for r in rows]
        return {
            "requests": n,
            "cache_hit_rate": round(hits / n, 3),
            "small_share_of_misses": round(sum(1 for r in rows if not r[0] and r[1] == "small") / misses, 3) if misses else 0,
            "escalation_rate": round(sum(r[2] for r in rows) / misses, 3) if misses else 0,
            "total_cost_usd": round(cost, 6),
            "baseline_cost_usd": round(base, 6),
            "savings_pct": round(100 * (1 - cost / base), 1) if base else 0,
            "cost_per_1k_usd": round(1000 * cost / n, 4),
            "p50_latency_ms": round(percentile(lat, 50), 1),
            "p95_latency_ms": round(percentile(lat, 95), 1),
        }
