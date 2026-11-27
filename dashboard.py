"""Cost & latency dashboard. Run with:  streamlit run dashboard.py"""
import json
import sqlite3

import pandas as pd
import streamlit as st

from app.config import settings
from app.metrics import Metrics

st.set_page_config(page_title="Smart RAG Router", layout="wide")
st.title("Smart RAG Router: cost & latency")

if not settings.db_path.exists():
    st.info("No requests logged yet. Start the API and send some queries.")
    st.stop()

conn = sqlite3.connect(settings.db_path)
df = pd.read_sql_query("SELECT * FROM requests ORDER BY ts", conn)
if df.empty:
    st.info("No requests logged yet.")
    st.stop()
df["time"] = pd.to_datetime(df["ts"], unit="s")

runs = ["(all)"] + sorted(df["run_id"].dropna().unique().tolist())
run = st.sidebar.selectbox("Run", runs)
if run != "(all)":
    df = df[df["run_id"] == run]
st.sidebar.caption("Prices are notional (USD / 1M tokens) and set in app/config.py")
st.sidebar.json(settings.prices)

s = Metrics(settings.db_path).summary(None if run == "(all)" else run)

c = st.columns(6)
c[0].metric("Requests", s["requests"])
c[1].metric("Cache hit rate", f"{s['cache_hit_rate']:.0%}")
c[2].metric("Cost", f"${s['total_cost_usd']:.4f}", f"-{s['savings_pct']}% vs baseline", delta_color="inverse")
c[3].metric("Cost / 1k req", f"${s['cost_per_1k_usd']:.3f}")
c[4].metric("p50 latency", f"{s['p50_latency_ms']:.0f} ms")
c[5].metric("p95 latency", f"{s['p95_latency_ms']:.0f} ms")

left, right = st.columns(2)
with left:
    st.subheader("Where requests went")
    st.bar_chart(df["tier"].value_counts())
with right:
    st.subheader("Actual vs baseline cost (cumulative)")
    st.line_chart(df.set_index("time")[["cost_usd", "baseline_cost_usd"]].cumsum())

st.subheader("Latency per request (ms)")
st.line_chart(df.set_index("time")[["latency_ms", "llm_ms", "retrieval_ms"]])

st.subheader("Latency by tier")
st.dataframe(
    df.groupby("tier")["latency_ms"].describe(percentiles=[0.5, 0.95])[["count", "50%", "95%", "max"]].round(0),
    use_container_width=True,
)

st.subheader("Recent requests")
recent = df.sort_values("ts", ascending=False).head(50).copy()
recent["route_reasons"] = recent["route_reasons"].apply(lambda r: ", ".join(json.loads(r)) if r else "")
st.dataframe(
    recent[["time", "mode", "query", "tier", "route_reasons", "similarity", "cached_query",
            "cost_usd", "latency_ms"]],
    use_container_width=True,
)
