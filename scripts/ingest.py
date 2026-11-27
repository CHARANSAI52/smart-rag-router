"""Index everything in data/docs via the running API.  python scripts/ingest.py"""
import httpx

r = httpx.post("http://localhost:8000/ingest", timeout=600)
r.raise_for_status()
print(r.json())
