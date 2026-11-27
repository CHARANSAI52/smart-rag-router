"""FastAPI app. Run with:  uvicorn app.main:app --reload"""
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from qdrant_client import QdrantClient

from .cache import SemanticCache
from .config import settings
from .embeddings import Embedder
from .llm import OllamaClient
from .metrics import Metrics
from .rag import DocStore
from .router import RuleRouter
from .service import QueryService

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    embedder = Embedder(settings.embed_model)
    client = QdrantClient(path=str(settings.qdrant_path))  # embedded mode: no Docker needed
    state["svc"] = QueryService(
        settings=settings,
        embedder=embedder,
        docs=DocStore(client, embedder, settings.chunk_size, settings.chunk_overlap),
        cache=SemanticCache(client, embedder.dim, settings.cache_threshold,
                            settings.cache_min_doc_overlap, settings.cache_ttl_seconds),
        router=RuleRouter(settings.route_threshold),
        llm=OllamaClient(settings.ollama_url),
        metrics=Metrics(settings.db_path),
    )
    yield
    client.close()


app = FastAPI(title="Smart RAG Router", lifespan=lifespan)


class QueryIn(BaseModel):
    query: str
    mode: Literal["smart", "baseline"] = "smart"
    run_id: str | None = None


@app.get("/health")
def health():
    svc = state["svc"]
    try:
        models = svc.llm.ping()
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"Ollama not reachable: {e}"}
    missing = [m for m in (settings.small_model, settings.large_model) if m not in models]
    return {"ok": not missing, "missing_models": missing, "corpus_version": svc.corpus_version,
            "cache_entries": svc.cache.size()}


@app.post("/ingest")
def ingest():
    return state["svc"].ingest()


@app.post("/query")
def query(body: QueryIn):
    svc = state["svc"]
    if svc.corpus_version == "none":
        raise HTTPException(400, "No documents indexed yet. POST /ingest first.")
    return svc.answer(body.query, body.mode, body.run_id)


@app.get("/stats")
def stats(run_id: str | None = None):
    return state["svc"].metrics.summary(run_id)


@app.post("/cache/clear")
def clear_cache():
    state["svc"].cache.clear()
    return {"cleared": True}
