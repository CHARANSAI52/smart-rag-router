"""All settings in one place. Override any of them with environment variables."""
import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default):
    raw = os.getenv(name)
    if raw is None:
        return default
    if isinstance(default, bool):
        return raw.lower() in ("1", "true", "yes", "on")
    return type(default)(raw)


@dataclass(frozen=True)
class Settings:
    # Local models (Ollama)
    ollama_url: str = _env("OLLAMA_URL", "http://localhost:11434")
    small_model: str = _env("SMALL_MODEL", "qwen2.5:1.5b")
    large_model: str = _env("LARGE_MODEL", "qwen2.5:3b")
    embed_model: str = _env("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

    # Storage
    docs_dir: Path = ROOT / "data" / "docs"
    qdrant_path: Path = ROOT / "data" / "qdrant"
    db_path: Path = ROOT / "data" / "metrics.db"
    version_file: Path = ROOT / "data" / "corpus_version.txt"

    # Retrieval
    chunk_size: int = _env("CHUNK_SIZE", 800)
    chunk_overlap: int = _env("CHUNK_OVERLAP", 120)
    top_k: int = _env("TOP_K", 4)

    # Semantic cache
    cache_threshold: float = _env("CACHE_THRESHOLD", 0.90)     # cosine similarity
    cache_min_doc_overlap: float = _env("CACHE_MIN_DOC_OVERLAP", 0.5)  # Jaccard of retrieved chunks
    cache_ttl_seconds: int = _env("CACHE_TTL_SECONDS", 0)       # 0 = never expire

    # Routing
    route_threshold: float = _env("ROUTE_THRESHOLD", 0.5)
    enable_cascade: bool = _env("ENABLE_CASCADE", True)

    # Notional prices in USD per 1M tokens. Local models are free, so these
    # simulate what the same traffic would cost on a hosted small/large model.
    # Set them to whatever provider pricing you want to compare against.
    prices: dict = field(default_factory=lambda: {
        "small": {"in": _env("SMALL_PRICE_IN", 0.15), "out": _env("SMALL_PRICE_OUT", 0.60)},
        "large": {"in": _env("LARGE_PRICE_IN", 2.50), "out": _env("LARGE_PRICE_OUT", 10.00)},
    })


settings = Settings()


def cost_usd(tier: str, prompt_tokens: int, completion_tokens: int, prices: dict | None = None) -> float:
    p = (prices or settings.prices)[tier]
    return (prompt_tokens * p["in"] + completion_tokens * p["out"]) / 1_000_000
