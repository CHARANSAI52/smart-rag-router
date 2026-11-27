"""Minimal Ollama client that also returns token counts and latency."""
import time
from dataclasses import dataclass

import httpx


@dataclass
class LLMResult:
    text: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float


class OllamaClient:
    def __init__(self, base_url: str, timeout: float = 180.0):
        self.http = httpx.Client(base_url=base_url, timeout=timeout)

    def chat(self, model: str, system: str, user: str) -> LLMResult:
        t0 = time.perf_counter()
        r = self.http.post("/api/chat", json={
            "model": model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": False,
            "options": {"temperature": 0},
        })
        r.raise_for_status()
        data = r.json()
        return LLMResult(
            text=data["message"]["content"],
            model=model,
            prompt_tokens=data.get("prompt_eval_count", 0),
            completion_tokens=data.get("eval_count", 0),
            latency_ms=(time.perf_counter() - t0) * 1000,
        )

    def ping(self) -> list[str]:
        r = self.http.get("/api/tags")
        r.raise_for_status()
        return [m["name"] for m in r.json().get("models", [])]
