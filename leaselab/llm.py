"""A minimal model client: one function, swappable for a fake in tests and evals."""
from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.request
from pathlib import Path
from typing import Protocol


class Model(Protocol):
    name: str
    last_usage: dict
    def complete(self, system: str, user: str) -> str: ...


class AnthropicModel:
    """Calls the Anthropic Messages API over HTTPS. Needs ANTHROPIC_API_KEY."""

    def __init__(self, name: str = "claude-haiku-5-5", max_tokens: int = 800, temperature: float = 0.0):
        self.name, self.max_tokens, self.temperature = name, max_tokens, temperature
        self.last_usage: dict = {}
        self.key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not self.key:
            raise RuntimeError("Set ANTHROPIC_API_KEY to call the model (see README).")

    def complete(self, system: str, user: str) -> str:
        body = json.dumps({
            "model": self.name, "max_tokens": self.max_tokens, "temperature": self.temperature,
            "system": system, "messages": [{"role": "user", "content": user}],
        }).encode()
        req = urllib.request.Request("https://api.anthropic.com/v1/messages", data=body, headers={
            "x-api-key": self.key, "anthropic-version": "2023-06-01", "content-type": "application/json",
        })
        start = time.perf_counter()
        with urllib.request.urlopen(req, timeout=60) as r:
            data = json.loads(r.read())
        usage = data.get("usage", {})
        self.last_usage = {"input_tokens": usage.get("input_tokens", 0), "output_tokens": usage.get("output_tokens", 0),
                           "ms": round((time.perf_counter() - start) * 1000)}
        return "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")


class OllamaModel:
    """A model running locally with Ollama (https://ollama.com): free, and nothing leaves your laptop.

    Use names like "ollama:qwen2.5:7b". Start Ollama and pull the model first:
        ollama pull qwen2.5:7b
    """

    def __init__(self, name: str, host: str | None = None, temperature: float = 0.0):
        self.name = name
        self.model = name.split(":", 1)[1] if name.startswith("ollama:") else name
        self.host = (host or os.environ.get("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")
        self.temperature = temperature
        self.last_usage: dict = {}

    def complete(self, system: str, user: str) -> str:
        body = json.dumps({
            "model": self.model, "stream": False, "format": "json",
            "options": {"temperature": self.temperature},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }).encode()
        req = urllib.request.Request(f"{self.host}/api/chat", data=body, headers={"content-type": "application/json"})
        start = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                data = json.loads(r.read())
        except OSError as e:
            raise RuntimeError(f"Can't reach Ollama at {self.host}. Is it running, and did you `ollama pull {self.model}`? ({e})") from e
        self.last_usage = {"input_tokens": data.get("prompt_eval_count", 0), "output_tokens": data.get("eval_count", 0),
                           "ms": round((time.perf_counter() - start) * 1000)}
        return data.get("message", {}).get("content", "")


def make_model(name: str) -> Model:
    """'ollama:qwen2.5:7b' runs locally for free; anything else goes to the Anthropic API."""
    return OllamaModel(name) if name.startswith("ollama:") else AnthropicModel(name)


class ScriptedModel:
    """Returns canned replies in order. Used by tests to check the validator, not the model."""

    def __init__(self, replies: list[str]):
        self.name, self.replies, self.calls = "scripted", list(replies), []
        self.last_usage: dict = {}

    def complete(self, system: str, user: str) -> str:
        self.calls.append(user)
        self.last_usage = {"input_tokens": len(user) // 4, "output_tokens": 50, "ms": 0}
        return self.replies.pop(0)


class CacheMiss(RuntimeError):
    pass


class CachedModel:
    """Saves every reply on disk, keyed by model, system prompt and user prompt.

    mode "use": read the cache, call the model on a miss and save the reply.
    mode "only": never call the model; a miss raises CacheMiss. CI uses this to
    re-check committed results for free, and it fails loudly if a prompt changed.
    """

    def __init__(self, inner: Model | None, directory: str | Path, mode: str = "use", name: str | None = None):
        self.inner, self.dir, self.mode = inner, Path(directory), mode
        self.name = name or (inner.name if inner else "cached")
        self.last_usage: dict = {}
        self.hits = self.misses = 0
        self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, system: str, user: str) -> Path:
        h = hashlib.sha256(json.dumps([self.name, system, user]).encode()).hexdigest()[:24]
        return self.dir / f"{h}.json"

    def complete(self, system: str, user: str) -> str:
        path = self._path(system, user)
        if path.exists():
            self.hits += 1
            entry = json.loads(path.read_text(encoding="utf-8"))
            self.last_usage = {**entry.get("usage", {}), "cached": True}
            return entry["reply"]
        self.misses += 1
        if self.mode == "only" or self.inner is None:
            raise CacheMiss("no cached reply for this prompt: re-run the eval with an API key to refresh the cache")
        reply = self.inner.complete(system, user)
        self.last_usage = dict(self.inner.last_usage)
        path.write_text(json.dumps({"model": self.name, "reply": reply, "usage": self.last_usage}, indent=1), encoding="utf-8")
        return reply
