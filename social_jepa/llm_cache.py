"""Disk-backed response cache for LLM API calls.

Caches responses keyed by SHA256 of the model name, system prompt and user
prompt, joined with separator lines (see _hash_key).
Stores full prompt text alongside response for auditability.

Usage:
    cache = LLMResponseCache(Path("data/lid1k_v1/llm_cache"))
    hit = cache.get(system, user, model)
    if hit is None:
        response = backend.generate(system, user)
        cache.put(system, user, model, response)
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger("social_jepa.llm_cache")


class LLMResponseCache:
    """SHA256-keyed disk cache for LLM responses."""

    def __init__(self, cache_dir: Path):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._hits = 0
        self._misses = 0

    @staticmethod
    def _hash_key(system: str, user: str, model: str) -> str:
        payload = f"{model}\n---SYS---\n{system}\n---USR---\n{user}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _path_for(self, key: str) -> Path:
        # Shard into subdirs by first 4 hex chars to avoid huge flat dirs
        return self.cache_dir / key[:4] / f"{key}.json"

    def get(self, system: str, user: str, model: str) -> Optional[str]:
        """Return cached response or None on miss."""
        key = self._hash_key(system, user, model)
        path = self._path_for(key)
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                self._hits += 1
                return data["response"]
            except (json.JSONDecodeError, KeyError):
                pass
        self._misses += 1
        return None

    def put(self, system: str, user: str, model: str, response: str) -> None:
        """Store a response in the cache."""
        key = self._hash_key(system, user, model)
        path = self._path_for(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "model": model,
            "system_prompt": system,
            "user_prompt": user,
            "response": response,
            "hash": key,
        }
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    @property
    def stats(self) -> dict:
        return {
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": self._hits / max(self._hits + self._misses, 1),
        }
