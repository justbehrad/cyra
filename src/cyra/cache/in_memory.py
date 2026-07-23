"""Thread-safe exact and semantic in-memory cache."""

from __future__ import annotations

import asyncio
import threading

from cyra.cache.base import BaseCache, CacheEntry, cosine_similarity
from cyra.memory.vector import HashEmbedding


class InMemoryCache(BaseCache):
    """Bounded process-local semantic cache."""

    def __init__(self, ttl: int | None = 3600, *, max_entries: int = 1000) -> None:
        if ttl is not None and ttl <= 0:
            raise ValueError("ttl must be positive or None")
        if max_entries < 1:
            raise ValueError("max_entries must be positive")
        self.ttl = ttl
        self.max_entries = max_entries
        self.embedding = HashEmbedding()
        self._entries: dict[str, CacheEntry] = {}
        self._lock = threading.RLock()

    def get(self, key: str) -> CacheEntry | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            if entry.expired:
                self._entries.pop(key, None)
                return None
            return entry.model_copy(deep=True)

    async def get_async(self, key: str) -> CacheEntry | None:
        await asyncio.sleep(0)
        return self.get(key)

    def set(self, entry: CacheEntry) -> None:
        with self._lock:
            self._entries[entry.key] = entry.model_copy(deep=True)
            if len(self._entries) > self.max_entries:
                oldest = min(self._entries.values(), key=lambda item: item.created_at)
                self._entries.pop(oldest.key, None)

    async def set_async(self, entry: CacheEntry) -> None:
        self.set(entry)
        await asyncio.sleep(0)

    def find_similar(self, prompt: str, *, threshold: float = 0.92) -> CacheEntry | None:
        target = self.embedding(prompt)
        best: tuple[float, CacheEntry] | None = None
        with self._lock:
            expired: list[str] = []
            for key, entry in self._entries.items():
                if entry.expired:
                    expired.append(key)
                    continue
                score = cosine_similarity(target, entry.vector)
                if score >= threshold and (best is None or score > best[0]):
                    best = (score, entry)
            for key in expired:
                self._entries.pop(key, None)
        return best[1].model_copy(deep=True) if best else None

    async def find_similar_async(
        self,
        prompt: str,
        *,
        threshold: float = 0.92,
    ) -> CacheEntry | None:
        await asyncio.sleep(0)
        return self.find_similar(prompt, threshold=threshold)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    async def clear_async(self) -> None:
        self.clear()
        await asyncio.sleep(0)
