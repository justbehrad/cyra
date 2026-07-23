"""Optional Redis exact and semantic cache."""

from __future__ import annotations

import importlib
import os
from typing import Any

from cyra.cache.base import BaseCache, CacheEntry, cosine_similarity
from cyra.exceptions import ConfigurationError
from cyra.memory.vector import HashEmbedding


class RedisCache(BaseCache):
    """Redis cache with a bounded semantic candidate index."""

    def __init__(
        self,
        url: str | None = None,
        ttl: int | None = 3600,
        *,
        prefix: str = "cyra:cache",
        semantic_scan_limit: int = 1000,
    ) -> None:
        redis = _load_redis()
        resolved_url = url or os.environ.get("REDIS_URL", "redis://127.0.0.1:6379/0")
        self.client = redis.Redis.from_url(resolved_url, decode_responses=True)
        self.async_client = redis.asyncio.Redis.from_url(resolved_url, decode_responses=True)
        self.ttl = ttl
        self.prefix = prefix.rstrip(":")
        self.index_key = f"{self.prefix}:index"
        self.semantic_scan_limit = semantic_scan_limit
        self.embedding = HashEmbedding()

    def _key(self, key: str) -> str:
        return f"{self.prefix}:entry:{key}"

    def get(self, key: str) -> CacheEntry | None:
        value = self.client.get(self._key(key))
        if value is None:
            return None
        return CacheEntry.model_validate_json(value)

    async def get_async(self, key: str) -> CacheEntry | None:
        value = await self.async_client.get(self._key(key))
        if value is None:
            return None
        return CacheEntry.model_validate_json(value)

    def set(self, entry: CacheEntry) -> None:
        pipeline = self.client.pipeline()
        payload = entry.model_dump_json()
        if self.ttl is None:
            pipeline.set(self._key(entry.key), payload)
        else:
            pipeline.setex(self._key(entry.key), self.ttl, payload)
        pipeline.zadd(self.index_key, {entry.key: entry.created_at.timestamp()})
        pipeline.execute()

    async def set_async(self, entry: CacheEntry) -> None:
        pipeline = self.async_client.pipeline()
        payload = entry.model_dump_json()
        if self.ttl is None:
            pipeline.set(self._key(entry.key), payload)
        else:
            pipeline.setex(self._key(entry.key), self.ttl, payload)
        pipeline.zadd(self.index_key, {entry.key: entry.created_at.timestamp()})
        await pipeline.execute()

    def find_similar(self, prompt: str, *, threshold: float = 0.92) -> CacheEntry | None:
        keys = self.client.zrevrange(self.index_key, 0, self.semantic_scan_limit - 1)
        values = self.client.mget([self._key(str(key)) for key in keys])
        return self._best(prompt, values, threshold)

    async def find_similar_async(
        self,
        prompt: str,
        *,
        threshold: float = 0.92,
    ) -> CacheEntry | None:
        keys = await self.async_client.zrevrange(
            self.index_key,
            0,
            self.semantic_scan_limit - 1,
        )
        values = await self.async_client.mget([self._key(str(key)) for key in keys])
        return self._best(prompt, values, threshold)

    def _best(
        self,
        prompt: str,
        values: list[str | None],
        threshold: float,
    ) -> CacheEntry | None:
        target = self.embedding(prompt)
        best: tuple[float, CacheEntry] | None = None
        for raw in values:
            if raw is None:
                continue
            entry = CacheEntry.model_validate_json(raw)
            score = cosine_similarity(target, entry.vector)
            if score >= threshold and (best is None or score > best[0]):
                best = (score, entry)
        return best[1] if best else None

    def clear(self) -> None:
        keys = list(self.client.scan_iter(match=f"{self.prefix}:*"))
        if keys:
            self.client.delete(*keys)

    async def clear_async(self) -> None:
        keys: list[str] = []
        async for key in self.async_client.scan_iter(match=f"{self.prefix}:*"):
            keys.append(str(key))
        if keys:
            await self.async_client.delete(*keys)


def _load_redis() -> Any:
    try:
        return importlib.import_module("redis")
    except ImportError as exc:
        raise ConfigurationError("RedisCache requires `pip install 'cyra-ai[redis]'`") from exc
