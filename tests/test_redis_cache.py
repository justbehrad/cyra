from __future__ import annotations

import importlib
from collections.abc import AsyncIterator, Iterator
from types import SimpleNamespace
from typing import Any

import pytest

from cyra.cache.base import make_entry
from cyra.cache.redis import RedisCache, _load_redis
from cyra.exceptions import ConfigurationError
from cyra.types import AIResponse


class SyncPipeline:
    def __init__(self, client: SyncRedis) -> None:
        self.client = client

    def set(self, key: str, value: str) -> SyncPipeline:
        self.client.values[key] = value
        return self

    def setex(self, key: str, ttl: int, value: str) -> SyncPipeline:
        del ttl
        return self.set(key, value)

    def zadd(self, key: str, values: dict[str, float]) -> SyncPipeline:
        del key
        self.client.index.update(values)
        return self

    def execute(self) -> list[object]:
        return []


class AsyncPipeline:
    def __init__(self, client: AsyncRedis) -> None:
        self.client = client

    def set(self, key: str, value: str) -> AsyncPipeline:
        self.client.values[key] = value
        return self

    def setex(self, key: str, ttl: int, value: str) -> AsyncPipeline:
        del ttl
        return self.set(key, value)

    def zadd(self, key: str, values: dict[str, float]) -> AsyncPipeline:
        del key
        self.client.index.update(values)
        return self

    async def execute(self) -> list[object]:
        return []


class SyncRedis:
    def __init__(self) -> None:
        self.values: dict[str, str] = {}
        self.index: dict[str, float] = {}
        self.deleted: list[str] = []

    @classmethod
    def from_url(cls, url: str, *, decode_responses: bool) -> SyncRedis:
        assert url.startswith("redis://")
        assert decode_responses
        return cls()

    def get(self, key: str) -> str | None:
        return self.values.get(key)

    def pipeline(self) -> SyncPipeline:
        return SyncPipeline(self)

    def zrevrange(self, key: str, start: int, end: int) -> list[str]:
        del key, start
        ordered = sorted(self.index, key=self.index.__getitem__, reverse=True)
        return ordered[: end + 1]

    def mget(self, keys: list[str]) -> list[str | None]:
        return [self.values.get(key) for key in keys]

    def scan_iter(self, *, match: str) -> Iterator[str]:
        prefix = match.removesuffix("*")
        yield from [key for key in self.values if key.startswith(prefix)]

    def delete(self, *keys: str) -> None:
        self.deleted.extend(keys)
        for key in keys:
            self.values.pop(key, None)


class AsyncRedis:
    def __init__(self) -> None:
        self.values: dict[str, str] = {}
        self.index: dict[str, float] = {}
        self.deleted: list[str] = []

    @classmethod
    def from_url(cls, url: str, *, decode_responses: bool) -> AsyncRedis:
        assert url.startswith("redis://")
        assert decode_responses
        return cls()

    async def get(self, key: str) -> str | None:
        return self.values.get(key)

    def pipeline(self) -> AsyncPipeline:
        return AsyncPipeline(self)

    async def zrevrange(self, key: str, start: int, end: int) -> list[str]:
        del key, start
        ordered = sorted(self.index, key=self.index.__getitem__, reverse=True)
        return ordered[: end + 1]

    async def mget(self, keys: list[str]) -> list[str | None]:
        return [self.values.get(key) for key in keys]

    async def scan_iter(self, *, match: str) -> AsyncIterator[str]:
        prefix = match.removesuffix("*")
        for key in list(self.values):
            if key.startswith(prefix):
                yield key

    async def delete(self, *keys: str) -> None:
        self.deleted.extend(keys)
        for key in keys:
            self.values.pop(key, None)


def _module() -> Any:
    return SimpleNamespace(
        Redis=SyncRedis,
        asyncio=SimpleNamespace(Redis=AsyncRedis),
    )


def _response() -> AIResponse:
    return AIResponse(request_id="r", text="Paris", provider="p", model="m")


def test_redis_cache_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("cyra.cache.redis._load_redis", _module)
    cache = RedisCache(ttl=60, prefix="test:")
    entry = make_entry("key", "capital of France", _response(), ttl=cache.ttl)
    assert cache.get("missing") is None
    cache.set(entry)
    assert cache.get("key") == entry
    assert cache.find_similar("capital of France", threshold=0.99) == entry
    cache.client.values[cache._key("missing")] = ""
    assert cache._best("nothing", [None], 0.9) is None
    cache.clear()
    assert cache.client.deleted


@pytest.mark.asyncio
async def test_redis_cache_async_and_no_ttl(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("cyra.cache.redis._load_redis", _module)
    cache = RedisCache(ttl=None)
    entry = make_entry("key", "Bitcoin price", _response(), ttl=None)
    assert await cache.get_async("missing") is None
    await cache.set_async(entry)
    assert await cache.get_async("key") == entry
    assert await cache.find_similar_async("BTC value", threshold=0.99) == entry
    await cache.clear_async()
    assert cache.async_client.deleted


def test_missing_redis_dependency(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = importlib.import_module

    def missing(name: str) -> Any:
        if name == "redis":
            raise ImportError("missing")
        return real_import(name)

    monkeypatch.setattr("cyra.cache.redis.importlib.import_module", missing)
    with pytest.raises(ConfigurationError, match="cyra-ai\\[redis\\]"):
        _load_redis()
