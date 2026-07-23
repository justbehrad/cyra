from __future__ import annotations

from pathlib import Path

import pytest

from cyra.cache import InMemoryCache, SQLiteCache
from cyra.cache.base import make_entry
from cyra.types import AIResponse


def _response() -> AIResponse:
    return AIResponse(
        request_id="r1",
        text="Bitcoin is valuable",
        provider="mock",
        model="mock",
    )


@pytest.mark.parametrize("kind", ["memory", "sqlite"])
def test_cache_exact_and_semantic(tmp_path: Path, kind: str) -> None:
    cache = InMemoryCache() if kind == "memory" else SQLiteCache(tmp_path / "cache.db")
    entry = make_entry(
        "key",
        "current Bitcoin value",
        _response(),
        ttl=cache.ttl,
    )
    cache.set(entry)
    assert cache.get("key") is not None
    assert cache.find_similar("current Bitcoin value", threshold=0.99) is not None
    assert cache.find_similar("price of BTC", threshold=0.99) is not None
    cache.clear()
    assert cache.get("key") is None


@pytest.mark.asyncio
async def test_cache_async() -> None:
    cache = InMemoryCache()
    entry = make_entry("key", "hello", _response(), ttl=cache.ttl)
    await cache.set_async(entry)
    assert await cache.get_async("key") is not None
    await cache.clear_async()
