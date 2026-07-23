"""Cache contracts and semantic helpers."""

from __future__ import annotations

import hashlib
import json
import math
from abc import ABC, abstractmethod
from datetime import datetime, timedelta, timezone

from pydantic import BaseModel, Field

from cyra.memory.vector import HashEmbedding
from cyra.types import AIResponse, Message


class CacheEntry(BaseModel):
    """Cached provider response and semantic search metadata."""

    key: str
    prompt: str
    response: AIResponse
    vector: list[float] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    expires_at: datetime | None = None

    @property
    def expired(self) -> bool:
        """Return whether the entry has expired."""
        return self.expires_at is not None and self.expires_at <= datetime.now(timezone.utc)


class BaseCache(ABC):
    """Cache contract with exact and semantic lookup."""

    ttl: int | None

    @abstractmethod
    def get(self, key: str) -> CacheEntry | None:
        """Get an exact cache entry."""

    @abstractmethod
    async def get_async(self, key: str) -> CacheEntry | None:
        """Get an exact cache entry asynchronously."""

    @abstractmethod
    def set(self, entry: CacheEntry) -> None:
        """Store a cache entry."""

    @abstractmethod
    async def set_async(self, entry: CacheEntry) -> None:
        """Store a cache entry asynchronously."""

    @abstractmethod
    def find_similar(self, prompt: str, *, threshold: float = 0.92) -> CacheEntry | None:
        """Find a semantically similar cache entry."""

    @abstractmethod
    async def find_similar_async(
        self,
        prompt: str,
        *,
        threshold: float = 0.92,
    ) -> CacheEntry | None:
        """Find a semantically similar entry asynchronously."""

    @abstractmethod
    def clear(self) -> None:
        """Clear all cache entries."""

    @abstractmethod
    async def clear_async(self) -> None:
        """Clear all cache entries asynchronously."""


def make_entry(
    key: str,
    prompt: str,
    response: AIResponse,
    *,
    ttl: int | None,
    embedding: HashEmbedding | None = None,
) -> CacheEntry:
    """Create a normalized cache entry."""
    now = datetime.now(timezone.utc)
    return CacheEntry(
        key=key,
        prompt=prompt,
        response=response.model_copy(deep=True),
        vector=(embedding or HashEmbedding())(prompt),
        created_at=now,
        expires_at=now + timedelta(seconds=ttl) if ttl is not None else None,
    )


def request_cache_key(messages: list[Message], provider: str, model: str) -> str:
    """Build a stable exact-cache key."""
    payload = {
        "provider": provider,
        "model": model,
        "messages": [message.model_dump(mode="json") for message in messages],
    }
    serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def cosine_similarity(left: list[float], right: list[float]) -> float:
    """Return cosine similarity for two vectors."""
    if not left or len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    left_mag = math.sqrt(sum(value * value for value in left))
    right_mag = math.sqrt(sum(value * value for value in right))
    if left_mag == 0 or right_mag == 0:
        return 0.0
    return dot / (left_mag * right_mag)
