"""Memory contracts and records."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime, timezone
from uuid import uuid4

from pydantic import BaseModel, Field

from cyra.types import Role


class MemoryRecord(BaseModel):
    """One persisted conversation memory."""

    id: str = Field(default_factory=lambda: str(uuid4()))
    session_id: str
    role: Role
    content: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: dict[str, str] = Field(default_factory=dict)
    score: float | None = None


class BaseMemory(ABC):
    """Synchronous and asynchronous memory backend contract."""

    @abstractmethod
    def add(self, record: MemoryRecord) -> None:
        """Persist a memory record."""

    @abstractmethod
    async def add_async(self, record: MemoryRecord) -> None:
        """Persist a memory record asynchronously."""

    @abstractmethod
    def recent(self, session_id: str, limit: int = 20) -> list[MemoryRecord]:
        """Return recent records in chronological order."""

    @abstractmethod
    async def recent_async(self, session_id: str, limit: int = 20) -> list[MemoryRecord]:
        """Return recent records asynchronously."""

    @abstractmethod
    def search(
        self,
        query: str,
        *,
        session_id: str | None = None,
        limit: int = 5,
    ) -> list[MemoryRecord]:
        """Search relevant records."""

    @abstractmethod
    async def search_async(
        self,
        query: str,
        *,
        session_id: str | None = None,
        limit: int = 5,
    ) -> list[MemoryRecord]:
        """Search relevant records asynchronously."""

    @abstractmethod
    def get_summary(self, session_id: str) -> str | None:
        """Return a conversation summary."""

    @abstractmethod
    async def get_summary_async(self, session_id: str) -> str | None:
        """Return a conversation summary asynchronously."""

    @abstractmethod
    def set_summary(self, session_id: str, summary: str) -> None:
        """Persist a conversation summary."""

    @abstractmethod
    async def set_summary_async(self, session_id: str, summary: str) -> None:
        """Persist a conversation summary asynchronously."""

    @abstractmethod
    def clear(self, session_id: str | None = None) -> None:
        """Clear one session or the backend."""

    @abstractmethod
    async def clear_async(self, session_id: str | None = None) -> None:
        """Clear one session or the backend asynchronously."""
