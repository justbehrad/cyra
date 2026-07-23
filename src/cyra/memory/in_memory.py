"""Thread-safe in-memory conversation storage."""

from __future__ import annotations

import asyncio
import re
import threading

from cyra.memory.base import BaseMemory, MemoryRecord

_TOKEN = re.compile(r"\w+", re.UNICODE)


class InMemoryMemory(BaseMemory):
    """Simple memory backend suitable for tests and short-lived processes."""

    def __init__(self) -> None:
        self._records: list[MemoryRecord] = []
        self._summaries: dict[str, str] = {}
        self._lock = threading.RLock()

    def add(self, record: MemoryRecord) -> None:
        with self._lock:
            self._records.append(record.model_copy(deep=True))

    async def add_async(self, record: MemoryRecord) -> None:
        self.add(record)
        await asyncio.sleep(0)

    def recent(self, session_id: str, limit: int = 20) -> list[MemoryRecord]:
        with self._lock:
            matches = [item for item in self._records if item.session_id == session_id]
            return [item.model_copy(deep=True) for item in matches[-limit:]]

    async def recent_async(self, session_id: str, limit: int = 20) -> list[MemoryRecord]:
        await asyncio.sleep(0)
        return self.recent(session_id, limit)

    def search(
        self,
        query: str,
        *,
        session_id: str | None = None,
        limit: int = 5,
    ) -> list[MemoryRecord]:
        query_tokens = _tokens(query)
        with self._lock:
            candidates = [
                item
                for item in self._records
                if session_id is None or item.session_id == session_id
            ]
            scored = [
                (score, item)
                for item in candidates
                if (score := _similarity(query_tokens, _tokens(item.content))) > 0
            ]
            scored.sort(key=lambda pair: (pair[0], pair[1].created_at), reverse=True)
            return [
                item.model_copy(update={"score": score}, deep=True)
                for score, item in scored[:limit]
            ]

    async def search_async(
        self,
        query: str,
        *,
        session_id: str | None = None,
        limit: int = 5,
    ) -> list[MemoryRecord]:
        await asyncio.sleep(0)
        return self.search(query, session_id=session_id, limit=limit)

    def get_summary(self, session_id: str) -> str | None:
        with self._lock:
            return self._summaries.get(session_id)

    async def get_summary_async(self, session_id: str) -> str | None:
        await asyncio.sleep(0)
        return self.get_summary(session_id)

    def set_summary(self, session_id: str, summary: str) -> None:
        with self._lock:
            self._summaries[session_id] = summary

    async def set_summary_async(self, session_id: str, summary: str) -> None:
        self.set_summary(session_id, summary)
        await asyncio.sleep(0)

    def clear(self, session_id: str | None = None) -> None:
        with self._lock:
            if session_id is None:
                self._records.clear()
                self._summaries.clear()
            else:
                self._records = [item for item in self._records if item.session_id != session_id]
                self._summaries.pop(session_id, None)

    async def clear_async(self, session_id: str | None = None) -> None:
        self.clear(session_id)
        await asyncio.sleep(0)


def _tokens(text: str) -> set[str]:
    return {token.casefold() for token in _TOKEN.findall(text) if len(token) > 1}


def _similarity(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)
