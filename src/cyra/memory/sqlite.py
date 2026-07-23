"""SQLite-backed conversation memory."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from datetime import datetime
from pathlib import Path

from cyra.memory.base import BaseMemory, MemoryRecord
from cyra.memory.in_memory import _similarity, _tokens


class SQLiteMemory(BaseMemory):
    """Durable local memory using only Python's standard library."""

    def __init__(self, path: str | Path = "cyra-memory.db") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 30000")
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS memory_records (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    metadata TEXT NOT NULL DEFAULT '{}'
                );
                CREATE INDEX IF NOT EXISTS idx_memory_session_created
                    ON memory_records(session_id, created_at DESC);
                CREATE TABLE IF NOT EXISTS memory_summaries (
                    session_id TEXT PRIMARY KEY,
                    summary TEXT NOT NULL,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                """
            )

    def add(self, record: MemoryRecord) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO memory_records
                    (id, session_id, role, content, created_at, metadata)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    record.id,
                    record.session_id,
                    record.role,
                    record.content,
                    record.created_at.isoformat(),
                    json.dumps(record.metadata, ensure_ascii=False),
                ),
            )

    async def add_async(self, record: MemoryRecord) -> None:
        await asyncio.to_thread(self.add, record)

    def recent(self, session_id: str, limit: int = 20) -> list[MemoryRecord]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT id, session_id, role, content, created_at, metadata
                FROM memory_records
                WHERE session_id = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (session_id, limit),
            ).fetchall()
        return [_row_to_record(row) for row in reversed(rows)]

    async def recent_async(self, session_id: str, limit: int = 20) -> list[MemoryRecord]:
        return await asyncio.to_thread(self.recent, session_id, limit)

    def search(
        self,
        query: str,
        *,
        session_id: str | None = None,
        limit: int = 5,
    ) -> list[MemoryRecord]:
        query_tokens = _tokens(query)
        terms = sorted(query_tokens, key=len, reverse=True)[:8]
        if not terms:
            return []
        where = " OR ".join("LOWER(content) LIKE ?" for _ in terms)
        parameters: list[object] = [f"%{term.casefold()}%" for term in terms]
        if session_id is not None:
            where = f"session_id = ? AND ({where})"
            parameters.insert(0, session_id)
        parameters.append(max(limit * 10, 50))
        with self._connect() as connection:
            rows = connection.execute(
                f"""
                SELECT id, session_id, role, content, created_at, metadata
                FROM memory_records
                WHERE {where}
                ORDER BY created_at DESC
                LIMIT ?
                """,
                parameters,
            ).fetchall()
        scored = [
            (_similarity(query_tokens, _tokens(record.content)), record)
            for record in (_row_to_record(row) for row in rows)
        ]
        scored.sort(key=lambda pair: (pair[0], pair[1].created_at), reverse=True)
        return [
            record.model_copy(update={"score": score})
            for score, record in scored[:limit]
            if score > 0
        ]

    async def search_async(
        self,
        query: str,
        *,
        session_id: str | None = None,
        limit: int = 5,
    ) -> list[MemoryRecord]:
        return await asyncio.to_thread(
            self.search,
            query,
            session_id=session_id,
            limit=limit,
        )

    def get_summary(self, session_id: str) -> str | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT summary FROM memory_summaries WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        return str(row["summary"]) if row else None

    async def get_summary_async(self, session_id: str) -> str | None:
        return await asyncio.to_thread(self.get_summary, session_id)

    def set_summary(self, session_id: str, summary: str) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO memory_summaries (session_id, summary, updated_at)
                VALUES (?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(session_id) DO UPDATE SET
                    summary = excluded.summary,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (session_id, summary),
            )

    async def set_summary_async(self, session_id: str, summary: str) -> None:
        await asyncio.to_thread(self.set_summary, session_id, summary)

    def clear(self, session_id: str | None = None) -> None:
        with self._connect() as connection:
            if session_id is None:
                connection.execute("DELETE FROM memory_records")
                connection.execute("DELETE FROM memory_summaries")
            else:
                connection.execute(
                    "DELETE FROM memory_records WHERE session_id = ?",
                    (session_id,),
                )
                connection.execute(
                    "DELETE FROM memory_summaries WHERE session_id = ?",
                    (session_id,),
                )

    async def clear_async(self, session_id: str | None = None) -> None:
        await asyncio.to_thread(self.clear, session_id)


def _row_to_record(row: sqlite3.Row) -> MemoryRecord:
    metadata = json.loads(str(row["metadata"]))
    return MemoryRecord(
        id=str(row["id"]),
        session_id=str(row["session_id"]),
        role=str(row["role"]),
        content=str(row["content"]),
        created_at=datetime.fromisoformat(str(row["created_at"])),
        metadata=metadata if isinstance(metadata, dict) else {},
    )
