"""Optional PostgreSQL conversation memory."""

from __future__ import annotations

import asyncio
import importlib
import json
from datetime import datetime
from typing import Any

from cyra.exceptions import ConfigurationError, MemoryBackendError
from cyra.memory.base import BaseMemory, MemoryRecord


class PostgreSQLMemory(BaseMemory):
    """Durable PostgreSQL backend using the optional `psycopg` extra."""

    def __init__(self, dsn: str, *, table_prefix: str = "cyra") -> None:
        if not table_prefix.replace("_", "").isalnum():
            raise ValueError("table_prefix must contain only letters, digits, and underscores")
        self.dsn = dsn
        self.records_table = f"{table_prefix}_memory_records"
        self.summaries_table = f"{table_prefix}_memory_summaries"
        self._psycopg = _load_psycopg()
        self._initialize()

    def _connect(self) -> Any:
        return self._psycopg.connect(self.dsn)

    def _initialize(self) -> None:
        with self._connect() as connection, connection.cursor() as cursor:
            cursor.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.records_table} (
                    id UUID PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL,
                    metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb
                )
                """
            )
            cursor.execute(
                f"""
                CREATE INDEX IF NOT EXISTS idx_{self.records_table}_session_created
                ON {self.records_table}(session_id, created_at DESC)
                """
            )
            cursor.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.summaries_table} (
                    session_id TEXT PRIMARY KEY,
                    summary TEXT NOT NULL,
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
                """
            )

    def add(self, record: MemoryRecord) -> None:
        with self._connect() as connection, connection.cursor() as cursor:
            cursor.execute(
                f"""
                INSERT INTO {self.records_table}
                    (id, session_id, role, content, created_at, metadata)
                VALUES (%s, %s, %s, %s, %s, %s::jsonb)
                ON CONFLICT(id) DO UPDATE SET
                    content = excluded.content,
                    metadata = excluded.metadata
                """,
                (
                    record.id,
                    record.session_id,
                    record.role,
                    record.content,
                    record.created_at,
                    json.dumps(record.metadata),
                ),
            )

    async def add_async(self, record: MemoryRecord) -> None:
        await asyncio.to_thread(self.add, record)

    def recent(self, session_id: str, limit: int = 20) -> list[MemoryRecord]:
        with self._connect() as connection, connection.cursor() as cursor:
            cursor.execute(
                f"""
                SELECT id, session_id, role, content, created_at, metadata
                FROM {self.records_table}
                WHERE session_id = %s
                ORDER BY created_at DESC
                LIMIT %s
                """,
                (session_id, limit),
            )
            rows = cursor.fetchall()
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
        session_clause = "AND session_id = %s" if session_id is not None else ""
        parameters: list[object] = [query]
        if session_id is not None:
            parameters.append(session_id)
        parameters.append(limit)
        with self._connect() as connection, connection.cursor() as cursor:
            cursor.execute(
                f"""
                SELECT id, session_id, role, content, created_at, metadata,
                       ts_rank_cd(
                           to_tsvector('simple', content),
                           plainto_tsquery('simple', %s)
                       ) AS rank
                FROM {self.records_table}
                WHERE to_tsvector('simple', content)
                      @@ plainto_tsquery('simple', %s)
                      {session_clause}
                ORDER BY rank DESC, created_at DESC
                LIMIT %s
                """,
                [query, *parameters],
            )
            rows = cursor.fetchall()
        return [_row_to_record(row).model_copy(update={"score": float(row[6])}) for row in rows]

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
        with self._connect() as connection, connection.cursor() as cursor:
            cursor.execute(
                f"SELECT summary FROM {self.summaries_table} WHERE session_id = %s",
                (session_id,),
            )
            row = cursor.fetchone()
        return str(row[0]) if row else None

    async def get_summary_async(self, session_id: str) -> str | None:
        return await asyncio.to_thread(self.get_summary, session_id)

    def set_summary(self, session_id: str, summary: str) -> None:
        with self._connect() as connection, connection.cursor() as cursor:
            cursor.execute(
                f"""
                INSERT INTO {self.summaries_table}(session_id, summary)
                VALUES (%s, %s)
                ON CONFLICT(session_id) DO UPDATE SET
                    summary = excluded.summary,
                    updated_at = NOW()
                """,
                (session_id, summary),
            )

    async def set_summary_async(self, session_id: str, summary: str) -> None:
        await asyncio.to_thread(self.set_summary, session_id, summary)

    def clear(self, session_id: str | None = None) -> None:
        with self._connect() as connection, connection.cursor() as cursor:
            if session_id is None:
                cursor.execute(f"TRUNCATE {self.records_table}, {self.summaries_table}")
            else:
                cursor.execute(
                    f"DELETE FROM {self.records_table} WHERE session_id = %s",
                    (session_id,),
                )
                cursor.execute(
                    f"DELETE FROM {self.summaries_table} WHERE session_id = %s",
                    (session_id,),
                )

    async def clear_async(self, session_id: str | None = None) -> None:
        await asyncio.to_thread(self.clear, session_id)


def _load_psycopg() -> Any:
    try:
        return importlib.import_module("psycopg")
    except ImportError as exc:
        raise ConfigurationError(
            "PostgreSQLMemory requires `pip install 'cyra-ai[postgres]'`"
        ) from exc


def _row_to_record(row: Any) -> MemoryRecord:
    try:
        metadata = row[5] if isinstance(row[5], dict) else json.loads(row[5])
        return MemoryRecord(
            id=str(row[0]),
            session_id=str(row[1]),
            role=str(row[2]),
            content=str(row[3]),
            created_at=row[4] if isinstance(row[4], datetime) else datetime.fromisoformat(row[4]),
            metadata=metadata,
        )
    except (IndexError, TypeError, ValueError) as exc:
        raise MemoryBackendError("Invalid PostgreSQL memory row") from exc
