from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from cyra.exceptions import MemoryBackendError
from cyra.memory import MemoryRecord
from cyra.memory.postgres import PostgreSQLMemory, _row_to_record


class FakeCursor:
    def __init__(self, connection: FakeConnection) -> None:
        self.connection = connection
        self.last_sql = ""

    def __enter__(self) -> FakeCursor:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def execute(self, sql: str, parameters: object = None) -> None:
        self.last_sql = sql
        self.connection.executed.append((" ".join(sql.split()), parameters))

    def fetchall(self) -> list[tuple[object, ...]]:
        if "ts_rank_cd" in self.last_sql:
            return [(*self.connection.row, 0.75)]
        if "SELECT id, session_id" in self.last_sql:
            return [self.connection.row]
        return []

    def fetchone(self) -> tuple[str] | None:
        if "SELECT summary" in self.last_sql:
            return (self.connection.summary,) if self.connection.summary is not None else None
        return None


class FakeConnection:
    def __init__(self, row: tuple[object, ...]) -> None:
        self.row = row
        self.summary: str | None = "summary"
        self.executed: list[tuple[str, object]] = []

    def __enter__(self) -> FakeConnection:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def cursor(self) -> FakeCursor:
        return FakeCursor(self)


def _memory(monkeypatch: pytest.MonkeyPatch) -> tuple[PostgreSQLMemory, FakeConnection]:
    row = (
        "id",
        "session",
        "user",
        "hello world",
        datetime.now(timezone.utc),
        {"source": "test"},
    )
    connection = FakeConnection(row)
    module = SimpleNamespace(connect=lambda dsn: connection)
    monkeypatch.setattr("cyra.memory.postgres._load_psycopg", lambda: module)
    return PostgreSQLMemory("postgresql://example/test"), connection


def test_postgres_memory_sync_crud(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="table_prefix"):
        PostgreSQLMemory("postgresql://example/test", table_prefix="bad-prefix")
    memory, connection = _memory(monkeypatch)
    record = MemoryRecord(session_id="session", role="user", content="hello world")
    memory.add(record)
    assert memory.recent("session")[0].content == "hello world"
    assert memory.search("hello")[0].score == 0.75
    assert memory.search("hello", session_id="session")[0].metadata["source"] == "test"
    assert memory.get_summary("session") == "summary"
    connection.summary = None
    assert memory.get_summary("missing") is None
    memory.set_summary("session", "new")
    memory.clear("session")
    memory.clear()
    sql = "\n".join(item[0] for item in connection.executed)
    assert "CREATE TABLE IF NOT EXISTS" in sql
    assert "INSERT INTO cyra_memory_records" in sql
    assert "DELETE FROM cyra_memory_records" in sql
    assert "TRUNCATE" in sql


@pytest.mark.asyncio
async def test_postgres_memory_async_crud(monkeypatch: pytest.MonkeyPatch) -> None:
    memory, _ = _memory(monkeypatch)
    record = MemoryRecord(session_id="session", role="assistant", content="async")
    await memory.add_async(record)
    assert (await memory.recent_async("session"))[0].content == "hello world"
    assert (await memory.search_async("hello", session_id="session"))[0].score == 0.75
    assert await memory.get_summary_async("session") == "summary"
    await memory.set_summary_async("session", "new")
    await memory.clear_async("session")


def test_postgres_row_conversion_and_invalid_rows() -> None:
    record = _row_to_record(
        (
            "id",
            "s",
            "assistant",
            "text",
            "2026-07-23T00:00:00+00:00",
            '{"kind": "json"}',
        )
    )
    assert record.metadata == {"kind": "json"}
    with pytest.raises(MemoryBackendError, match="Invalid PostgreSQL"):
        _row_to_record(("short",))
    with pytest.raises(MemoryBackendError, match="Invalid PostgreSQL"):
        _row_to_record(("id", "s", "invalid-role", "text", "bad-date", {}))
