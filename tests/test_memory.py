from __future__ import annotations

from pathlib import Path

import pytest

from cyra.memory import InMemoryMemory, MemoryRecord, SQLiteMemory


@pytest.mark.parametrize("backend_name", ["memory", "sqlite"])
def test_memory_crud(tmp_path: Path, backend_name: str) -> None:
    memory = InMemoryMemory() if backend_name == "memory" else SQLiteMemory(tmp_path / "memory.db")
    record = MemoryRecord(session_id="s1", role="user", content="My name is Behrad")
    memory.add(record)
    memory.set_summary("s1", "User is Behrad")

    assert memory.recent("s1")[0].content == "My name is Behrad"
    assert memory.search("Behrad", session_id="s1")[0].id == record.id
    assert memory.get_summary("s1") == "User is Behrad"

    memory.clear("s1")
    assert memory.recent("s1") == []


@pytest.mark.asyncio
async def test_sqlite_memory_async(tmp_path: Path) -> None:
    memory = SQLiteMemory(tmp_path / "async.db")
    record = MemoryRecord(session_id="s", role="assistant", content="async fact")
    await memory.add_async(record)
    assert (await memory.search_async("fact"))[0].content == "async fact"
    await memory.set_summary_async("s", "summary")
    assert await memory.get_summary_async("s") == "summary"
