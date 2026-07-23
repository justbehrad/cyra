"""SQLite exact and semantic cache."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path

from cyra.cache.base import BaseCache, CacheEntry, cosine_similarity
from cyra.memory.vector import HashEmbedding


class SQLiteCache(BaseCache):
    """Durable cache using SQLite and dependency-free semantic vectors."""

    def __init__(
        self,
        path: str | Path = ".cyra/cache.db",
        ttl: int | None = 3600,
        *,
        semantic_scan_limit: int = 2000,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.ttl = ttl
        self.semantic_scan_limit = semantic_scan_limit
        self.embedding = HashEmbedding()
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 30000")
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS cache_entries (
                    key TEXT PRIMARY KEY,
                    prompt TEXT NOT NULL,
                    response TEXT NOT NULL,
                    vector TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    expires_at TEXT
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_cache_expiry ON cache_entries(expires_at)"
            )

    def get(self, key: str) -> CacheEntry | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM cache_entries WHERE key = ?",
                (key,),
            ).fetchone()
            if row is None:
                return None
            entry = _from_row(row)
            if entry.expired:
                connection.execute("DELETE FROM cache_entries WHERE key = ?", (key,))
                return None
            return entry

    async def get_async(self, key: str) -> CacheEntry | None:
        return await asyncio.to_thread(self.get, key)

    def set(self, entry: CacheEntry) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO cache_entries
                    (key, prompt, response, vector, created_at, expires_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    prompt = excluded.prompt,
                    response = excluded.response,
                    vector = excluded.vector,
                    created_at = excluded.created_at,
                    expires_at = excluded.expires_at
                """,
                (
                    entry.key,
                    entry.prompt,
                    entry.response.model_dump_json(),
                    json.dumps(entry.vector),
                    entry.created_at.isoformat(),
                    entry.expires_at.isoformat() if entry.expires_at else None,
                ),
            )

    async def set_async(self, entry: CacheEntry) -> None:
        await asyncio.to_thread(self.set, entry)

    def find_similar(self, prompt: str, *, threshold: float = 0.92) -> CacheEntry | None:
        target = self.embedding(prompt)
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM cache_entries
                WHERE expires_at IS NULL OR expires_at > CURRENT_TIMESTAMP
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (self.semantic_scan_limit,),
            ).fetchall()
        best: tuple[float, CacheEntry] | None = None
        for row in rows:
            entry = _from_row(row)
            score = cosine_similarity(target, entry.vector)
            if score >= threshold and (best is None or score > best[0]):
                best = (score, entry)
        return best[1] if best else None

    async def find_similar_async(
        self,
        prompt: str,
        *,
        threshold: float = 0.92,
    ) -> CacheEntry | None:
        return await asyncio.to_thread(self.find_similar, prompt, threshold=threshold)

    def clear(self) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM cache_entries")

    async def clear_async(self) -> None:
        await asyncio.to_thread(self.clear)


def _from_row(row: sqlite3.Row) -> CacheEntry:
    return CacheEntry(
        key=str(row["key"]),
        prompt=str(row["prompt"]),
        response=json.loads(str(row["response"])),
        vector=json.loads(str(row["vector"])),
        created_at=str(row["created_at"]),
        expires_at=str(row["expires_at"]) if row["expires_at"] else None,
    )
