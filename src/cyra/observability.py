"""Request telemetry, aggregation, and arbitrary monitoring hooks."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from cyra.types import UsageStats

EventStatus = Literal["success", "error", "cache_hit"]
Hook = Callable[["RequestEvent"], None]


class RequestEvent(BaseModel):
    """Complete telemetry event for one logical request attempt."""

    request_id: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    status: EventStatus
    provider: str
    model: str
    prompt: str | None = None
    response: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    error_type: str | None = None
    error_message: str | None = None
    metadata: dict[str, str] = Field(default_factory=dict)


class BaseTelemetry(ABC):
    """Telemetry storage contract."""

    @abstractmethod
    def record(self, event: RequestEvent) -> None:
        """Store a request event."""

    @abstractmethod
    async def record_async(self, event: RequestEvent) -> None:
        """Store a request event asynchronously."""

    @abstractmethod
    def stats(self, period: Literal["today", "month", "all"] = "today") -> UsageStats:
        """Aggregate usage."""

    @abstractmethod
    async def stats_async(
        self,
        period: Literal["today", "month", "all"] = "today",
    ) -> UsageStats:
        """Aggregate usage asynchronously."""


class InMemoryTelemetry(BaseTelemetry):
    """Thread-safe telemetry store for tests and embedded usage."""

    def __init__(self, hooks: list[Hook] | None = None) -> None:
        self.events: list[RequestEvent] = []
        self.hooks = list(hooks or [])
        self._lock = threading.RLock()

    def record(self, event: RequestEvent) -> None:
        with self._lock:
            self.events.append(event.model_copy(deep=True))
        for hook in self.hooks:
            hook(event)

    async def record_async(self, event: RequestEvent) -> None:
        self.record(event)
        await asyncio.sleep(0)

    def stats(self, period: Literal["today", "month", "all"] = "today") -> UsageStats:
        now = datetime.now(timezone.utc)
        with self._lock:
            events = [
                event
                for event in self.events
                if period == "all"
                or (period == "today" and event.timestamp.date() == now.date())
                or (
                    period == "month"
                    and event.timestamp.year == now.year
                    and event.timestamp.month == now.month
                )
            ]
        return _aggregate(events, period)

    async def stats_async(
        self,
        period: Literal["today", "month", "all"] = "today",
    ) -> UsageStats:
        await asyncio.sleep(0)
        return self.stats(period)


class SQLiteTelemetry(BaseTelemetry):
    """Durable telemetry and cost ledger."""

    def __init__(
        self,
        path: str | Path = ".cyra/telemetry.db",
        hooks: list[Hook] | None = None,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.hooks = list(hooks or [])
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 30000")
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS request_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    request_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    status TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    prompt TEXT,
                    response TEXT,
                    input_tokens INTEGER NOT NULL,
                    output_tokens INTEGER NOT NULL,
                    cost_usd REAL NOT NULL,
                    latency_ms REAL NOT NULL,
                    error_type TEXT,
                    error_message TEXT,
                    metadata TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_events_timestamp
                    ON request_events(timestamp);
                CREATE INDEX IF NOT EXISTS idx_events_provider_model
                    ON request_events(provider, model);
                """
            )

    def record(self, event: RequestEvent) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO request_events (
                    request_id, timestamp, status, provider, model, prompt, response,
                    input_tokens, output_tokens, cost_usd, latency_ms, error_type,
                    error_message, metadata
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.request_id,
                    event.timestamp.isoformat(),
                    event.status,
                    event.provider,
                    event.model,
                    event.prompt,
                    event.response,
                    event.input_tokens,
                    event.output_tokens,
                    event.cost_usd,
                    event.latency_ms,
                    event.error_type,
                    event.error_message,
                    json.dumps(event.metadata, ensure_ascii=False),
                ),
            )
        for hook in self.hooks:
            hook(event)

    async def record_async(self, event: RequestEvent) -> None:
        await asyncio.to_thread(self.record, event)

    def stats(self, period: Literal["today", "month", "all"] = "today") -> UsageStats:
        now = datetime.now(timezone.utc)
        where = ""
        parameters: tuple[str, ...] = ()
        if period == "today":
            where = "WHERE timestamp >= ?"
            parameters = (datetime(now.year, now.month, now.day, tzinfo=timezone.utc).isoformat(),)
        elif period == "month":
            where = "WHERE timestamp >= ?"
            parameters = (datetime(now.year, now.month, 1, tzinfo=timezone.utc).isoformat(),)
        with self._connect() as connection:
            row = connection.execute(
                f"""
                SELECT
                    COUNT(*) AS requests,
                    COALESCE(SUM(input_tokens), 0) AS input_tokens,
                    COALESCE(SUM(output_tokens), 0) AS output_tokens,
                    COALESCE(SUM(cost_usd), 0.0) AS cost_usd,
                    COALESCE(AVG(latency_ms), 0.0) AS average_latency_ms,
                    COALESCE(SUM(CASE WHEN status = 'cache_hit' THEN 1 ELSE 0 END), 0)
                        AS cache_hits,
                    COALESCE(SUM(CASE WHEN status = 'error' THEN 1 ELSE 0 END), 0)
                        AS errors
                FROM request_events
                {where}
                """,
                parameters,
            ).fetchone()
        return UsageStats(
            period=period,
            requests=int(row["requests"]),
            input_tokens=int(row["input_tokens"]),
            output_tokens=int(row["output_tokens"]),
            cost_usd=float(row["cost_usd"]),
            average_latency_ms=float(row["average_latency_ms"]),
            cache_hits=int(row["cache_hits"]),
            errors=int(row["errors"]),
        )

    async def stats_async(
        self,
        period: Literal["today", "month", "all"] = "today",
    ) -> UsageStats:
        return await asyncio.to_thread(self.stats, period)


def _aggregate(events: list[RequestEvent], period: str) -> UsageStats:
    latency = sum(event.latency_ms for event in events)
    return UsageStats(
        period=period,
        requests=len(events),
        input_tokens=sum(event.input_tokens for event in events),
        output_tokens=sum(event.output_tokens for event in events),
        cost_usd=sum(event.cost_usd for event in events),
        average_latency_ms=latency / len(events) if events else 0.0,
        cache_hits=sum(event.status == "cache_hit" for event in events),
        errors=sum(event.status == "error" for event in events),
    )
