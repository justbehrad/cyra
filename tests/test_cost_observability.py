from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from cyra.cost import calculate_cost, enforce_budget, estimate_cost
from cyra.exceptions import BudgetExceededError
from cyra.observability import RequestEvent, SQLiteTelemetry
from cyra.types import ModelSpec, Usage, UsageStats


def _spec() -> ModelSpec:
    return ModelSpec(
        provider="x",
        model="m",
        quality=1,
        speed=1,
        reasoning=1,
        input_cost_per_million=2,
        output_cost_per_million=4,
    )


def test_cost_calculation_and_budget() -> None:
    assert (
        calculate_cost(
            _spec(),
            Usage(input_tokens=1_000_000, output_tokens=500_000),
        )
        == 4.0
    )
    estimate = estimate_cost(_spec(), "hello", estimated_output_tokens=100)
    with pytest.raises(BudgetExceededError):
        enforce_budget(
            estimate,
            today=UsageStats(period="today", cost_usd=5),
            month=UsageStats(period="month", cost_usd=5),
            daily_budget=5,
            monthly_budget=None,
        )


def test_sqlite_telemetry_stats(tmp_path: Path) -> None:
    telemetry = SQLiteTelemetry(tmp_path / "telemetry.db")
    telemetry.record(
        RequestEvent(
            request_id="r",
            timestamp=datetime.now(timezone.utc),
            status="success",
            provider="p",
            model="m",
            input_tokens=10,
            output_tokens=20,
            cost_usd=0.5,
            latency_ms=100,
        )
    )
    stats = telemetry.stats("today")
    assert stats.requests == 1
    assert stats.output_tokens == 20
    assert stats.cost_usd == 0.5
