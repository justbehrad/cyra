from __future__ import annotations

import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from cyra._sync import run_sync
from cyra.cache import InMemoryCache, SQLiteCache
from cyra.cache.base import CacheEntry, cosine_similarity, make_entry
from cyra.catalog import ModelCatalog
from cyra.config import Settings
from cyra.cost import enforce_budget, near_budget, savings_suggestion
from cyra.exceptions import (
    AsyncContextError,
    BudgetExceededError,
    ConfigurationError,
    PluginError,
    WorkflowError,
)
from cyra.memory import InMemoryMemory, MemoryRecord
from cyra.observability import InMemoryTelemetry, RequestEvent, SQLiteTelemetry
from cyra.plugins import PLUGIN_GROUPS, PluginManager
from cyra.types import AIResponse, Media, ModelSpec, UsageStats
from cyra.workflow import Workflow, _evaluate


def _response(text: str = "ok") -> AIResponse:
    return AIResponse(request_id="r", text=text, provider="p", model="m")


def _spec(
    model: str,
    *,
    quality: float = 1.0,
    input_cost: float | None = 10.0,
    output_cost: float | None = 10.0,
) -> ModelSpec:
    return ModelSpec(
        provider="p",
        model=model,
        quality=quality,
        speed=0.5,
        reasoning=0.5,
        input_cost_per_million=input_cost,
        output_cost_per_million=output_cost,
    )


def test_settings_from_env_and_defaults(tmp_path: Path) -> None:
    settings = Settings.from_env(
        {
            "CYRA_DEFAULT_MODEL": " model ",
            "CYRA_DEFAULT_PROVIDER": " ",
            "CYRA_TIMEOUT_SECONDS": "12.5",
            "CYRA_MAX_RETRIES": "4",
            "CYRA_DATA_DIR": str(tmp_path),
            "CYRA_TELEMETRY_ENABLED": "off",
            "CYRA_LOG_CONTENT": "yes",
            "CYRA_MEMORY_SESSION_ID": "session",
            "CYRA_MAX_CONTEXT_TOKENS": "3000",
            "CYRA_MEMORY_RECENT_MESSAGES": "8",
            "CYRA_SEMANTIC_CACHE_THRESHOLD": "0.75",
            "CYRA_DAILY_BUDGET_USD": "2.5",
            "CYRA_MONTHLY_BUDGET_USD": "20",
        }
    )
    assert settings.default_model == "model"
    assert settings.default_provider is None
    assert settings.timeout_seconds == 12.5
    assert settings.max_retries == 4
    assert settings.data_dir == tmp_path
    assert settings.telemetry_enabled is False
    assert settings.log_content is True
    assert settings.daily_budget_usd == 2.5
    assert Settings.from_env({}).timeout_seconds == 60.0


def test_catalog_registration_queries_and_errors() -> None:
    first = _spec("one")
    second = _spec("two")
    catalog = ModelCatalog([first])
    with pytest.raises(ConfigurationError, match="already exists"):
        catalog.register(first)
    with pytest.raises(ConfigurationError, match="Unknown model"):
        catalog.get("p", "missing")
    catalog.register(second)
    assert catalog.find("two") == [second]
    assert catalog.for_providers(["p"]) == [first, second]
    assert [item.model for item in catalog.all()] == ["one", "two"]


def test_cost_limits_and_savings_suggestion() -> None:
    stats = UsageStats(period="month", cost_usd=9.9)
    estimate = SimpleNamespace(estimated_cost_usd=0.2)
    with pytest.raises(BudgetExceededError, match="monthly"):
        enforce_budget(
            estimate,  # type: ignore[arg-type]
            today=UsageStats(period="today"),
            month=stats,
            daily_budget=None,
            monthly_budget=10.0,
        )
    assert near_budget(stats, 10.0)
    assert not near_budget(stats, None)
    current = _spec("premium", quality=1.0)
    cheap = _spec("cheap", quality=0.96, input_cost=1.0, output_cost=1.0)
    assert "p/cheap" in (savings_suggestion(current, [cheap]) or "")
    assert savings_suggestion(_spec("free", input_cost=0.0, output_cost=0.0), [cheap]) is None
    assert savings_suggestion(_spec("unknown", input_cost=None), [cheap]) is None
    assert savings_suggestion(current, [_spec("bad", quality=0.5)]) is None


def test_media_paths_and_unknown_mime(tmp_path: Path) -> None:
    image = tmp_path / "sample.png"
    image.write_bytes(b"png")
    media = Media.from_path(image)
    assert media.kind == "image"
    assert media.name == "sample.png"
    unknown = tmp_path / "sample.unknown-extension"
    unknown.write_bytes(b"x")
    with pytest.raises(ValueError, match="Cannot infer"):
        Media.from_path(unknown)
    forced = Media.from_path(unknown, kind="audio")
    assert forced.kind == "audio"
    assert _spec("unknown", input_cost=None).blended_cost == 100.0


def test_in_memory_cache_validation_expiry_eviction_and_similarity() -> None:
    with pytest.raises(ValueError, match="ttl"):
        InMemoryCache(ttl=0)
    with pytest.raises(ValueError, match="max_entries"):
        InMemoryCache(max_entries=0)

    cache = InMemoryCache(ttl=None, max_entries=1)
    first = make_entry("first", "hello", _response("first"), ttl=None)
    second = make_entry("second", "world", _response("second"), ttl=None)
    cache.set(first)
    cache.set(second)
    assert cache.get("first") is None
    assert cache.get("second") is not None
    assert cache.find_similar("unrelated", threshold=1.1) is None

    expired = CacheEntry(
        key="expired",
        prompt="old",
        response=_response(),
        vector=[1.0, 0.0],
        created_at=datetime.now(timezone.utc) - timedelta(seconds=2),
        expires_at=datetime.now(timezone.utc) - timedelta(seconds=1),
    )
    cache.set(expired)
    assert cache.get("expired") is None
    cache.clear()
    cache.set(expired)
    assert cache.find_similar("old", threshold=0.0) is None
    assert cosine_similarity([], []) == 0.0
    assert cosine_similarity([1.0], [1.0, 0.0]) == 0.0
    assert cosine_similarity([0.0], [0.0]) == 0.0


@pytest.mark.asyncio
async def test_cache_memory_and_telemetry_async_paths(tmp_path: Path) -> None:
    cache = SQLiteCache(tmp_path / "cache.db")
    entry = make_entry("key", "hello", _response(), ttl=cache.ttl)
    await cache.set_async(entry)
    assert await cache.get_async("key") is not None
    assert await cache.find_similar_async("hello", threshold=0.99) is not None
    await cache.clear_async()

    memory = InMemoryMemory()
    await memory.add_async(MemoryRecord(session_id="s", role="user", content="hello there"))
    assert (await memory.recent_async("s"))[0].content == "hello there"
    assert (await memory.search_async("hello", session_id="s"))[0].score is not None
    await memory.set_summary_async("s", "summary")
    assert await memory.get_summary_async("s") == "summary"
    await memory.clear_async()
    assert await memory.recent_async("s") == []
    assert memory.search("", session_id="s") == []

    called: list[str] = []
    telemetry = InMemoryTelemetry([lambda event: called.append(event.request_id)])
    event = RequestEvent(
        request_id="event",
        status="cache_hit",
        provider="p",
        model="m",
        latency_ms=10,
    )
    await telemetry.record_async(event)
    assert called == ["event"]
    assert (await telemetry.stats_async("all")).cache_hits == 1

    sqlite = SQLiteTelemetry(tmp_path / "telemetry.db", [lambda item: called.append(item.status)])
    await sqlite.record_async(event)
    assert (await sqlite.stats_async("month")).requests == 1
    assert sqlite.stats("all").requests == 1
    assert called[-1] == "cache_hit"


def test_plugin_discovery_loading_and_install_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    good = Mock()
    good.name = "demo"
    good.value = "package:plugin"
    good.dist = SimpleNamespace(name="cyra-demo")
    good.load.return_value = object()
    broken = Mock()
    broken.name = "broken"
    broken.value = "package:missing"
    broken.dist = None
    broken.load.side_effect = ImportError("missing")

    class EntryPoints:
        def select(self, *, group: str) -> list[Mock]:
            return [good, broken] if group == PLUGIN_GROUPS[0] else []

    monkeypatch.setattr("cyra.plugins.importlib.metadata.entry_points", lambda: EntryPoints())
    manager = PluginManager()
    assert [item.name for item in manager.discover()] == ["broken", "demo"]
    assert manager.load(PLUGIN_GROUPS[0], "demo") is good.load.return_value
    with pytest.raises(PluginError, match="Unknown plugin group"):
        manager.load("unknown", "demo")
    with pytest.raises(PluginError, match="not installed"):
        manager.load(PLUGIN_GROUPS[0], "missing")
    with pytest.raises(PluginError, match="Could not load"):
        manager.load(PLUGIN_GROUPS[0], "broken")

    monkeypatch.setattr(
        "cyra.plugins.subprocess.run",
        Mock(side_effect=subprocess.CalledProcessError(3, ["pip"])),
    )
    with pytest.raises(PluginError, match="exit code 3"):
        manager.install("demo")


def test_workflow_expression_matrix_and_errors() -> None:
    assert _evaluate("not False and result == 'x'", {"result": "x"}) is True
    assert _evaluate("False or result != 'y'", {"result": "x"}) is True
    assert _evaluate("'x' in result and 'z' not in result", {"result": "xy"}) is True
    assert _evaluate("count > 1 and count >= 2", {"count": 2}) is True
    assert _evaluate("count < 3 and count <= 2", {"count": 2}) is True
    with pytest.raises(WorkflowError, match="Unknown condition variable"):
        _evaluate("missing == 1", {})
    with pytest.raises(WorkflowError, match="Invalid workflow condition"):
        Workflow().if_("(")
    with pytest.raises(WorkflowError, match="else_"):
        Workflow().else_()
    with pytest.raises(WorkflowError, match="must not be empty"):
        Workflow().prompt(" ")
    with pytest.raises(WorkflowError, match="not allowed"):
        Workflow().if_("result is None")


def test_run_sync_outside_loop() -> None:
    async def value() -> int:
        return 4

    assert run_sync(value()) == 4


@pytest.mark.asyncio
async def test_run_sync_rejects_active_loop() -> None:
    async def value() -> int:
        return 4

    with pytest.raises(AsyncContextError):
        run_sync(value())
