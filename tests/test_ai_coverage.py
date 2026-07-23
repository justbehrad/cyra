from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Iterator
from pathlib import Path

import pytest
from pydantic import BaseModel

from cyra import AI, ModelCatalog, ModelSpec, ProviderRegistry
from cyra.ai import _extract_json, _summarize
from cyra.config import Settings
from cyra.exceptions import (
    AllProvidersFailedError,
    BudgetExceededError,
    ProviderError,
    StructuredOutputError,
)
from cyra.memory import InMemoryMemory, MemoryRecord
from cyra.observability import InMemoryTelemetry
from cyra.testing import MockProvider, MockValue
from cyra.types import ProviderRequest, StreamChunk, UsageStats


def _spec(name: str, *, quality: float = 0.8, cost: float = 1.0) -> ModelSpec:
    return ModelSpec(
        provider=name,
        model=f"{name}-model",
        quality=quality,
        speed=quality,
        reasoning=quality,
        input_cost_per_million=cost,
        output_cost_per_million=cost,
    )


def _ai(
    providers: dict[str, MockProvider],
    *,
    settings: Settings | None = None,
    memory: InMemoryMemory | None = None,
) -> AI:
    return AI(
        providers=providers,
        catalog=ModelCatalog([_spec(name) for name in providers]),
        settings=settings or Settings(telemetry_enabled=False),
        memory=memory,
        telemetry=InMemoryTelemetry(),
    )


def test_init_properties_cost_models_savings_and_context_manager(tmp_path: Path) -> None:
    provider = MockProvider(["ok"])
    settings = Settings(
        telemetry_enabled=True,
        data_dir=tmp_path,
        daily_budget_usd=1,
        monthly_budget_usd=10,
    )
    ai = AI(
        providers={"mock": provider},
        catalog=ModelCatalog(
            [
                _spec("mock", quality=1.0, cost=10),
                ModelSpec(
                    provider="mock",
                    model="cheap",
                    quality=0.96,
                    speed=1,
                    reasoning=0.9,
                    input_cost_per_million=1,
                    output_cost_per_million=1,
                ),
            ]
        ),
        settings=settings,
    )
    ai.budget_daily = 2
    ai.budget_monthly = 20
    assert ai.budget_daily == 2
    assert ai.budget_monthly == 20
    assert ai.cost("hello").estimated_cost_usd > 0
    assert len(ai.models()) == 2
    assert "cheap" in (ai.savings(provider="mock", model="mock-model") or "")
    with ai as entered:
        assert entered is ai


@pytest.mark.asyncio
async def test_async_stats_and_context_manager(
    ai_factory: Callable[[list[MockValue] | None], AI],
) -> None:
    ai = ai_factory(["ok"])
    await ai.ask_async("hello", use_cache=False)
    assert (await ai.stats_async("today")).requests == 1
    stats = await ai.stats_async()
    assert stats["today"].requests == 1
    async with ai as entered:
        assert entered is ai


def test_empty_prompts_and_structured_output_exhaustion(
    ai_factory: Callable[[list[MockValue] | None], AI],
) -> None:
    ai = ai_factory(["bad"])
    with pytest.raises(ValueError, match="prompt"):
        ai.ask(" ")

    class Result(BaseModel):
        value: int

    with pytest.raises(StructuredOutputError, match="Could not produce"):
        ai.generate(Result, prompt="value", retries=0)


@pytest.mark.asyncio
async def test_async_empty_prompt_and_structured_exhaustion(
    ai_factory: Callable[[list[MockValue] | None], AI],
) -> None:
    ai = ai_factory(["bad"])
    with pytest.raises(ValueError, match="prompt"):
        await ai.ask_async(" ")

    class Result(BaseModel):
        value: int

    with pytest.raises(StructuredOutputError, match="Could not produce"):
        await ai.generate_async(Result, prompt="value", retries=0)


def test_sync_stream_cache_hit(
    ai_factory: Callable[[list[MockValue] | None], AI],
) -> None:
    ai = ai_factory(["cached"])
    assert ai.ask("same") == "cached"
    assert list(ai.stream("same")) == ["cached"]
    assert ai.stats("today").cache_hits == 1


@pytest.mark.asyncio
async def test_async_stream_cache_hit(
    ai_factory: Callable[[list[MockValue] | None], AI],
) -> None:
    ai = ai_factory(["cached"])
    assert await ai.ask_async("same") == "cached"
    assert [chunk async for chunk in ai.stream_async("same")] == ["cached"]
    assert (await ai.stats_async("today")).cache_hits == 1


class FailingStreamProvider(MockProvider):
    def __init__(self, *, name: str, emit: bool) -> None:
        super().__init__(name=name, default_model=f"{name}-model")
        self.emit = emit

    def stream(self, request: ProviderRequest) -> Iterator[StreamChunk]:
        if self.emit:
            yield StreamChunk(
                text="partial",
                provider=self.name,
                model=request.model,
                request_id=request.request_id,
            )
        raise ProviderError("stream failed", provider=self.name, retryable=True)

    async def stream_async(self, request: ProviderRequest) -> AsyncIterator[StreamChunk]:
        if self.emit:
            yield StreamChunk(
                text="partial",
                provider=self.name,
                model=request.model,
                request_id=request.request_id,
            )
        raise ProviderError("stream failed", provider=self.name, retryable=True)


def test_stream_fallback_and_post_emit_failure() -> None:
    bad = FailingStreamProvider(name="bad", emit=False)
    good = MockProvider(["recovered"], name="good", default_model="good-model")
    ai = AI(
        providers=ProviderRegistry({"bad": bad, "good": good}),
        catalog=ModelCatalog([_spec("bad", quality=1), _spec("good", quality=0.5)]),
        settings=Settings(telemetry_enabled=False),
        telemetry=InMemoryTelemetry(),
    )
    assert "".join(ai.stream("hello", use_cache=False)) == "recovered"

    emitted = _ai({"bad": FailingStreamProvider(name="bad", emit=True)})
    iterator = emitted.stream("hello", use_cache=False)
    assert next(iterator) == "partial"
    with pytest.raises(ProviderError, match="stream failed"):
        next(iterator)


@pytest.mark.asyncio
async def test_async_stream_fallback_post_emit_and_all_failed() -> None:
    bad = FailingStreamProvider(name="bad", emit=False)
    good = MockProvider(["recovered"], name="good", default_model="good-model")
    ai = AI(
        providers={"bad": bad, "good": good},
        catalog=ModelCatalog([_spec("bad", quality=1), _spec("good", quality=0.5)]),
        settings=Settings(telemetry_enabled=False),
        telemetry=InMemoryTelemetry(),
    )
    assert "".join([chunk async for chunk in ai.stream_async("hello", use_cache=False)]) == (
        "recovered"
    )

    emitted = _ai({"bad": FailingStreamProvider(name="bad", emit=True)})
    iterator = emitted.stream_async("hello", use_cache=False)
    assert await anext(iterator) == "partial"
    with pytest.raises(ProviderError, match="stream failed"):
        await anext(iterator)

    failed = _ai({"bad": FailingStreamProvider(name="bad", emit=False)})
    with pytest.raises(AllProvidersFailedError):
        _ = [chunk async for chunk in failed.stream_async("hello", use_cache=False)]


def test_all_sync_providers_failed_records_error() -> None:
    provider = MockProvider(
        [ProviderError("down", provider="mock", retryable=True)],
        name="mock",
        default_model="mock-model",
    )
    ai = _ai({"mock": provider})
    with pytest.raises(AllProvidersFailedError):
        ai.ask("hello", use_cache=False)
    assert ai.stats("today").errors == 1


@pytest.mark.asyncio
async def test_all_async_providers_failed_records_error() -> None:
    provider = MockProvider(
        [ProviderError("down", provider="mock", retryable=True)],
        name="mock",
        default_model="mock-model",
    )
    ai = _ai({"mock": provider})
    with pytest.raises(AllProvidersFailedError):
        await ai.ask_async("hello", use_cache=False)
    assert (await ai.stats_async("today")).errors == 1


def test_summary_relevant_memory_and_guard_context() -> None:
    memory = InMemoryMemory()
    memory.add(MemoryRecord(session_id="s", role="user", content="remember alpha"))
    memory.add(MemoryRecord(session_id="s", role="assistant", content="middle"))
    memory.add(MemoryRecord(session_id="s", role="user", content="recent"))
    memory.set_summary("s", "known summary")
    settings = Settings(
        telemetry_enabled=False,
        memory_recent_messages=2,
        memory_session_id="s",
    )
    provider = MockProvider(["safe"], name="mock", default_model="mock-model")
    ai = AI(
        providers={"mock": provider},
        catalog=ModelCatalog([_spec("mock")]),
        settings=settings,
        memory=memory,
        telemetry=InMemoryTelemetry(),
        system_prompt="system prompt",
    )
    assert ai.ask("email a@example.com about alpha", guard=True, use_cache=False) == "safe"
    contents = [message.content for message in provider.requests[0].messages]
    assert contents[0] == "system prompt"
    assert any("known summary" in content for content in contents)
    assert any("Relevant memory" in content for content in contents)
    assert all("a@example.com" not in content for content in contents)


@pytest.mark.asyncio
async def test_async_summary_relevant_memory() -> None:
    memory = InMemoryMemory()
    memory.add(MemoryRecord(session_id="s", role="user", content="remember alpha"))
    memory.add(MemoryRecord(session_id="s", role="assistant", content="middle"))
    memory.add(MemoryRecord(session_id="s", role="user", content="recent"))
    memory.set_summary("s", "known summary")
    settings = Settings(
        telemetry_enabled=False,
        memory_recent_messages=2,
        memory_session_id="s",
    )
    provider = MockProvider(["safe"], name="mock", default_model="mock-model")
    ai = AI(
        providers={"mock": provider},
        catalog=ModelCatalog([_spec("mock")]),
        settings=settings,
        memory=memory,
        telemetry=InMemoryTelemetry(),
        system_prompt="system prompt",
    )
    assert await ai.ask_async("alpha", use_cache=False) == "safe"
    assert any("Relevant memory" in item.content for item in provider.requests[0].messages)


def test_context_summarization_and_helpers() -> None:
    settings = Settings(telemetry_enabled=False, max_context_tokens=1000)
    provider = MockProvider(["x" * 5000], name="mock", default_model="mock-model")
    memory = InMemoryMemory()
    ai = _ai({"mock": provider}, settings=settings, memory=memory)
    ai.ask("long", use_cache=False)
    assert memory.get_summary("default") is not None

    assert _extract_json('```json\n{"value": 1}\n```') == '{"value": 1}'
    assert _extract_json("prefix [1, 2]") == "[1, 2]"
    records = [
        MemoryRecord(session_id="s", role="user", content=f" item   {index} ")
        for index in range(12)
    ]
    assert "item 0" in _summarize(records)


@pytest.mark.asyncio
async def test_async_context_summarization() -> None:
    settings = Settings(telemetry_enabled=False, max_context_tokens=1000)
    provider = MockProvider(["x" * 5000], name="mock", default_model="mock-model")
    memory = InMemoryMemory()
    ai = _ai({"mock": provider}, settings=settings, memory=memory)
    await ai.ask_async("long", use_cache=False)
    assert await memory.get_summary_async("default") is not None


def test_budget_switch_and_hard_limit() -> None:
    telemetry = InMemoryTelemetry()
    provider = MockProvider(["ok"], name="mock", default_model="mock-model")
    ai = AI(
        providers={"mock": provider},
        catalog=ModelCatalog([_spec("mock", cost=1_000_000)]),
        settings=Settings(telemetry_enabled=False, daily_budget_usd=0.1),
        telemetry=telemetry,
    )
    telemetry.stats = lambda period="today": UsageStats(period=period, cost_usd=0.09)  # type: ignore[method-assign]
    assert ai.cost("hello").model == "mock-model"
    with pytest.raises(BudgetExceededError):
        ai.ask("hello", use_cache=False)
