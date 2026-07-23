from __future__ import annotations

from collections.abc import Callable

import pytest
from pydantic import BaseModel

from cyra import AI
from cyra.testing import MockProvider, MockValue


def test_ask_and_semantic_cache(
    ai_factory: Callable[[list[MockValue] | None], AI],
) -> None:
    ai = ai_factory(["Paris"])
    first = ai.ask("What is the capital of France?", return_response=True)
    second = ai.ask("What is the capital of France?", return_response=True)
    provider = ai.providers.get("mock")

    assert first.text == "Paris"
    assert second.text == "Paris"
    assert second.cache_hit is True
    assert isinstance(provider, MockProvider)
    assert len(provider.requests) == 1


@pytest.mark.asyncio
async def test_ask_async_and_memory_context(
    ai_factory: Callable[[list[MockValue] | None], AI],
) -> None:
    ai = ai_factory(["Noted", "Your name is Behrad"])
    await ai.ask_async("My name is Behrad", use_cache=False)
    answer = await ai.ask_async("What is my name?", use_cache=False)
    provider = ai.providers.get("mock")

    assert answer == "Your name is Behrad"
    assert isinstance(provider, MockProvider)
    second_messages = provider.requests[1].messages
    assert any("My name is Behrad" in message.content for message in second_messages)


def test_sync_stream(ai_factory: Callable[[list[MockValue] | None], AI]) -> None:
    ai = ai_factory(["a long streamed response"])
    assert "".join(ai.stream("stream", use_cache=False)) == "a long streamed response"


@pytest.mark.asyncio
async def test_async_stream(ai_factory: Callable[[list[MockValue] | None], AI]) -> None:
    ai = ai_factory(["async stream"])
    chunks = [chunk async for chunk in ai.stream_async("stream", use_cache=False)]
    assert "".join(chunks) == "async stream"


def test_structured_output_retries(
    ai_factory: Callable[[list[MockValue] | None], AI],
) -> None:
    class Recipe(BaseModel):
        title: str
        ingredients: list[str]

    ai = ai_factory(["not json", '{"title":"Pasta","ingredients":["pasta","salt"]}'])
    recipe = ai.generate(Recipe, prompt="Make pasta", retries=1)
    assert recipe.title == "Pasta"


@pytest.mark.asyncio
async def test_structured_output_async(
    ai_factory: Callable[[list[MockValue] | None], AI],
) -> None:
    class Result(BaseModel):
        value: int

    ai = ai_factory(['{"value":4}'])
    result = await ai.generate_async(Result, prompt="2+2")
    assert result.value == 4


def test_stats_include_success_and_cache(
    ai_factory: Callable[[list[MockValue] | None], AI],
) -> None:
    ai = ai_factory(["ok"])
    ai.ask("same")
    ai.ask("same")
    stats = ai.stats()
    assert stats["today"].requests == 2
    assert stats["today"].cache_hits == 1
