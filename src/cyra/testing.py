"""Mock providers, test decorators, and golden datasets."""

from __future__ import annotations

import asyncio
import functools
from collections import deque
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from pathlib import Path
from typing import Any, ParamSpec, TypeVar, cast

from pydantic import BaseModel, Field

from cyra.providers import BaseProvider
from cyra.types import AIResponse, ProviderRequest, StreamChunk, Usage

P = ParamSpec("P")
R = TypeVar("R")
MockValue = str | AIResponse | Exception


class MockProvider(BaseProvider):
    """Deterministic provider for unit tests and offline development."""

    def __init__(
        self,
        responses: Sequence[MockValue] | None = None,
        *,
        name: str = "mock",
        default_model: str = "mock-model",
        delay: float = 0.0,
    ) -> None:
        self.name = name
        self.default_model = default_model
        self.delay = delay
        self.responses: deque[MockValue] = deque(responses or ["Mock response"])
        self.requests: list[ProviderRequest] = []

    def complete(self, request: ProviderRequest) -> AIResponse:
        self.requests.append(request.model_copy(deep=True))
        value = self._next()
        if isinstance(value, Exception):
            raise value
        if isinstance(value, AIResponse):
            return value.model_copy(update={"request_id": request.request_id})
        return AIResponse(
            request_id=request.request_id,
            text=value,
            provider=self.name,
            model=request.model,
            usage=Usage(input_tokens=10, output_tokens=5),
            latency_ms=self.delay * 1000,
        )

    async def complete_async(self, request: ProviderRequest) -> AIResponse:
        if self.delay:
            await asyncio.sleep(self.delay)
        return self.complete(request)

    def stream(self, request: ProviderRequest) -> Iterator[StreamChunk]:
        response = self.complete(request)
        for token in _chunks(response.text):
            yield StreamChunk(
                text=token,
                provider=self.name,
                model=request.model,
                request_id=request.request_id,
            )

    async def stream_async(self, request: ProviderRequest) -> AsyncIterator[StreamChunk]:
        response = await self.complete_async(request)
        for token in _chunks(response.text):
            await asyncio.sleep(0)
            yield StreamChunk(
                text=token,
                provider=self.name,
                model=request.model,
                request_id=request.request_id,
            )

    def close(self) -> None:
        """No-op for compatibility."""

    async def close_async(self) -> None:
        """No-op for compatibility."""

    def _next(self) -> MockValue:
        if not self.responses:
            raise AssertionError("MockProvider has no queued responses")
        return self.responses.popleft()


class GoldenCase(BaseModel):
    """One benchmark input and its expectations."""

    id: str
    prompt: str
    expected_contains: list[str] = Field(default_factory=list)
    forbidden_contains: list[str] = Field(default_factory=list)
    metadata: dict[str, str] = Field(default_factory=dict)

    def score(self, response: str) -> float:
        """Return a deterministic score in [0, 1]."""
        checks = [phrase.casefold() in response.casefold() for phrase in self.expected_contains]
        checks.extend(
            phrase.casefold() not in response.casefold() for phrase in self.forbidden_contains
        )
        return sum(checks) / len(checks) if checks else 1.0


class GoldenDataset(BaseModel):
    """Named golden test dataset."""

    name: str = "golden"
    cases: list[GoldenCase]

    @classmethod
    def from_jsonl(cls, path: str | Path, *, name: str | None = None) -> GoldenDataset:
        """Load one JSON object per line."""
        cases = [
            GoldenCase.model_validate_json(line)
            for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        return cls(name=name or Path(path).stem, cases=cases)

    def to_jsonl(self, path: str | Path) -> None:
        """Write the dataset as JSON Lines."""
        text = "\n".join(case.model_dump_json() for case in self.cases) + "\n"
        Path(path).write_text(text, encoding="utf-8")


def test(
    *,
    expected_contains: Sequence[str] = (),
    tags: Sequence[str] = (),
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Attach Cyra test metadata without changing the function signature."""

    def decorator(function: Callable[P, R]) -> Callable[P, R]:
        metadata = {
            "expected_contains": list(expected_contains),
            "tags": list(tags),
        }

        @functools.wraps(function)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            return function(*args, **kwargs)

        typed_wrapper = cast(Any, wrapper)
        typed_wrapper.__cyra_test__ = metadata
        return wrapper

    return decorator


def _chunks(text: str, size: int = 12) -> Iterator[str]:
    for index in range(0, len(text), size):
        yield text[index : index + size]
