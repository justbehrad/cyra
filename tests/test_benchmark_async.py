from __future__ import annotations

from collections.abc import Callable

import pytest

from cyra import AI
from cyra.benchmark import BenchmarkRunner
from cyra.exceptions import ProviderError
from cyra.testing import GoldenCase, GoldenDataset, MockValue


@pytest.mark.asyncio
async def test_async_benchmark_success_and_error(
    ai_factory: Callable[[list[MockValue] | None], AI],
) -> None:
    ai = ai_factory(
        [
            "expected",
            ProviderError("failed", provider="mock"),
        ]
    )
    dataset = GoldenDataset(
        cases=[
            GoldenCase(id="one", prompt="one", expected_contains=["expected"]),
            GoldenCase(id="two", prompt="two"),
        ]
    )
    report = await BenchmarkRunner(ai, concurrency=1).run_async(
        dataset,
        [("mock", "mock-model")],
    )
    assert report.results[0].score == 1.0
    assert report.results[1].error is not None
