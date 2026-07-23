"""Golden-dataset benchmark runner."""

from __future__ import annotations

import asyncio
from time import perf_counter

from pydantic import BaseModel

from cyra.ai import AI
from cyra.testing import GoldenDataset


class BenchmarkCaseResult(BaseModel):
    """One case/model benchmark result."""

    case_id: str
    provider: str
    model: str
    response: str
    score: float
    latency_ms: float
    cost_usd: float
    error: str | None = None


class BenchmarkReport(BaseModel):
    """Complete benchmark report."""

    dataset: str
    results: list[BenchmarkCaseResult]

    @property
    def average_score(self) -> float:
        """Return mean deterministic score."""
        return sum(item.score for item in self.results) / len(self.results) if self.results else 0.0


class BenchmarkRunner:
    """Run golden cases against provider/model pairs."""

    def __init__(self, ai: AI, *, concurrency: int = 4) -> None:
        self.ai = ai
        self.concurrency = concurrency

    def run(
        self,
        dataset: GoldenDataset,
        models: list[tuple[str, str]],
    ) -> BenchmarkReport:
        """Run a synchronous benchmark."""
        results: list[BenchmarkCaseResult] = []
        for case in dataset.cases:
            for provider, model in models:
                started = perf_counter()
                try:
                    response = self.ai.ask(
                        case.prompt,
                        provider=provider,
                        model=model,
                        use_cache=False,
                        return_response=True,
                    )
                    results.append(
                        BenchmarkCaseResult(
                            case_id=case.id,
                            provider=provider,
                            model=model,
                            response=response.text,
                            score=case.score(response.text),
                            latency_ms=response.latency_ms,
                            cost_usd=response.cost_usd,
                        )
                    )
                except Exception as exc:
                    results.append(
                        BenchmarkCaseResult(
                            case_id=case.id,
                            provider=provider,
                            model=model,
                            response="",
                            score=0.0,
                            latency_ms=(perf_counter() - started) * 1000,
                            cost_usd=0.0,
                            error=f"{type(exc).__name__}: {exc}",
                        )
                    )
        return BenchmarkReport(dataset=dataset.name, results=results)

    async def run_async(
        self,
        dataset: GoldenDataset,
        models: list[tuple[str, str]],
    ) -> BenchmarkReport:
        """Run an asynchronous bounded-concurrency benchmark."""
        semaphore = asyncio.Semaphore(self.concurrency)

        async def execute(
            case_index: int,
            provider: str,
            model: str,
        ) -> BenchmarkCaseResult:
            case = dataset.cases[case_index]
            started = perf_counter()
            async with semaphore:
                try:
                    response = await self.ai.ask_async(
                        case.prompt,
                        provider=provider,
                        model=model,
                        use_cache=False,
                        return_response=True,
                    )
                    return BenchmarkCaseResult(
                        case_id=case.id,
                        provider=provider,
                        model=model,
                        response=response.text,
                        score=case.score(response.text),
                        latency_ms=response.latency_ms,
                        cost_usd=response.cost_usd,
                    )
                except Exception as exc:
                    return BenchmarkCaseResult(
                        case_id=case.id,
                        provider=provider,
                        model=model,
                        response="",
                        score=0.0,
                        latency_ms=(perf_counter() - started) * 1000,
                        cost_usd=0.0,
                        error=f"{type(exc).__name__}: {exc}",
                    )

        tasks = [
            execute(index, provider, model)
            for index in range(len(dataset.cases))
            for provider, model in models
        ]
        return BenchmarkReport(dataset=dataset.name, results=await asyncio.gather(*tasks))
