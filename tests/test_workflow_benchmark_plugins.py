from __future__ import annotations

from collections.abc import Callable

import pytest

from cyra import AI, Workflow
from cyra.benchmark import BenchmarkRunner
from cyra.exceptions import PluginError, WorkflowError
from cyra.plugins import PluginManager
from cyra.testing import GoldenCase, GoldenDataset, MockValue
from cyra.testing import test as cyra_test


def test_workflow_branch(ai_factory: Callable[[list[MockValue] | None], AI]) -> None:
    ai = ai_factory(["urgent", "drafted urgent email"])
    workflow = (
        Workflow(ai)
        .prompt("Extract keywords")
        .if_("'urgent' in result")
        .prompt("Draft urgent")
        .else_()
        .prompt("Draft normal")
    )
    assert workflow.execute() == "drafted urgent email"


def test_workflow_rejects_calls() -> None:
    with pytest.raises(WorkflowError):
        Workflow().if_("result.lower() == 'x'")


def test_benchmark(ai_factory: Callable[[list[MockValue] | None], AI]) -> None:
    ai = ai_factory(["Paris"])
    dataset = GoldenDataset(
        cases=[
            GoldenCase(
                id="capital",
                prompt="Capital of France",
                expected_contains=["Paris"],
            )
        ]
    )
    report = BenchmarkRunner(ai).run(dataset, [("mock", "mock-model")])
    assert report.average_score == 1.0


def test_plugin_install_dry_run() -> None:
    command = PluginManager().install("memory-weaviate", dry_run=True)
    assert command[-1] == "cyra-memory-weaviate"
    with pytest.raises(PluginError):
        PluginManager().install("../bad", dry_run=True)


def test_decorator_metadata() -> None:
    @cyra_test(expected_contains=["ok"], tags=["unit"])
    def sample() -> str:
        return "ok"

    assert sample() == "ok"
    assert sample.__cyra_test__["tags"] == ["unit"]  # type: ignore[attr-defined]
