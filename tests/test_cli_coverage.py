from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from cyra import ModelSpec
from cyra.cli import (
    _ask,
    _benchmark,
    _install,
    _memory_clear,
    _memory_search,
    _models,
    _playground,
    _plugins,
    _stats,
    main,
)
from cyra.plugins import PluginInfo
from cyra.testing import GoldenCase, GoldenDataset
from cyra.types import UsageStats


class FakeAI:
    def __enter__(self) -> FakeAI:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def ask(self, prompt: str, **options: object) -> str:
        del options
        return f"answer:{prompt}"

    def stream(self, prompt: str, **options: object) -> list[str]:
        del prompt, options
        return ["a", "b"]

    def stats(self, period: str) -> UsageStats:
        return UsageStats(period=period, requests=1)

    def models(self) -> list[ModelSpec]:
        return [
            ModelSpec(
                provider="p",
                model="m",
                quality=1,
                speed=1,
                reasoning=1,
            )
        ]


def _ask_args(*, stream: bool) -> argparse.Namespace:
    return argparse.Namespace(
        prompt="hello",
        provider=None,
        model=None,
        optimize="balanced",
        stream=stream,
        guard=False,
        no_cache=False,
    )


def test_ask_stats_and_models_handlers(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("cyra.cli.AI", FakeAI)
    assert _ask(_ask_args(stream=False)) == 0
    assert "answer:hello" in capsys.readouterr().out
    assert _ask(_ask_args(stream=True)) == 0
    assert capsys.readouterr().out == "ab\n"

    assert _stats(argparse.Namespace(month=True, all=False)) == 0
    assert '"period": "month"' in capsys.readouterr().out
    assert _stats(argparse.Namespace(month=False, all=True)) == 0
    assert '"period": "all"' in capsys.readouterr().out
    assert _stats(argparse.Namespace(month=False, all=False)) == 0
    assert '"period": "today"' in capsys.readouterr().out
    assert _models(argparse.Namespace()) == 0
    assert '"provider": "p"' in capsys.readouterr().out


def test_memory_handlers(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    database = tmp_path / "memory.db"
    from cyra.memory import SQLiteMemory
    from cyra.memory.base import MemoryRecord

    SQLiteMemory(database).add(MemoryRecord(session_id="s", role="user", content="remember this"))
    search = argparse.Namespace(database=database, query="remember", session="s", limit=5)
    assert _memory_search(search) == 0
    assert "remember this" in capsys.readouterr().out
    assert _memory_clear(argparse.Namespace(database=database, session="s")) == 0
    assert "Memory cleared" in capsys.readouterr().out


def test_benchmark_handler_writes_and_returns_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dataset_path = tmp_path / "data.jsonl"
    GoldenDataset(cases=[GoldenCase(id="one", prompt="hello")]).to_jsonl(dataset_path)

    class FakeRunner:
        def __init__(self, ai: object) -> None:
            del ai

        def run(self, dataset: object, models: object) -> Any:
            del dataset, models
            result = SimpleNamespace(error=None)
            return SimpleNamespace(
                results=[result],
                model_dump_json=lambda indent: json.dumps({"ok": True}, indent=indent),
            )

    monkeypatch.setattr("cyra.cli.AI", FakeAI)
    monkeypatch.setattr("cyra.cli.BenchmarkRunner", FakeRunner)
    output = tmp_path / "report.json"
    args = argparse.Namespace(
        dataset=dataset_path,
        models="p:m",
        output=output,
    )
    assert _benchmark(args) == 0
    assert json.loads(output.read_text()) == {"ok": True}
    args.output = None
    assert _benchmark(args) == 0
    assert '"ok": true' in capsys.readouterr().out

    class ErrorRunner(FakeRunner):
        def run(self, dataset: object, models: object) -> Any:
            del dataset, models
            return SimpleNamespace(
                results=[SimpleNamespace(error="failed")],
                model_dump_json=lambda indent: "{}",
            )

    monkeypatch.setattr("cyra.cli.BenchmarkRunner", ErrorRunner)
    assert _benchmark(args) == 1


def test_playground_plugins_and_install_handlers(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run = pytest.importorskip("unittest.mock").Mock()
    monkeypatch.setattr("cyra.cli.run_playground", run)
    args = argparse.Namespace(host="0.0.0.0", port=9000, no_browser=True)
    assert _playground(args) == 0
    run.assert_called_once_with(host="0.0.0.0", port=9000, open_browser=False)

    monkeypatch.setattr(
        "cyra.cli.PluginManager.discover",
        lambda self: [PluginInfo("demo", "cyra.providers", "pkg:obj", "pkg")],
    )
    assert _plugins(argparse.Namespace()) == 0
    assert '"name": "demo"' in capsys.readouterr().out

    monkeypatch.setattr(
        "cyra.cli.PluginManager.install",
        lambda self, name, dry_run: ["python", "-m", "pip", "install", f"cyra-{name}"],
    )
    assert _install(argparse.Namespace(name="demo", dry_run=True)) == 0
    assert "cyra-demo" in capsys.readouterr().out
    assert _install(argparse.Namespace(name="demo", dry_run=False)) == 0
    assert capsys.readouterr().out == ""


def test_main_success_version_and_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("cyra.cli.AI", FakeAI)
    with pytest.raises(SystemExit) as success:
        main(["models"])
    assert success.value.code == 0
    capsys.readouterr()

    with pytest.raises(SystemExit) as version:
        main(["--version"])
    assert version.value.code == 0
    assert "cyra 0.1.0" in capsys.readouterr().out

    with pytest.raises(SystemExit) as error:
        main(["benchmark", "missing.jsonl", "--models", "invalid"])
    assert error.value.code == 2
    assert "error:" in capsys.readouterr().err
