"""Cyra command-line interface."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Literal, NoReturn

from cyra.ai import AI
from cyra.benchmark import BenchmarkRunner
from cyra.exceptions import CyraError
from cyra.memory import SQLiteMemory
from cyra.playground import run_playground
from cyra.plugins import PluginManager
from cyra.testing import GoldenDataset


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""
    parser = argparse.ArgumentParser(
        prog="cyra",
        description="Universal AI provider interface and developer toolkit.",
    )
    parser.add_argument("--version", action="version", version="cyra 0.1.0")
    commands = parser.add_subparsers(dest="command", required=True)

    ask = commands.add_parser("ask", help="Ask a model")
    ask.add_argument("prompt")
    ask.add_argument("--provider")
    ask.add_argument("--model")
    ask.add_argument(
        "--optimize",
        choices=["balanced", "cost", "quality", "speed", "reasoning"],
        default="balanced",
    )
    ask.add_argument("--stream", action="store_true")
    ask.add_argument("--guard", action="store_true")
    ask.add_argument("--no-cache", action="store_true")
    ask.set_defaults(handler=_ask)

    benchmark = commands.add_parser("benchmark", help="Run a JSONL golden dataset")
    benchmark.add_argument("dataset", type=Path)
    benchmark.add_argument(
        "--models",
        required=True,
        help="Comma-separated provider:model pairs",
    )
    benchmark.add_argument("--output", type=Path)
    benchmark.set_defaults(handler=_benchmark)

    memory = commands.add_parser("memory", help="Inspect local memory")
    memory_commands = memory.add_subparsers(dest="memory_command", required=True)
    memory_search = memory_commands.add_parser("search")
    memory_search.add_argument("query")
    memory_search.add_argument("--database", type=Path, default=Path(".cyra/memory.db"))
    memory_search.add_argument("--session")
    memory_search.add_argument("--limit", type=int, default=10)
    memory_search.set_defaults(handler=_memory_search)
    memory_clear = memory_commands.add_parser("clear")
    memory_clear.add_argument("--database", type=Path, default=Path(".cyra/memory.db"))
    memory_clear.add_argument("--session")
    memory_clear.set_defaults(handler=_memory_clear)

    stats = commands.add_parser("stats", help="Show token and cost telemetry")
    group = stats.add_mutually_exclusive_group()
    group.add_argument("--today", action="store_true")
    group.add_argument("--month", action="store_true")
    group.add_argument("--all", action="store_true")
    stats.set_defaults(handler=_stats)

    models = commands.add_parser("models", help="List configured model routes")
    models.set_defaults(handler=_models)

    playground = commands.add_parser("playground", help="Launch the local web UI")
    playground.add_argument("--host", default="127.0.0.1")
    playground.add_argument("--port", type=int, default=7860)
    playground.add_argument("--no-browser", action="store_true")
    playground.set_defaults(handler=_playground)

    plugins = commands.add_parser("plugins", help="List installed extensions")
    plugins.set_defaults(handler=_plugins)

    install = commands.add_parser("install", help="Install a community extension")
    install.add_argument("name")
    install.add_argument("--dry-run", action="store_true")
    install.set_defaults(handler=_install)
    return parser


def main(argv: list[str] | None = None) -> NoReturn:
    """CLI entry point."""
    parser = build_parser()
    arguments = parser.parse_args(argv)
    try:
        status = int(arguments.handler(arguments))
    except (CyraError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        status = 2
    raise SystemExit(status)


def _ask(arguments: argparse.Namespace) -> int:
    with AI() as ai:
        options = {
            "provider": arguments.provider,
            "model": arguments.model,
            "optimize": arguments.optimize,
            "guard": arguments.guard,
            "use_cache": not arguments.no_cache,
        }
        if arguments.stream:
            for chunk in ai.stream(arguments.prompt, **options):
                print(chunk, end="", flush=True)
            print()
        else:
            print(ai.ask(arguments.prompt, **options))
    return 0


def _benchmark(arguments: argparse.Namespace) -> int:
    dataset = GoldenDataset.from_jsonl(arguments.dataset)
    models = [_parse_model(value) for value in arguments.models.split(",")]
    with AI() as ai:
        report = BenchmarkRunner(ai).run(dataset, models)
    payload = report.model_dump_json(indent=2)
    if arguments.output:
        arguments.output.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)
    return 0 if all(item.error is None for item in report.results) else 1


def _memory_search(arguments: argparse.Namespace) -> int:
    memory = SQLiteMemory(arguments.database)
    records = memory.search(
        arguments.query,
        session_id=arguments.session,
        limit=arguments.limit,
    )
    print(json.dumps([item.model_dump(mode="json") for item in records], indent=2, default=str))
    return 0


def _memory_clear(arguments: argparse.Namespace) -> int:
    memory = SQLiteMemory(arguments.database)
    memory.clear(arguments.session)
    print("Memory cleared.")
    return 0


def _stats(arguments: argparse.Namespace) -> int:
    period: Literal["today", "month", "all"] = (
        "month" if arguments.month else "all" if arguments.all else "today"
    )
    with AI() as ai:
        stats = ai.stats(period)
    print(stats.model_dump_json(indent=2))
    return 0


def _models(arguments: argparse.Namespace) -> int:
    del arguments
    with AI() as ai:
        print(
            json.dumps(
                [item.model_dump(mode="json") for item in ai.models()],
                indent=2,
            )
        )
    return 0


def _playground(arguments: argparse.Namespace) -> int:
    run_playground(
        host=arguments.host,
        port=arguments.port,
        open_browser=not arguments.no_browser,
    )
    return 0


def _plugins(arguments: argparse.Namespace) -> int:
    del arguments
    plugins = PluginManager().discover()
    print(json.dumps([item.__dict__ for item in plugins], indent=2))
    return 0


def _install(arguments: argparse.Namespace) -> int:
    command = PluginManager().install(arguments.name, dry_run=arguments.dry_run)
    if arguments.dry_run:
        print(" ".join(command))
    return 0


def _parse_model(value: str) -> tuple[str, str]:
    provider, separator, model = value.strip().partition(":")
    if not separator or not provider or not model:
        raise ValueError(f"Invalid model {value!r}; expected provider:model")
    return provider, model


if __name__ == "__main__":
    main()
