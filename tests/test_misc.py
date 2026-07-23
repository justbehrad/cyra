from __future__ import annotations

from pathlib import Path

from cyra.catalog import ModelCatalog
from cyra.cli import _parse_model, build_parser
from cyra.memory.vector import HashEmbedding
from cyra.playground import HTML
from cyra.types import Media, ModelSpec


def test_media_from_bytes() -> None:
    media = Media.from_bytes(b"png", kind="image", mime_type="image/png")
    assert media.data == "cG5n"


def test_catalog_json_roundtrip(tmp_path: Path) -> None:
    spec = ModelSpec(
        provider="p",
        model="m",
        quality=0.5,
        speed=0.5,
        reasoning=0.5,
    )
    catalog = ModelCatalog([spec])
    path = tmp_path / "models.json"
    catalog.dump_json(path)
    loaded = ModelCatalog([])
    loaded.load_json(path)
    assert loaded.get("p", "m") == spec


def test_hash_embedding_is_normalized() -> None:
    vector = HashEmbedding(32)("hello world")
    assert len(vector) == 32
    assert abs(sum(value * value for value in vector) - 1.0) < 1e-9


def test_cli_and_playground_assets() -> None:
    assert build_parser().parse_args(["ask", "hello"]).command == "ask"
    assert _parse_model("openai:gpt") == ("openai", "gpt")
    assert "Cyra Playground" in HTML
