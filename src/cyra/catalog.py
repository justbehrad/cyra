"""Model catalog with routing metadata and editable pricing."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

from pydantic import TypeAdapter

from cyra.exceptions import ConfigurationError
from cyra.types import ModelSpec

_MODEL_LIST = TypeAdapter(list[ModelSpec])


DEFAULT_MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        provider="openai",
        model="gpt-5.6-sol",
        quality=1.0,
        speed=0.55,
        reasoning=1.0,
        input_cost_per_million=2.50,
        output_cost_per_million=15.0,
        context_window=400_000,
        multimodal=True,
        pricing_source="https://developers.openai.com/api/docs/pricing",
        pricing_updated_at="2026-07-23",
    ),
    ModelSpec(
        provider="openai",
        model="gpt-5.6-terra",
        quality=0.95,
        speed=0.76,
        reasoning=0.94,
        input_cost_per_million=1.25,
        output_cost_per_million=7.50,
        context_window=400_000,
        multimodal=True,
        pricing_source="https://developers.openai.com/api/docs/pricing",
        pricing_updated_at="2026-07-23",
    ),
    ModelSpec(
        provider="openai",
        model="gpt-5.6-luna",
        quality=0.86,
        speed=0.92,
        reasoning=0.82,
        input_cost_per_million=0.50,
        output_cost_per_million=3.0,
        context_window=400_000,
        multimodal=True,
        pricing_source="https://developers.openai.com/api/docs/pricing",
        pricing_updated_at="2026-07-23",
    ),
    ModelSpec(
        provider="anthropic",
        model="claude-sonnet-5",
        quality=0.96,
        speed=0.82,
        reasoning=0.96,
        input_cost_per_million=3.0,
        output_cost_per_million=15.0,
        context_window=1_000_000,
        multimodal=True,
        pricing_source="https://platform.claude.com/docs/en/about-claude/models/overview",
        pricing_updated_at="2026-07-23",
    ),
    ModelSpec(
        provider="anthropic",
        model="claude-haiku-4-5-20251001",
        quality=0.80,
        speed=0.95,
        reasoning=0.76,
        input_cost_per_million=1.0,
        output_cost_per_million=5.0,
        context_window=200_000,
        multimodal=True,
        pricing_source="https://platform.claude.com/docs/en/about-claude/models/overview",
        pricing_updated_at="2026-07-23",
    ),
    ModelSpec(
        provider="gemini",
        model="gemini-3.1-flash-lite",
        quality=0.83,
        speed=0.96,
        reasoning=0.80,
        input_cost_per_million=0.25,
        output_cost_per_million=1.50,
        context_window=1_000_000,
        multimodal=True,
        pricing_source="https://ai.google.dev/gemini-api/docs/pricing",
        pricing_updated_at="2026-07-23",
    ),
    ModelSpec(
        provider="gemini",
        model="gemini-3-pro",
        quality=0.98,
        speed=0.62,
        reasoning=0.98,
        input_cost_per_million=2.0,
        output_cost_per_million=12.0,
        context_window=1_000_000,
        multimodal=True,
        pricing_source="https://ai.google.dev/gemini-api/docs/pricing",
        pricing_updated_at="2026-07-23",
    ),
    ModelSpec(
        provider="deepseek",
        model="deepseek-chat",
        quality=0.84,
        speed=0.78,
        reasoning=0.76,
        input_cost_per_million=None,
        output_cost_per_million=None,
        context_window=128_000,
    ),
    ModelSpec(
        provider="deepseek",
        model="deepseek-reasoner",
        quality=0.90,
        speed=0.55,
        reasoning=0.96,
        input_cost_per_million=None,
        output_cost_per_million=None,
        context_window=128_000,
    ),
    ModelSpec(
        provider="mistral",
        model="mistral-large-2512",
        quality=0.88,
        speed=0.78,
        reasoning=0.86,
        input_cost_per_million=0.50,
        output_cost_per_million=1.50,
        context_window=256_000,
        multimodal=True,
        pricing_source="https://docs.mistral.ai/models/model-cards/mistral-large-3-25-12",
        pricing_updated_at="2026-07-23",
    ),
    ModelSpec(
        provider="groq",
        model="openai/gpt-oss-120b",
        quality=0.86,
        speed=1.0,
        reasoning=0.88,
        input_cost_per_million=0.15,
        output_cost_per_million=0.60,
        context_window=131_072,
        pricing_source="https://console.groq.com/docs/models",
        pricing_updated_at="2026-07-23",
    ),
    ModelSpec(
        provider="groq",
        model="llama-3.3-70b-versatile",
        quality=0.79,
        speed=0.96,
        reasoning=0.74,
        input_cost_per_million=0.59,
        output_cost_per_million=0.79,
        context_window=131_072,
        pricing_source="https://console.groq.com/docs/models",
        pricing_updated_at="2026-07-23",
    ),
    ModelSpec(
        provider="cohere",
        model="command-a-03-2025",
        quality=0.84,
        speed=0.80,
        reasoning=0.78,
        input_cost_per_million=None,
        output_cost_per_million=None,
        context_window=256_000,
        multimodal=True,
    ),
    ModelSpec(
        provider="openrouter",
        model="openrouter/auto",
        quality=0.90,
        speed=0.75,
        reasoning=0.90,
        input_cost_per_million=None,
        output_cost_per_million=None,
        context_window=128_000,
        multimodal=True,
    ),
    ModelSpec(
        provider="ollama",
        model="llama3.2",
        quality=0.65,
        speed=0.70,
        reasoning=0.60,
        input_cost_per_million=0.0,
        output_cost_per_million=0.0,
        context_window=128_000,
        multimodal=True,
    ),
)


class ModelCatalog:
    """Mutable catalog keyed by `(provider, model)`."""

    def __init__(self, models: Iterable[ModelSpec] = DEFAULT_MODELS) -> None:
        self._models = {(item.provider, item.model): item for item in models}

    def register(self, spec: ModelSpec, *, replace: bool = False) -> None:
        """Register model metadata."""
        key = (spec.provider, spec.model)
        if key in self._models and not replace:
            raise ConfigurationError(f"Model {spec.provider}/{spec.model} already exists")
        self._models[key] = spec

    def get(self, provider: str, model: str) -> ModelSpec:
        """Get model metadata."""
        try:
            return self._models[(provider, model)]
        except KeyError as exc:
            raise ConfigurationError(f"Unknown model {provider}/{model}") from exc

    def find(self, model: str) -> list[ModelSpec]:
        """Find all providers offering a model ID."""
        return [item for item in self._models.values() if item.model == model]

    def for_providers(self, providers: Iterable[str]) -> list[ModelSpec]:
        """Return models for configured providers."""
        allowed = set(providers)
        return [item for item in self._models.values() if item.provider in allowed]

    def all(self) -> list[ModelSpec]:
        """Return all catalog models sorted by provider and model."""
        return sorted(self._models.values(), key=lambda item: (item.provider, item.model))

    def load_json(self, path: str | Path) -> None:
        """Load and replace catalog entries from a JSON list."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        for spec in _MODEL_LIST.validate_python(raw):
            self.register(spec, replace=True)

    def dump_json(self, path: str | Path) -> None:
        """Write the active catalog to JSON."""
        data = [item.model_dump(mode="json") for item in self.all()]
        Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")
