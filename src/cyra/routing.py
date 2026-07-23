"""Intelligent model routing and circuit breaking."""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass

from cyra.catalog import ModelCatalog
from cyra.exceptions import NoProviderAvailableError
from cyra.providers import ProviderRegistry
from cyra.types import ModelSpec, Optimize, RouteDecision


@dataclass
class _Health:
    failures: int = 0
    successes: int = 0
    average_latency_ms: float = 0.0
    circuit_open_until: float = 0.0


class Router:
    """Select models using static capability data and live request health."""

    def __init__(
        self,
        providers: ProviderRegistry,
        catalog: ModelCatalog | None = None,
        *,
        failure_threshold: int = 3,
        cooldown_seconds: float = 30.0,
    ) -> None:
        self.providers = providers
        self.catalog = catalog or ModelCatalog()
        self.failure_threshold = failure_threshold
        self.cooldown_seconds = cooldown_seconds
        self._health: dict[tuple[str, str], _Health] = {}
        self._lock = threading.RLock()

    def route(
        self,
        *,
        optimize: Optimize = "balanced",
        provider: str | None = None,
        model: str | None = None,
        needs_multimodal: bool = False,
        needs_structured: bool = False,
    ) -> RouteDecision:
        """Return an ordered model list; the first item is the primary route."""
        candidates = self._candidates(provider=provider, model=model)
        candidates = [
            item
            for item in candidates
            if self.is_available(item)
            and (item.multimodal or not needs_multimodal)
            and (item.structured_output or not needs_structured)
        ]
        if not candidates:
            raise NoProviderAvailableError(
                "No configured and healthy provider matches the requested capabilities"
            )
        ordered = sorted(candidates, key=lambda item: self._score(item, optimize), reverse=True)
        return RouteDecision(
            optimize=optimize,
            candidates=ordered,
            reason=(
                f"Ranked {len(ordered)} configured model(s) for {optimize}; "
                "live failures and latency are included."
            ),
        )

    def mark_success(self, spec: ModelSpec, latency_ms: float) -> None:
        """Update live health after a successful request."""
        with self._lock:
            health = self._health.setdefault((spec.provider, spec.model), _Health())
            health.successes += 1
            health.failures = 0
            health.circuit_open_until = 0.0
            count = health.successes
            health.average_latency_ms += (latency_ms - health.average_latency_ms) / count

    def mark_failure(self, spec: ModelSpec) -> None:
        """Update live health and open the circuit after repeated failures."""
        with self._lock:
            health = self._health.setdefault((spec.provider, spec.model), _Health())
            health.failures += 1
            if health.failures >= self.failure_threshold:
                health.circuit_open_until = time.monotonic() + self.cooldown_seconds

    def is_available(self, spec: ModelSpec) -> bool:
        """Return whether a candidate's circuit is closed."""
        with self._lock:
            health = self._health.get((spec.provider, spec.model))
            return health is None or health.circuit_open_until <= time.monotonic()

    def _candidates(self, *, provider: str | None, model: str | None) -> list[ModelSpec]:
        if provider and provider not in self.providers:
            raise NoProviderAvailableError(f"Provider {provider!r} is not configured")
        if provider and model:
            try:
                return [self.catalog.get(provider, model)]
            except Exception:
                return [_unknown_spec(provider, model)]
        if model:
            matches = [item for item in self.catalog.find(model) if item.provider in self.providers]
            if matches:
                return matches
            raise NoProviderAvailableError(
                f"Model {model!r} is not in the catalog for a configured provider. "
                "Pass provider=... or register a ModelSpec."
            )
        candidates = self.catalog.for_providers(self.providers.names())
        if provider:
            candidates = [item for item in candidates if item.provider == provider]
        if candidates:
            return candidates
        if provider:
            adapter = self.providers.get(provider)
            default_model = str(getattr(adapter, "default_model", "default"))
            return [_unknown_spec(provider, default_model)]
        return [
            _unknown_spec(
                name,
                str(getattr(self.providers.get(name), "default_model", "default")),
            )
            for name in self.providers.names()
        ]

    def _score(self, spec: ModelSpec, optimize: Optimize) -> float:
        cost = 1.0 / (1.0 + math.log1p(spec.blended_cost))
        base = {
            "cost": 0.80 * cost + 0.10 * spec.speed + 0.10 * spec.quality,
            "quality": 0.75 * spec.quality + 0.20 * spec.reasoning + 0.05 * spec.speed,
            "speed": 0.80 * spec.speed + 0.10 * cost + 0.10 * spec.quality,
            "reasoning": 0.80 * spec.reasoning + 0.15 * spec.quality + 0.05 * spec.speed,
            "balanced": (
                0.38 * spec.quality + 0.24 * spec.speed + 0.20 * cost + 0.18 * spec.reasoning
            ),
        }[optimize]
        health = self._health.get((spec.provider, spec.model))
        if health is None:
            return base
        success_rate = health.successes / max(1, health.successes + health.failures)
        latency_bonus = 0.0
        if health.average_latency_ms > 0:
            latency_bonus = min(0.08, 1000.0 / health.average_latency_ms * 0.02)
        return base + success_rate * 0.05 + latency_bonus - health.failures * 0.03


def _unknown_spec(provider: str, model: str) -> ModelSpec:
    return ModelSpec(
        provider=provider,
        model=model,
        quality=0.70,
        speed=0.70,
        reasoning=0.70,
        input_cost_per_million=None,
        output_cost_per_million=None,
        multimodal=True,
    )
