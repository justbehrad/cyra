from __future__ import annotations

from cyra import AI, ModelCatalog, ModelSpec, ProviderRegistry
from cyra.config import Settings
from cyra.exceptions import ProviderError
from cyra.observability import InMemoryTelemetry
from cyra.routing import Router
from cyra.testing import MockProvider


def _spec(
    provider: str,
    *,
    quality: float,
    speed: float,
    cost: float,
) -> ModelSpec:
    return ModelSpec(
        provider=provider,
        model=f"{provider}-model",
        quality=quality,
        speed=speed,
        reasoning=quality,
        input_cost_per_million=cost,
        output_cost_per_million=cost,
    )


def test_router_optimization_modes() -> None:
    providers = ProviderRegistry(
        {
            "premium": MockProvider(name="premium", default_model="premium-model"),
            "cheap": MockProvider(name="cheap", default_model="cheap-model"),
        }
    )
    catalog = ModelCatalog(
        [
            _spec("premium", quality=1.0, speed=0.5, cost=20),
            _spec("cheap", quality=0.7, speed=1.0, cost=0.1),
        ]
    )
    router = Router(providers, catalog)
    assert router.route(optimize="quality").candidates[0].provider == "premium"
    assert router.route(optimize="cost").candidates[0].provider == "cheap"
    assert router.route(optimize="speed").candidates[0].provider == "cheap"


def test_transparent_provider_fallback() -> None:
    bad = MockProvider(
        [ProviderError("down", provider="bad", retryable=True)],
        name="bad",
        default_model="bad-model",
    )
    good = MockProvider(["recovered"], name="good", default_model="good-model")
    catalog = ModelCatalog(
        [
            _spec("bad", quality=1.0, speed=1.0, cost=1),
            _spec("good", quality=0.5, speed=0.5, cost=1),
        ]
    )
    ai = AI(
        providers=ProviderRegistry({"bad": bad, "good": good}),
        catalog=catalog,
        settings=Settings(telemetry_enabled=False),
        telemetry=InMemoryTelemetry(),
    )
    assert ai.ask("hello", use_cache=False) == "recovered"
    assert len(bad.requests) == 1
    assert len(good.requests) == 1
