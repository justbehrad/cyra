from __future__ import annotations

from collections.abc import Callable

import pytest

from cyra import AI, ModelCatalog, ModelSpec, ProviderRegistry
from cyra.config import Settings
from cyra.observability import InMemoryTelemetry
from cyra.testing import MockProvider, MockValue


@pytest.fixture
def ai_factory() -> Callable[[list[MockValue] | None], AI]:
    def factory(responses: list[MockValue] | None = None) -> AI:
        provider = MockProvider(responses)
        catalog = ModelCatalog(
            [
                ModelSpec(
                    provider="mock",
                    model="mock-model",
                    quality=0.8,
                    speed=0.8,
                    reasoning=0.8,
                    input_cost_per_million=1.0,
                    output_cost_per_million=2.0,
                )
            ]
        )
        return AI(
            providers=ProviderRegistry({"mock": provider}),
            catalog=catalog,
            settings=Settings(telemetry_enabled=False),
            telemetry=InMemoryTelemetry(),
        )

    return factory
