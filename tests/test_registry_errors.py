from __future__ import annotations

import httpx
import pytest

from cyra import ProviderRegistry
from cyra.config import Settings
from cyra.exceptions import ConfigurationError, ProviderAuthenticationError
from cyra.memory.postgres import PostgreSQLMemory
from cyra.providers import OpenAICompatibleProvider


def test_registry_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "ALL_PROXY",
        "HTTPS_PROXY",
        "HTTP_PROXY",
        "all_proxy",
        "https_proxy",
        "http_proxy",
    ):
        monkeypatch.delenv(name, raising=False)
    registry = ProviderRegistry.from_env(
        Settings(telemetry_enabled=False),
        {
            "OPENAI_API_KEY": "openai",
            "ANTHROPIC_API_KEY": "anthropic",
            "GEMINI_API_KEY": "gemini",
            "DEEPSEEK_API_KEY": "deepseek",
            "MISTRAL_API_KEY": "mistral",
            "GROQ_API_KEY": "groq",
            "COHERE_API_KEY": "cohere",
            "OPENROUTER_API_KEY": "router",
            "OLLAMA_HOST": "http://localhost:11434",
            "CYRA_CUSTOM_BASE_URL": "http://localhost:1234/v1",
            "CYRA_CUSTOM_MODEL": "local",
        },
    )
    assert set(registry.names()) == {
        "anthropic",
        "cohere",
        "custom",
        "deepseek",
        "gemini",
        "groq",
        "mistral",
        "ollama",
        "openai",
        "openrouter",
    }


def test_registry_duplicate_and_missing() -> None:
    provider = OpenAICompatibleProvider(
        name="x",
        api_key="",
        base_url="https://example.test",
        default_model="m",
        transport=httpx.MockTransport(lambda request: httpx.Response(200)),
        async_transport=httpx.MockTransport(lambda request: httpx.Response(200)),
    )
    registry = ProviderRegistry()
    registry.register(provider)
    with pytest.raises(ConfigurationError):
        registry.register(provider)
    with pytest.raises(ConfigurationError):
        registry.get("missing")
    assert registry.unregister("x") is provider


def test_provider_authentication_error() -> None:
    transport = httpx.MockTransport(
        lambda request: httpx.Response(401, json={"error": {"message": "bad key"}})
    )
    provider = OpenAICompatibleProvider(
        name="x",
        api_key="bad",
        base_url="https://example.test",
        default_model="m",
        transport=transport,
        async_transport=transport,
        max_retries=0,
    )
    from cyra.types import Message, ProviderRequest

    with pytest.raises(ProviderAuthenticationError):
        provider.complete(ProviderRequest(model="m", messages=[Message(role="user", content="hi")]))


def test_postgres_optional_dependency_message() -> None:
    with pytest.raises(ConfigurationError, match="cyra-ai\\[postgres\\]"):
        PostgreSQLMemory("postgresql://localhost/missing")
