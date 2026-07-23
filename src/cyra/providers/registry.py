"""Provider registration, environment discovery, and factory helpers."""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping

from cyra.config import Settings
from cyra.exceptions import ConfigurationError
from cyra.providers.anthropic import AnthropicProvider
from cyra.providers.base import BaseProvider
from cyra.providers.cohere import CohereProvider
from cyra.providers.gemini import GeminiProvider
from cyra.providers.ollama import OllamaProvider
from cyra.providers.openai import OpenAIProvider
from cyra.providers.openai_compatible import OpenAICompatibleProvider


class ProviderRegistry:
    """Mutable registry of provider adapters."""

    def __init__(self, providers: Mapping[str, BaseProvider] | None = None) -> None:
        self._providers = dict(providers or {})

    def register(self, provider: BaseProvider, *, replace: bool = False) -> None:
        """Register a provider by its unique name."""
        if provider.name in self._providers and not replace:
            raise ConfigurationError(f"Provider {provider.name!r} is already registered")
        self._providers[provider.name] = provider

    def unregister(self, name: str) -> BaseProvider | None:
        """Remove and return a provider."""
        return self._providers.pop(name, None)

    def get(self, name: str) -> BaseProvider:
        """Return a provider or raise a helpful configuration error."""
        try:
            return self._providers[name]
        except KeyError as exc:
            raise ConfigurationError(
                f"Provider {name!r} is not configured. Available: "
                f"{', '.join(sorted(self._providers)) or 'none'}"
            ) from exc

    def __contains__(self, name: object) -> bool:
        return name in self._providers

    def __iter__(self) -> Iterator[str]:
        return iter(self._providers)

    def names(self) -> list[str]:
        """Return configured provider names."""
        return sorted(self._providers)

    def close(self) -> None:
        """Close all synchronous clients."""
        for provider in self._providers.values():
            provider.close()

    async def close_async(self) -> None:
        """Close all asynchronous clients."""
        for provider in self._providers.values():
            await provider.close_async()

    @classmethod
    def from_env(
        cls,
        settings: Settings,
        env: Mapping[str, str] | None = None,
    ) -> ProviderRegistry:
        """Create providers for keys and endpoints present in the environment."""
        source = env if env is not None else os.environ
        providers: dict[str, BaseProvider] = {}
        if key := _get(source, "OPENAI_API_KEY"):
            providers["openai"] = OpenAIProvider(
                key,
                base_url=source.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
                default_model=source.get("CYRA_OPENAI_MODEL", "gpt-5.6-terra"),
                organization=_get(source, "OPENAI_ORG_ID"),
                project=_get(source, "OPENAI_PROJECT_ID"),
                timeout=settings.timeout_seconds,
                max_retries=settings.max_retries,
            )
        if key := _get(source, "ANTHROPIC_API_KEY"):
            providers["anthropic"] = AnthropicProvider(
                key,
                base_url=source.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com/v1"),
                default_model=source.get("CYRA_ANTHROPIC_MODEL", "claude-sonnet-5"),
                timeout=settings.timeout_seconds,
                max_retries=settings.max_retries,
            )
        if key := _get(source, "GEMINI_API_KEY") or _get(source, "GOOGLE_API_KEY"):
            providers["gemini"] = GeminiProvider(
                key,
                base_url=source.get(
                    "GEMINI_BASE_URL",
                    "https://generativelanguage.googleapis.com/v1beta",
                ),
                default_model=source.get("CYRA_GEMINI_MODEL", "gemini-3.1-flash-lite"),
                timeout=settings.timeout_seconds,
                max_retries=settings.max_retries,
            )
        compatible = (
            (
                "deepseek",
                "DEEPSEEK_API_KEY",
                "DEEPSEEK_BASE_URL",
                "https://api.deepseek.com/v1",
                "CYRA_DEEPSEEK_MODEL",
                "deepseek-chat",
            ),
            (
                "mistral",
                "MISTRAL_API_KEY",
                "MISTRAL_BASE_URL",
                "https://api.mistral.ai/v1",
                "CYRA_MISTRAL_MODEL",
                "mistral-large-2512",
            ),
            (
                "groq",
                "GROQ_API_KEY",
                "GROQ_BASE_URL",
                "https://api.groq.com/openai/v1",
                "CYRA_GROQ_MODEL",
                "openai/gpt-oss-120b",
            ),
            (
                "openrouter",
                "OPENROUTER_API_KEY",
                "OPENROUTER_BASE_URL",
                "https://openrouter.ai/api/v1",
                "CYRA_OPENROUTER_MODEL",
                "openrouter/auto",
            ),
        )
        for name, key_name, url_name, default_url, model_name, default_model in compatible:
            key = _get(source, key_name)
            if not key:
                continue
            headers: dict[str, str] = {}
            if name == "openrouter":
                if referer := _get(source, "OPENROUTER_HTTP_REFERER"):
                    headers["HTTP-Referer"] = referer
                if title := _get(source, "OPENROUTER_APP_NAME"):
                    headers["X-Title"] = title
            providers[name] = OpenAICompatibleProvider(
                name=name,
                api_key=key,
                base_url=source.get(url_name, default_url),
                default_model=source.get(model_name, default_model),
                headers=headers,
                timeout=settings.timeout_seconds,
                max_retries=settings.max_retries,
            )
        if key := _get(source, "COHERE_API_KEY"):
            providers["cohere"] = CohereProvider(
                key,
                base_url=source.get("COHERE_BASE_URL", "https://api.cohere.com/v2"),
                default_model=source.get("CYRA_COHERE_MODEL", "command-a-03-2025"),
                timeout=settings.timeout_seconds,
                max_retries=settings.max_retries,
            )
        ollama_host = _get(source, "OLLAMA_HOST") or _get(source, "CYRA_OLLAMA_URL")
        if ollama_host:
            providers["ollama"] = OllamaProvider(
                base_url=ollama_host,
                default_model=source.get("CYRA_OLLAMA_MODEL", "llama3.2"),
                timeout=max(settings.timeout_seconds, 120.0),
                max_retries=min(settings.max_retries, 1),
            )
        custom_url = _get(source, "CYRA_CUSTOM_BASE_URL")
        custom_model = _get(source, "CYRA_CUSTOM_MODEL")
        if custom_url and custom_model:
            providers["custom"] = OpenAICompatibleProvider(
                name="custom",
                api_key=source.get("CYRA_CUSTOM_API_KEY", ""),
                base_url=custom_url,
                default_model=custom_model,
                timeout=settings.timeout_seconds,
                max_retries=settings.max_retries,
            )
        return cls(providers)


def _get(source: Mapping[str, str], key: str) -> str | None:
    value = source.get(key, "").strip()
    return value or None
