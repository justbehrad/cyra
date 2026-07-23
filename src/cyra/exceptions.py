"""Cyra exception hierarchy."""

from __future__ import annotations


class CyraError(Exception):
    """Base class for every public Cyra error."""


class ConfigurationError(CyraError):
    """Raised when required configuration is missing or invalid."""


class ProviderError(CyraError):
    """Raised when an AI provider request fails."""

    def __init__(
        self,
        message: str,
        *,
        provider: str | None = None,
        status_code: int | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.status_code = status_code
        self.retryable = retryable


class ProviderAuthenticationError(ProviderError):
    """Raised when a provider rejects credentials."""


class ProviderRateLimitError(ProviderError):
    """Raised when a provider rate limit is reached."""


class ProviderTimeoutError(ProviderError):
    """Raised when a provider request times out."""


class NoProviderAvailableError(CyraError):
    """Raised when no configured provider can serve a request."""


class AllProvidersFailedError(CyraError):
    """Raised after every fallback candidate failed."""

    def __init__(self, failures: list[ProviderError]) -> None:
        self.failures = failures
        details = "; ".join(f"{failure.provider or 'unknown'}: {failure}" for failure in failures)
        super().__init__(f"All provider candidates failed: {details}")


class GuardViolation(CyraError):
    """Raised when a guardrail blocks unsafe input."""

    def __init__(self, category: str, message: str, *, matches: list[str] | None = None) -> None:
        super().__init__(message)
        self.category = category
        self.matches = matches or []


class StructuredOutputError(CyraError):
    """Raised when structured output cannot be validated after retries."""


class BudgetExceededError(CyraError):
    """Raised when a configured budget would be exceeded."""


class MemoryBackendError(CyraError):
    """Raised when a memory backend cannot complete an operation."""


class CacheBackendError(CyraError):
    """Raised when a cache backend cannot complete an operation."""


class PluginError(CyraError):
    """Raised when plugin discovery or loading fails."""


class WorkflowError(CyraError):
    """Raised for invalid workflow definitions or execution failures."""


class AsyncContextError(CyraError):
    """Raised when a synchronous API is called from a running event loop."""
