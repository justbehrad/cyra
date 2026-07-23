"""Provider contracts and shared HTTP behavior."""

from __future__ import annotations

import asyncio
import json
import random
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Iterator, Mapping
from typing import Any

import httpx

from cyra.exceptions import (
    ProviderAuthenticationError,
    ProviderError,
    ProviderRateLimitError,
    ProviderTimeoutError,
)
from cyra.types import AIResponse, ProviderRequest, StreamChunk


class BaseProvider(ABC):
    """Abstract provider contract used by the router."""

    name: str

    def __init__(
        self,
        *,
        timeout: float = 60.0,
        max_retries: int = 2,
        transport: httpx.BaseTransport | None = None,
        async_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.timeout = timeout
        self.max_retries = max_retries
        self._client = httpx.Client(timeout=timeout, transport=transport)
        self._async_client = httpx.AsyncClient(timeout=timeout, transport=async_transport)

    @abstractmethod
    def complete(self, request: ProviderRequest) -> AIResponse:
        """Complete a request synchronously."""

    @abstractmethod
    async def complete_async(self, request: ProviderRequest) -> AIResponse:
        """Complete a request asynchronously."""

    def stream(self, request: ProviderRequest) -> Iterator[StreamChunk]:
        """Stream a request synchronously.

        Providers without native streaming still expose a one-chunk stream.
        """
        response = self.complete(request)
        yield StreamChunk(
            text=response.text,
            provider=response.provider,
            model=response.model,
            request_id=response.request_id,
            finish_reason=response.finish_reason,
        )

    async def stream_async(self, request: ProviderRequest) -> AsyncIterator[StreamChunk]:
        """Stream a request asynchronously."""
        response = await self.complete_async(request)
        yield StreamChunk(
            text=response.text,
            provider=response.provider,
            model=response.model,
            request_id=response.request_id,
            finish_reason=response.finish_reason,
        )

    def close(self) -> None:
        """Close the synchronous HTTP client."""
        self._client.close()

    async def close_async(self) -> None:
        """Close the asynchronous HTTP client."""
        await self._async_client.aclose()

    def _post_json(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        payload: Mapping[str, Any],
    ) -> dict[str, Any]:
        for attempt in range(self.max_retries + 1):
            try:
                response = self._client.post(url, headers=headers, json=dict(payload))
                self._raise_for_status(response)
                value = response.json()
                if not isinstance(value, dict):
                    raise ProviderError(
                        "Provider returned a non-object JSON response",
                        provider=self.name,
                    )
                return value
            except ProviderError as exc:
                if not exc.retryable or attempt >= self.max_retries:
                    raise
                time.sleep(self._retry_delay(attempt, exc))
            except httpx.TimeoutException as exc:
                if attempt >= self.max_retries:
                    raise ProviderTimeoutError(
                        f"{self.name} request timed out",
                        provider=self.name,
                        retryable=True,
                    ) from exc
                time.sleep(self._retry_delay(attempt))
            except httpx.RequestError as exc:
                if attempt >= self.max_retries:
                    raise ProviderError(
                        f"{self.name} network error: {exc}",
                        provider=self.name,
                        retryable=True,
                    ) from exc
                time.sleep(self._retry_delay(attempt))
            except json.JSONDecodeError as exc:
                raise ProviderError(
                    f"{self.name} returned invalid JSON",
                    provider=self.name,
                ) from exc
        raise AssertionError("retry loop exhausted unexpectedly")

    async def _post_json_async(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        payload: Mapping[str, Any],
    ) -> dict[str, Any]:
        for attempt in range(self.max_retries + 1):
            try:
                response = await self._async_client.post(
                    url,
                    headers=headers,
                    json=dict(payload),
                )
                self._raise_for_status(response)
                value = response.json()
                if not isinstance(value, dict):
                    raise ProviderError(
                        "Provider returned a non-object JSON response",
                        provider=self.name,
                    )
                return value
            except ProviderError as exc:
                if not exc.retryable or attempt >= self.max_retries:
                    raise
                await asyncio.sleep(self._retry_delay(attempt, exc))
            except httpx.TimeoutException as exc:
                if attempt >= self.max_retries:
                    raise ProviderTimeoutError(
                        f"{self.name} request timed out",
                        provider=self.name,
                        retryable=True,
                    ) from exc
                await asyncio.sleep(self._retry_delay(attempt))
            except httpx.RequestError as exc:
                if attempt >= self.max_retries:
                    raise ProviderError(
                        f"{self.name} network error: {exc}",
                        provider=self.name,
                        retryable=True,
                    ) from exc
                await asyncio.sleep(self._retry_delay(attempt))
            except json.JSONDecodeError as exc:
                raise ProviderError(
                    f"{self.name} returned invalid JSON",
                    provider=self.name,
                ) from exc
        raise AssertionError("retry loop exhausted unexpectedly")

    def _raise_for_status(self, response: httpx.Response) -> None:
        if response.is_success:
            return
        message = _error_message(response)
        if response.status_code in {401, 403}:
            raise ProviderAuthenticationError(
                message,
                provider=self.name,
                status_code=response.status_code,
            )
        if response.status_code == 429:
            raise ProviderRateLimitError(
                message,
                provider=self.name,
                status_code=response.status_code,
                retryable=True,
            )
        raise ProviderError(
            message,
            provider=self.name,
            status_code=response.status_code,
            retryable=response.status_code >= 500,
        )

    @staticmethod
    def _retry_delay(attempt: int, error: ProviderError | None = None) -> float:
        del error
        return float(min(8.0, (2**attempt) * 0.25 + random.random() * 0.2))


def _error_message(response: httpx.Response) -> str:
    try:
        body = response.json()
    except json.JSONDecodeError:
        return f"HTTP {response.status_code}: {response.text[:500]}"
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict):
            return str(error.get("message") or error)
        if error:
            return str(error)
        if body.get("message"):
            return str(body["message"])
    return f"HTTP {response.status_code}: {body!r}"


def data_url(mime_type: str, data: str) -> str:
    """Build a base64 data URL."""
    return f"data:{mime_type};base64,{data}"
