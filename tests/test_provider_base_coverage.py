from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import httpx
import pytest

from cyra.exceptions import (
    ProviderAuthenticationError,
    ProviderError,
    ProviderRateLimitError,
    ProviderTimeoutError,
)
from cyra.providers.base import BaseProvider, _error_message, data_url
from cyra.types import AIResponse, ProviderRequest


class HTTPProvider(BaseProvider):
    name = "http-test"

    def complete(self, request: ProviderRequest) -> AIResponse:
        raw = self._post_json("https://example.test", headers={}, payload={})
        return AIResponse(
            request_id=request.request_id,
            text=str(raw["text"]),
            provider=self.name,
            model=request.model,
        )

    async def complete_async(self, request: ProviderRequest) -> AIResponse:
        raw = await self._post_json_async("https://example.test", headers={}, payload={})
        return AIResponse(
            request_id=request.request_id,
            text=str(raw["text"]),
            provider=self.name,
            model=request.model,
        )

    def post(
        self,
        *,
        headers: Mapping[str, str] | None = None,
        payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self._post_json(
            "https://example.test",
            headers=headers or {},
            payload=payload or {},
        )

    async def post_async(self) -> dict[str, Any]:
        return await self._post_json_async("https://example.test", headers={}, payload={})


def _provider(
    handler: httpx.MockTransport,
    *,
    max_retries: int = 0,
) -> HTTPProvider:
    return HTTPProvider(
        transport=handler,
        async_transport=handler,
        max_retries=max_retries,
    )


@pytest.mark.parametrize(
    ("status", "error_type"),
    [
        (401, ProviderAuthenticationError),
        (403, ProviderAuthenticationError),
        (429, ProviderRateLimitError),
        (400, ProviderError),
        (503, ProviderError),
    ],
)
def test_http_status_mapping(status: int, error_type: type[ProviderError]) -> None:
    transport = httpx.MockTransport(
        lambda request: httpx.Response(status, json={"error": {"message": "failed"}})
    )
    with pytest.raises(error_type, match="failed"):
        _provider(transport).post()


def test_response_shapes_and_error_messages() -> None:
    invalid = httpx.MockTransport(lambda request: httpx.Response(200, content=b"not-json"))
    with pytest.raises(ProviderError, match="invalid JSON"):
        _provider(invalid).post()

    non_object = httpx.MockTransport(lambda request: httpx.Response(200, json=["bad"]))
    with pytest.raises(ProviderError, match="non-object"):
        _provider(non_object).post()

    request = httpx.Request("GET", "https://example.test")
    plain = httpx.Response(500, text="plain error", request=request)
    assert _error_message(plain).startswith("HTTP 500: plain error")
    assert (
        _error_message(httpx.Response(400, json={"error": "simple"}, request=request)) == "simple"
    )
    assert (
        _error_message(httpx.Response(400, json={"message": "message"}, request=request))
        == "message"
    )
    assert "HTTP 400" in _error_message(httpx.Response(400, json=[], request=request))
    assert data_url("text/plain", "YWJj") == "data:text/plain;base64,YWJj"


def test_sync_retry_for_status_and_request_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("cyra.providers.base.time.sleep", lambda delay: None)
    monkeypatch.setattr("cyra.providers.base.random.random", lambda: 0.0)
    attempts = 0

    def retry_handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(503, json={"message": "retry"})
        return httpx.Response(200, json={"text": "ok"})

    provider = _provider(httpx.MockTransport(retry_handler), max_retries=1)
    assert provider.post()["text"] == "ok"
    assert attempts == 2
    assert provider._retry_delay(20) == 8.0

    def request_error(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline", request=request)

    with pytest.raises(ProviderError, match="network error"):
        _provider(httpx.MockTransport(request_error), max_retries=1).post()


def test_sync_timeout_mapping(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("cyra.providers.base.time.sleep", lambda delay: None)

    def timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(ProviderTimeoutError, match="timed out"):
        _provider(httpx.MockTransport(timeout), max_retries=1).post()


@pytest.mark.asyncio
async def test_async_retry_timeout_and_network(monkeypatch: pytest.MonkeyPatch) -> None:
    async def no_sleep(delay: float) -> None:
        return None

    monkeypatch.setattr("cyra.providers.base.asyncio.sleep", no_sleep)
    attempts = 0

    def retry_handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, json={"message": "retry"})
        return httpx.Response(200, json={"text": "ok"})

    provider = _provider(httpx.MockTransport(retry_handler), max_retries=1)
    assert (await provider.post_async())["text"] == "ok"

    def timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(ProviderTimeoutError):
        await _provider(httpx.MockTransport(timeout), max_retries=1).post_async()

    def request_error(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline", request=request)

    with pytest.raises(ProviderError, match="network error"):
        await _provider(httpx.MockTransport(request_error), max_retries=1).post_async()


@pytest.mark.asyncio
async def test_base_fallback_streams_and_close() -> None:
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json={"text": "answer"}))
    provider = _provider(transport)
    request = ProviderRequest(model="m", messages=[])
    assert [chunk.text for chunk in provider.stream(request)] == ["answer"]
    assert [chunk.text async for chunk in provider.stream_async(request)] == ["answer"]
    provider.close()
    await provider.close_async()
