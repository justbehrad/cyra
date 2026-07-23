"""Fully customizable HTTP provider adapter."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from typing import Any

import httpx

from cyra.providers.base import BaseProvider
from cyra.types import AIResponse, ProviderRequest, StreamChunk

RequestBuilder = Callable[[ProviderRequest], Mapping[str, Any]]
ResponseParser = Callable[[dict[str, Any], ProviderRequest], AIResponse]
StreamParser = Callable[[str, ProviderRequest], StreamChunk | None]


class CustomHTTPProvider(BaseProvider):
    """Adapter for an arbitrary JSON-over-HTTP inference endpoint.

    Callers supply pure request and response conversion functions. This keeps
    authentication, retry behavior, sync/async I/O, and errors consistent while
    allowing any endpoint schema.
    """

    def __init__(
        self,
        *,
        name: str,
        endpoint: str,
        default_model: str,
        request_builder: RequestBuilder,
        response_parser: ResponseParser,
        headers: Mapping[str, str] | None = None,
        stream_parser: StreamParser | None = None,
        timeout: float = 60.0,
        max_retries: int = 2,
        transport: httpx.BaseTransport | None = None,
        async_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        super().__init__(
            timeout=timeout,
            max_retries=max_retries,
            transport=transport,
            async_transport=async_transport,
        )
        self.name = name
        self.endpoint = endpoint
        self.default_model = default_model
        self.request_builder = request_builder
        self.response_parser = response_parser
        self.stream_parser = stream_parser
        self.headers = {"Content-Type": "application/json", **dict(headers or {})}

    def complete(self, request: ProviderRequest) -> AIResponse:
        started = time.perf_counter()
        raw = self._post_json(
            self.endpoint,
            headers=self.headers,
            payload=self.request_builder(request),
        )
        response = self.response_parser(raw, request)
        if response.latency_ms == 0:
            response.latency_ms = (time.perf_counter() - started) * 1000
        return response

    async def complete_async(self, request: ProviderRequest) -> AIResponse:
        started = time.perf_counter()
        raw = await self._post_json_async(
            self.endpoint,
            headers=self.headers,
            payload=self.request_builder(request),
        )
        response = self.response_parser(raw, request)
        if response.latency_ms == 0:
            response.latency_ms = (time.perf_counter() - started) * 1000
        return response

    def stream(self, request: ProviderRequest) -> Iterator[StreamChunk]:
        if self.stream_parser is None:
            yield from super().stream(request)
            return
        with self._client.stream(
            "POST",
            self.endpoint,
            headers=self.headers,
            json=dict(self.request_builder(request)),
        ) as response:
            self._raise_for_status(response)
            for line in response.iter_lines():
                chunk = self.stream_parser(line, request)
                if chunk is not None:
                    yield chunk

    async def stream_async(self, request: ProviderRequest) -> AsyncIterator[StreamChunk]:
        if self.stream_parser is None:
            async for chunk in super().stream_async(request):
                yield chunk
            return
        async with self._async_client.stream(
            "POST",
            self.endpoint,
            headers=self.headers,
            json=dict(self.request_builder(request)),
        ) as response:
            self._raise_for_status(response)
            async for line in response.aiter_lines():
                parsed_chunk = self.stream_parser(line, request)
                if parsed_chunk is not None:
                    yield parsed_chunk
