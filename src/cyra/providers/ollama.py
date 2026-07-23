"""Ollama local provider."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator, Iterator
from typing import Any

import httpx

from cyra.exceptions import ProviderError
from cyra.providers.base import BaseProvider
from cyra.types import AIResponse, Message, ProviderRequest, StreamChunk, Usage


class OllamaProvider(BaseProvider):
    """Adapter for a local or remote Ollama server."""

    name = "ollama"

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:11434",
        default_model: str = "llama3.2",
        timeout: float = 120.0,
        max_retries: int = 1,
        transport: httpx.BaseTransport | None = None,
        async_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        super().__init__(
            timeout=timeout,
            max_retries=max_retries,
            transport=transport,
            async_transport=async_transport,
        )
        self.base_url = base_url.rstrip("/")
        self.default_model = default_model

    def complete(self, request: ProviderRequest) -> AIResponse:
        started = time.perf_counter()
        raw = self._post_json(
            f"{self.base_url}/api/chat",
            headers={"Content-Type": "application/json"},
            payload={**self._payload(request), "stream": False},
        )
        return self._response(request, raw, started)

    async def complete_async(self, request: ProviderRequest) -> AIResponse:
        started = time.perf_counter()
        raw = await self._post_json_async(
            f"{self.base_url}/api/chat",
            headers={"Content-Type": "application/json"},
            payload={**self._payload(request), "stream": False},
        )
        return self._response(request, raw, started)

    def stream(self, request: ProviderRequest) -> Iterator[StreamChunk]:
        with self._client.stream(
            "POST",
            f"{self.base_url}/api/chat",
            json={**self._payload(request), "stream": True},
        ) as response:
            self._raise_for_status(response)
            for line in response.iter_lines():
                chunk = self._stream_line(request, line)
                if chunk is not None:
                    yield chunk

    async def stream_async(self, request: ProviderRequest) -> AsyncIterator[StreamChunk]:
        async with self._async_client.stream(
            "POST",
            f"{self.base_url}/api/chat",
            json={**self._payload(request), "stream": True},
        ) as response:
            self._raise_for_status(response)
            async for line in response.aiter_lines():
                chunk = self._stream_line(request, line)
                if chunk is not None:
                    yield chunk

    def _payload(self, request: ProviderRequest) -> dict[str, Any]:
        options: dict[str, Any] = {}
        if request.temperature is not None:
            options["temperature"] = request.temperature
        if request.max_tokens is not None:
            options["num_predict"] = request.max_tokens
        if request.top_p is not None:
            options["top_p"] = request.top_p
        payload: dict[str, Any] = {
            "model": request.model or self.default_model,
            "messages": [_ollama_message(message) for message in request.messages],
            "options": options,
        }
        if request.response_schema is not None:
            payload["format"] = request.response_schema
        return payload

    def _response(
        self,
        request: ProviderRequest,
        raw: dict[str, Any],
        started: float,
    ) -> AIResponse:
        message = raw.get("message")
        if not isinstance(message, dict):
            raise ProviderError("Ollama response has no message", provider=self.name)
        return AIResponse(
            request_id=request.request_id,
            text=str(message.get("content", "")),
            provider=self.name,
            model=str(raw.get("model") or request.model),
            usage=Usage(
                input_tokens=int(raw.get("prompt_eval_count", 0) or 0),
                output_tokens=int(raw.get("eval_count", 0) or 0),
            ),
            latency_ms=(time.perf_counter() - started) * 1000,
            finish_reason="stop" if raw.get("done") else None,
            raw=raw,
        )

    def _stream_line(
        self,
        request: ProviderRequest,
        line: str,
    ) -> StreamChunk | None:
        if not line.strip():
            return None
        try:
            raw = json.loads(line)
        except json.JSONDecodeError:
            return None
        message = raw.get("message", {})
        text = message.get("content", "") if isinstance(message, dict) else ""
        return StreamChunk(
            text=str(text),
            provider=self.name,
            model=str(raw.get("model") or request.model),
            request_id=request.request_id,
            finish_reason="stop" if raw.get("done") else None,
        )


def _ollama_message(message: Message) -> dict[str, Any]:
    if any(media.kind != "image" for media in message.media):
        raise ProviderError(
            "Ollama chat currently supports text and image input only",
            provider="ollama",
        )
    result: dict[str, Any] = {"role": message.role, "content": message.content}
    images = [media.data for media in message.media if media.data]
    if images:
        result["images"] = images
    return result
