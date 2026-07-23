"""Cohere v2 Chat provider."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator, Iterator
from typing import Any

import httpx

from cyra.exceptions import ProviderError
from cyra.providers.base import BaseProvider
from cyra.types import AIResponse, Message, ProviderRequest, StreamChunk, Usage


class CohereProvider(BaseProvider):
    """Native adapter for Cohere's v2 Chat API."""

    name = "cohere"

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = "https://api.cohere.com/v2",
        default_model: str = "command-a-03-2025",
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
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.default_model = default_model

    @property
    def headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def complete(self, request: ProviderRequest) -> AIResponse:
        started = time.perf_counter()
        raw = self._post_json(
            f"{self.base_url}/chat",
            headers=self.headers,
            payload=self._payload(request),
        )
        return self._response(request, raw, started)

    async def complete_async(self, request: ProviderRequest) -> AIResponse:
        started = time.perf_counter()
        raw = await self._post_json_async(
            f"{self.base_url}/chat",
            headers=self.headers,
            payload=self._payload(request),
        )
        return self._response(request, raw, started)

    def stream(self, request: ProviderRequest) -> Iterator[StreamChunk]:
        payload = {**self._payload(request), "stream": True}
        with self._client.stream(
            "POST",
            f"{self.base_url}/chat",
            headers=self.headers,
            json=payload,
        ) as response:
            self._raise_for_status(response)
            for line in response.iter_lines():
                chunk = self._stream_line(request, line)
                if chunk is not None:
                    yield chunk

    async def stream_async(self, request: ProviderRequest) -> AsyncIterator[StreamChunk]:
        payload = {**self._payload(request), "stream": True}
        async with self._async_client.stream(
            "POST",
            f"{self.base_url}/chat",
            headers=self.headers,
            json=payload,
        ) as response:
            self._raise_for_status(response)
            async for line in response.aiter_lines():
                chunk = self._stream_line(request, line)
                if chunk is not None:
                    yield chunk

    def _payload(self, request: ProviderRequest) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": request.model or self.default_model,
            "messages": [_cohere_message(message) for message in request.messages],
        }
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens
        if request.stop:
            payload["stop_sequences"] = request.stop
        if request.response_schema is not None:
            payload["response_format"] = {
                "type": "json_object",
                "schema": request.response_schema,
            }
        return payload

    def _response(
        self,
        request: ProviderRequest,
        raw: dict[str, Any],
        started: float,
    ) -> AIResponse:
        message = raw.get("message")
        content = message.get("content", []) if isinstance(message, dict) else []
        text = "".join(
            str(part.get("text", ""))
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )
        usage_raw = raw.get("usage")
        tokens = usage_raw.get("tokens", {}) if isinstance(usage_raw, dict) else {}
        usage = Usage(
            input_tokens=int(tokens.get("input_tokens", 0) or 0),
            output_tokens=int(tokens.get("output_tokens", 0) or 0),
        )
        return AIResponse(
            request_id=request.request_id,
            text=text,
            provider=self.name,
            model=request.model,
            usage=usage,
            latency_ms=(time.perf_counter() - started) * 1000,
            finish_reason=str(raw.get("finish_reason") or "") or None,
            raw=raw,
        )

    def _stream_line(
        self,
        request: ProviderRequest,
        line: str,
    ) -> StreamChunk | None:
        stripped = line.removeprefix("data:").strip()
        if not stripped:
            return None
        try:
            event = json.loads(stripped)
        except json.JSONDecodeError:
            return None
        event_type = event.get("type")
        if event_type == "content-delta":
            delta = event.get("delta", {})
            message = delta.get("message", {}) if isinstance(delta, dict) else {}
            content = message.get("content", {}) if isinstance(message, dict) else {}
            text = content.get("text", "") if isinstance(content, dict) else ""
            return StreamChunk(
                text=str(text),
                provider=self.name,
                model=request.model,
                request_id=request.request_id,
            )
        if event_type == "message-end":
            return StreamChunk(
                text="",
                provider=self.name,
                model=request.model,
                request_id=request.request_id,
                finish_reason="complete",
            )
        return None


def _cohere_message(message: Message) -> dict[str, Any]:
    role = {
        "system": "system",
        "user": "user",
        "assistant": "assistant",
        "tool": "tool",
    }[message.role]
    content: list[dict[str, Any]] = [{"type": "text", "text": message.content}]
    for media in message.media:
        if media.kind != "image":
            raise ProviderError(
                f"Cohere chat does not accept {media.kind} through this adapter",
                provider="cohere",
            )
        if not media.url:
            raise ProviderError(
                "Cohere image input requires a URL",
                provider="cohere",
            )
        content.append({"type": "image_url", "image_url": {"url": media.url}})
    return {"role": role, "content": content}
