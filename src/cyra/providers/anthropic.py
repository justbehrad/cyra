"""Anthropic Messages API provider."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator, Iterator
from typing import Any

import httpx

from cyra.exceptions import ProviderError
from cyra.providers.base import BaseProvider
from cyra.types import AIResponse, Message, ProviderRequest, StreamChunk, Usage


class AnthropicProvider(BaseProvider):
    """Native adapter for Anthropic's Messages API."""

    name = "anthropic"

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = "https://api.anthropic.com/v1",
        default_model: str = "claude-sonnet-5",
        api_version: str = "2023-06-01",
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
        self.api_version = api_version

    @property
    def headers(self) -> dict[str, str]:
        return {
            "x-api-key": self.api_key,
            "anthropic-version": self.api_version,
            "Content-Type": "application/json",
        }

    def complete(self, request: ProviderRequest) -> AIResponse:
        started = time.perf_counter()
        raw = self._post_json(
            f"{self.base_url}/messages",
            headers=self.headers,
            payload=self._payload(request),
        )
        return self._response(request, raw, started)

    async def complete_async(self, request: ProviderRequest) -> AIResponse:
        started = time.perf_counter()
        raw = await self._post_json_async(
            f"{self.base_url}/messages",
            headers=self.headers,
            payload=self._payload(request),
        )
        return self._response(request, raw, started)

    def stream(self, request: ProviderRequest) -> Iterator[StreamChunk]:
        payload = {**self._payload(request), "stream": True}
        with self._client.stream(
            "POST",
            f"{self.base_url}/messages",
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
            f"{self.base_url}/messages",
            headers=self.headers,
            json=payload,
        ) as response:
            self._raise_for_status(response)
            async for line in response.aiter_lines():
                chunk = self._stream_line(request, line)
                if chunk is not None:
                    yield chunk

    def _payload(self, request: ProviderRequest) -> dict[str, Any]:
        system = "\n\n".join(
            message.content for message in request.messages if message.role == "system"
        )
        messages = [
            _anthropic_message(message) for message in request.messages if message.role != "system"
        ]
        payload: dict[str, Any] = {
            "model": request.model or self.default_model,
            "messages": messages,
            "max_tokens": request.max_tokens or 4096,
        }
        if system:
            payload["system"] = system
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.top_p is not None:
            payload["top_p"] = request.top_p
        if request.stop:
            payload["stop_sequences"] = request.stop
        return payload

    def _response(
        self,
        request: ProviderRequest,
        raw: dict[str, Any],
        started: float,
    ) -> AIResponse:
        content = raw.get("content")
        if not isinstance(content, list):
            raise ProviderError("Anthropic response has no content", provider=self.name)
        text = "".join(
            str(part.get("text", ""))
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )
        usage_raw = raw.get("usage")
        usage = Usage()
        if isinstance(usage_raw, dict):
            usage = Usage(
                input_tokens=int(usage_raw.get("input_tokens", 0) or 0),
                output_tokens=int(usage_raw.get("output_tokens", 0) or 0),
                cached_tokens=int(usage_raw.get("cache_read_input_tokens", 0) or 0),
            )
        return AIResponse(
            request_id=request.request_id,
            text=text,
            provider=self.name,
            model=str(raw.get("model") or request.model),
            usage=usage,
            latency_ms=(time.perf_counter() - started) * 1000,
            finish_reason=str(raw.get("stop_reason") or "") or None,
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
        if event.get("type") == "content_block_delta":
            delta = event.get("delta", {})
            text = delta.get("text", "") if isinstance(delta, dict) else ""
            return StreamChunk(
                text=str(text),
                provider=self.name,
                model=request.model,
                request_id=request.request_id,
            )
        if event.get("type") == "message_stop":
            return StreamChunk(
                text="",
                provider=self.name,
                model=request.model,
                request_id=request.request_id,
                finish_reason="stop",
            )
        return None


def _anthropic_message(message: Message) -> dict[str, Any]:
    role = "assistant" if message.role == "assistant" else "user"
    content: list[dict[str, Any]] = [{"type": "text", "text": message.content}]
    for media in message.media:
        if media.kind != "image":
            raise ProviderError(
                f"Anthropic chat does not accept {media.kind} through this adapter",
                provider="anthropic",
            )
        if media.data:
            source: dict[str, Any] = {
                "type": "base64",
                "media_type": media.mime_type,
                "data": media.data,
            }
        elif media.url:
            source = {"type": "url", "url": media.url}
        else:
            raise ProviderError("Image has neither data nor URL", provider="anthropic")
        content.append({"type": "image", "source": source})
    return {"role": role, "content": content}
