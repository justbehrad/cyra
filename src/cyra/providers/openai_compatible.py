"""OpenAI-compatible Chat Completions provider."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator, Iterator, Mapping
from typing import Any

import httpx

from cyra.exceptions import ProviderError
from cyra.providers.base import BaseProvider, data_url
from cyra.types import AIResponse, Message, ProviderRequest, StreamChunk, Usage


class OpenAICompatibleProvider(BaseProvider):
    """Adapter for any OpenAI-compatible `/chat/completions` endpoint."""

    def __init__(
        self,
        *,
        name: str,
        api_key: str,
        base_url: str,
        default_model: str,
        headers: Mapping[str, str] | None = None,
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
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.default_model = default_model
        self.extra_headers = dict(headers or {})

    @property
    def headers(self) -> dict[str, str]:
        """Return request headers."""
        headers = {
            "Content-Type": "application/json",
            **self.extra_headers,
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def complete(self, request: ProviderRequest) -> AIResponse:
        started = time.perf_counter()
        raw = self._post_json(
            f"{self.base_url}/chat/completions",
            headers=self.headers,
            payload=self._payload(request),
        )
        return self._response(request, raw, started)

    async def complete_async(self, request: ProviderRequest) -> AIResponse:
        started = time.perf_counter()
        raw = await self._post_json_async(
            f"{self.base_url}/chat/completions",
            headers=self.headers,
            payload=self._payload(request),
        )
        return self._response(request, raw, started)

    def stream(self, request: ProviderRequest) -> Iterator[StreamChunk]:
        payload = {**self._payload(request), "stream": True}
        try:
            with self._client.stream(
                "POST",
                f"{self.base_url}/chat/completions",
                headers=self.headers,
                json=payload,
            ) as response:
                self._raise_for_status(response)
                yield from self._parse_stream(request, response.iter_lines())
        except httpx.TimeoutException as exc:
            raise ProviderError(
                f"{self.name} stream timed out",
                provider=self.name,
                retryable=True,
            ) from exc
        except httpx.RequestError as exc:
            raise ProviderError(
                f"{self.name} stream failed: {exc}",
                provider=self.name,
                retryable=True,
            ) from exc

    async def stream_async(self, request: ProviderRequest) -> AsyncIterator[StreamChunk]:
        payload = {**self._payload(request), "stream": True}
        try:
            async with self._async_client.stream(
                "POST",
                f"{self.base_url}/chat/completions",
                headers=self.headers,
                json=payload,
            ) as response:
                self._raise_for_status(response)
                async for line in response.aiter_lines():
                    chunk = self._parse_stream_line(request, line)
                    if chunk is not None:
                        yield chunk
        except httpx.TimeoutException as exc:
            raise ProviderError(
                f"{self.name} stream timed out",
                provider=self.name,
                retryable=True,
            ) from exc
        except httpx.RequestError as exc:
            raise ProviderError(
                f"{self.name} stream failed: {exc}",
                provider=self.name,
                retryable=True,
            ) from exc

    def _payload(self, request: ProviderRequest) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": request.model or self.default_model,
            "messages": [_openai_message(message) for message in request.messages],
        }
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens
        if request.top_p is not None:
            payload["top_p"] = request.top_p
        if request.stop:
            payload["stop"] = request.stop
        if request.response_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "cyra_response",
                    "strict": True,
                    "schema": request.response_schema,
                },
            }
        return payload

    def _response(
        self,
        request: ProviderRequest,
        raw: dict[str, Any],
        started: float,
    ) -> AIResponse:
        choices = raw.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ProviderError(
                f"{self.name} response has no choices",
                provider=self.name,
            )
        first = choices[0]
        if not isinstance(first, dict):
            raise ProviderError("Invalid choice object", provider=self.name)
        message = first.get("message", {})
        text = message.get("content", "") if isinstance(message, dict) else ""
        if isinstance(text, list):
            text = "".join(
                str(part.get("text", ""))
                for part in text
                if isinstance(part, dict) and part.get("type") in {"text", "output_text"}
            )
        usage = _openai_usage(raw.get("usage"))
        return AIResponse(
            request_id=request.request_id,
            text=str(text or ""),
            provider=self.name,
            model=str(raw.get("model") or request.model),
            usage=usage,
            latency_ms=(time.perf_counter() - started) * 1000,
            finish_reason=str(first.get("finish_reason") or "") or None,
            raw=raw,
        )

    def _parse_stream(
        self,
        request: ProviderRequest,
        lines: Iterator[str],
    ) -> Iterator[StreamChunk]:
        for line in lines:
            chunk = self._parse_stream_line(request, line)
            if chunk is not None:
                yield chunk

    def _parse_stream_line(
        self,
        request: ProviderRequest,
        line: str,
    ) -> StreamChunk | None:
        stripped = line.removeprefix("data:").strip()
        if not stripped or stripped == "[DONE]":
            return None
        try:
            raw = json.loads(stripped)
        except json.JSONDecodeError:
            return None
        choices = raw.get("choices", [])
        if not choices:
            return None
        choice = choices[0]
        delta = choice.get("delta", {})
        content = delta.get("content", "") if isinstance(delta, dict) else ""
        if not content and not choice.get("finish_reason"):
            return None
        return StreamChunk(
            text=str(content or ""),
            provider=self.name,
            model=str(raw.get("model") or request.model),
            request_id=request.request_id,
            finish_reason=choice.get("finish_reason"),
        )


def _openai_message(message: Message) -> dict[str, Any]:
    if not message.media:
        return {"role": message.role, "content": message.content}
    parts: list[dict[str, Any]] = [{"type": "text", "text": message.content}]
    for media in message.media:
        media_url = media.url or data_url(media.mime_type, media.data or "")
        if media.kind == "image":
            parts.append({"type": "image_url", "image_url": {"url": media_url}})
        elif media.kind == "audio":
            parts.append(
                {
                    "type": "input_audio",
                    "input_audio": {
                        "data": media.data,
                        "format": media.mime_type.split("/")[-1],
                    },
                }
            )
        else:
            parts.append({"type": "video_url", "video_url": {"url": media_url}})
    return {"role": message.role, "content": parts}


def _openai_usage(value: object) -> Usage:
    if not isinstance(value, dict):
        return Usage()
    details = value.get("prompt_tokens_details")
    cached = details.get("cached_tokens", 0) if isinstance(details, dict) else 0
    return Usage(
        input_tokens=int(value.get("prompt_tokens", 0) or 0),
        output_tokens=int(value.get("completion_tokens", 0) or 0),
        cached_tokens=int(cached or 0),
    )
