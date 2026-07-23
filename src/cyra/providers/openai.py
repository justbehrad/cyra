"""OpenAI Responses API provider."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator, Iterator
from typing import Any

import httpx

from cyra.exceptions import ProviderError
from cyra.providers.base import BaseProvider, data_url
from cyra.types import AIResponse, Message, ProviderRequest, StreamChunk, Usage


class OpenAIProvider(BaseProvider):
    """Native adapter for OpenAI's Responses API."""

    name = "openai"

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = "https://api.openai.com/v1",
        default_model: str = "gpt-5.6-terra",
        organization: str | None = None,
        project: str | None = None,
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
        self.organization = organization
        self.project = project

    @property
    def headers(self) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        if self.organization:
            headers["OpenAI-Organization"] = self.organization
        if self.project:
            headers["OpenAI-Project"] = self.project
        return headers

    def complete(self, request: ProviderRequest) -> AIResponse:
        started = time.perf_counter()
        raw = self._post_json(
            f"{self.base_url}/responses",
            headers=self.headers,
            payload=self._payload(request),
        )
        return self._response(request, raw, started)

    async def complete_async(self, request: ProviderRequest) -> AIResponse:
        started = time.perf_counter()
        raw = await self._post_json_async(
            f"{self.base_url}/responses",
            headers=self.headers,
            payload=self._payload(request),
        )
        return self._response(request, raw, started)

    def stream(self, request: ProviderRequest) -> Iterator[StreamChunk]:
        payload = {**self._payload(request), "stream": True}
        with self._client.stream(
            "POST",
            f"{self.base_url}/responses",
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
            f"{self.base_url}/responses",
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
            "input": [_response_message(message) for message in request.messages],
        }
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.max_tokens is not None:
            payload["max_output_tokens"] = request.max_tokens
        if request.top_p is not None:
            payload["top_p"] = request.top_p
        if request.response_schema is not None:
            payload["text"] = {
                "format": {
                    "type": "json_schema",
                    "name": "cyra_response",
                    "strict": True,
                    "schema": request.response_schema,
                }
            }
        return payload

    def _response(
        self,
        request: ProviderRequest,
        raw: dict[str, Any],
        started: float,
    ) -> AIResponse:
        text = str(raw.get("output_text") or _extract_output_text(raw))
        if not text and raw.get("status") not in {"completed", None}:
            raise ProviderError(
                f"OpenAI response status is {raw.get('status')!r}",
                provider=self.name,
            )
        usage_raw = raw.get("usage")
        usage = Usage()
        if isinstance(usage_raw, dict):
            input_details = usage_raw.get("input_tokens_details")
            usage = Usage(
                input_tokens=int(usage_raw.get("input_tokens", 0) or 0),
                output_tokens=int(usage_raw.get("output_tokens", 0) or 0),
                cached_tokens=int(
                    input_details.get("cached_tokens", 0) if isinstance(input_details, dict) else 0
                ),
            )
        return AIResponse(
            request_id=request.request_id,
            text=text,
            provider=self.name,
            model=str(raw.get("model") or request.model),
            usage=usage,
            latency_ms=(time.perf_counter() - started) * 1000,
            finish_reason=str(raw.get("status") or "") or None,
            raw=raw,
        )

    def _stream_line(
        self,
        request: ProviderRequest,
        line: str,
    ) -> StreamChunk | None:
        stripped = line.removeprefix("data:").strip()
        if not stripped or stripped == "[DONE]":
            return None
        try:
            event = json.loads(stripped)
        except json.JSONDecodeError:
            return None
        event_type = event.get("type")
        if event_type == "response.output_text.delta":
            return StreamChunk(
                text=str(event.get("delta", "")),
                provider=self.name,
                model=request.model,
                request_id=request.request_id,
            )
        if event_type in {"response.completed", "response.incomplete"}:
            return StreamChunk(
                text="",
                provider=self.name,
                model=request.model,
                request_id=request.request_id,
                finish_reason=str(event_type).removeprefix("response."),
            )
        return None


def _response_message(message: Message) -> dict[str, Any]:
    content: list[dict[str, Any]] = [{"type": "input_text", "text": message.content}]
    for media in message.media:
        value = media.url or data_url(media.mime_type, media.data or "")
        if media.kind == "image":
            content.append({"type": "input_image", "image_url": value})
        elif media.kind == "audio":
            content.append(
                {
                    "type": "input_audio",
                    "input_audio": {
                        "data": media.data,
                        "format": media.mime_type.split("/")[-1],
                    },
                }
            )
        else:
            content.append({"type": "input_file", "file_data": value})
    return {"role": message.role, "content": content}


def _extract_output_text(raw: dict[str, Any]) -> str:
    output = raw.get("output")
    if not isinstance(output, list):
        return ""
    texts: list[str] = []
    for item in output:
        if not isinstance(item, dict):
            continue
        content = item.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict) and part.get("type") in {"output_text", "text"}:
                texts.append(str(part.get("text", "")))
    return "".join(texts)
