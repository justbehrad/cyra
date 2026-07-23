"""Google Gemini generateContent provider."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator, Iterator
from typing import Any

import httpx

from cyra.exceptions import ProviderError
from cyra.providers.base import BaseProvider
from cyra.types import AIResponse, Message, ProviderRequest, StreamChunk, Usage


class GeminiProvider(BaseProvider):
    """Native adapter for the Gemini REST API."""

    name = "gemini"

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        default_model: str = "gemini-3.1-flash-lite",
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
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }

    def complete(self, request: ProviderRequest) -> AIResponse:
        started = time.perf_counter()
        raw = self._post_json(
            self._url(request.model, stream=False),
            headers=self.headers,
            payload=self._payload(request),
        )
        return self._response(request, raw, started)

    async def complete_async(self, request: ProviderRequest) -> AIResponse:
        started = time.perf_counter()
        raw = await self._post_json_async(
            self._url(request.model, stream=False),
            headers=self.headers,
            payload=self._payload(request),
        )
        return self._response(request, raw, started)

    def stream(self, request: ProviderRequest) -> Iterator[StreamChunk]:
        with self._client.stream(
            "POST",
            self._url(request.model, stream=True),
            headers=self.headers,
            json=self._payload(request),
        ) as response:
            self._raise_for_status(response)
            for line in response.iter_lines():
                chunk = self._stream_line(request, line)
                if chunk is not None:
                    yield chunk

    async def stream_async(self, request: ProviderRequest) -> AsyncIterator[StreamChunk]:
        async with self._async_client.stream(
            "POST",
            self._url(request.model, stream=True),
            headers=self.headers,
            json=self._payload(request),
        ) as response:
            self._raise_for_status(response)
            async for line in response.aiter_lines():
                chunk = self._stream_line(request, line)
                if chunk is not None:
                    yield chunk

    def _url(self, model: str, *, stream: bool) -> str:
        action = "streamGenerateContent?alt=sse" if stream else "generateContent"
        return f"{self.base_url}/models/{model or self.default_model}:{action}"

    def _payload(self, request: ProviderRequest) -> dict[str, Any]:
        system = "\n\n".join(
            message.content for message in request.messages if message.role == "system"
        )
        payload: dict[str, Any] = {
            "contents": [
                _gemini_message(message) for message in request.messages if message.role != "system"
            ],
            "generationConfig": {},
        }
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        config = payload["generationConfig"]
        if request.temperature is not None:
            config["temperature"] = request.temperature
        if request.max_tokens is not None:
            config["maxOutputTokens"] = request.max_tokens
        if request.top_p is not None:
            config["topP"] = request.top_p
        if request.stop:
            config["stopSequences"] = request.stop
        if request.response_schema is not None:
            config["responseMimeType"] = "application/json"
            config["responseJsonSchema"] = request.response_schema
        return payload

    def _response(
        self,
        request: ProviderRequest,
        raw: dict[str, Any],
        started: float,
    ) -> AIResponse:
        text, finish_reason = _gemini_text(raw)
        usage_raw = raw.get("usageMetadata")
        usage = Usage()
        if isinstance(usage_raw, dict):
            usage = Usage(
                input_tokens=int(usage_raw.get("promptTokenCount", 0) or 0),
                output_tokens=int(usage_raw.get("candidatesTokenCount", 0) or 0),
                cached_tokens=int(usage_raw.get("cachedContentTokenCount", 0) or 0),
            )
        return AIResponse(
            request_id=request.request_id,
            text=text,
            provider=self.name,
            model=request.model,
            usage=usage,
            latency_ms=(time.perf_counter() - started) * 1000,
            finish_reason=finish_reason,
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
            raw = json.loads(stripped)
        except json.JSONDecodeError:
            return None
        text, finish_reason = _gemini_text(raw)
        if not text and not finish_reason:
            return None
        return StreamChunk(
            text=text,
            provider=self.name,
            model=request.model,
            request_id=request.request_id,
            finish_reason=finish_reason,
        )


def _gemini_message(message: Message) -> dict[str, Any]:
    role = "model" if message.role == "assistant" else "user"
    parts: list[dict[str, Any]] = [{"text": message.content}]
    for media in message.media:
        if media.data:
            parts.append(
                {
                    "inlineData": {
                        "mimeType": media.mime_type,
                        "data": media.data,
                    }
                }
            )
        elif media.url:
            parts.append(
                {
                    "fileData": {
                        "mimeType": media.mime_type,
                        "fileUri": media.url,
                    }
                }
            )
    return {"role": role, "parts": parts}


def _gemini_text(raw: dict[str, Any]) -> tuple[str, str | None]:
    candidates = raw.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        feedback = raw.get("promptFeedback")
        raise ProviderError(
            f"Gemini returned no candidates: {feedback!r}",
            provider="gemini",
        )
    candidate = candidates[0]
    if not isinstance(candidate, dict):
        raise ProviderError("Invalid Gemini candidate", provider="gemini")
    content = candidate.get("content")
    parts = content.get("parts", []) if isinstance(content, dict) else []
    text = "".join(
        str(part.get("text", "")) for part in parts if isinstance(part, dict) and "text" in part
    )
    finish = str(candidate.get("finishReason") or "") or None
    return text, finish
