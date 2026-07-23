from __future__ import annotations

import json

import httpx
import pytest

from cyra import AIResponse, CustomHTTPProvider
from cyra.types import Message, ProviderRequest, StreamChunk


def _build(request: ProviderRequest) -> dict[str, str]:
    return {"prompt": request.messages[-1].content}


def _parse(raw: dict[str, object], request: ProviderRequest) -> AIResponse:
    return AIResponse(
        request_id=request.request_id,
        text=str(raw["answer"]),
        provider="internal",
        model=request.model,
    )


def _stream(line: str, request: ProviderRequest) -> StreamChunk | None:
    if not line:
        return None
    value = json.loads(line)
    return StreamChunk(
        text=str(value["delta"]),
        provider="internal",
        model=request.model,
        request_id=request.request_id,
    )


def _request() -> ProviderRequest:
    return ProviderRequest(model="v1", messages=[Message(role="user", content="hello")])


def test_custom_http_provider_complete_and_stream() -> None:
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            content=(
                b'{"answer":"ok"}'
                if request.headers.get("x-stream") != "1"
                else b'{"delta":"a"}\n{"delta":"b"}\n'
            ),
        )
    )
    provider = CustomHTTPProvider(
        name="internal",
        endpoint="https://example.test/generate",
        default_model="v1",
        request_builder=_build,
        response_parser=_parse,
        stream_parser=_stream,
        transport=transport,
        async_transport=transport,
    )
    assert provider.complete(_request()).text == "ok"

    provider.headers["x-stream"] = "1"
    assert "".join(chunk.text for chunk in provider.stream(_request())) == "ab"


@pytest.mark.asyncio
async def test_custom_http_provider_async() -> None:
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json={"answer": "async"}))
    provider = CustomHTTPProvider(
        name="internal",
        endpoint="https://example.test/generate",
        default_model="v1",
        request_builder=_build,
        response_parser=_parse,
        transport=transport,
        async_transport=transport,
    )
    assert (await provider.complete_async(_request())).text == "async"
