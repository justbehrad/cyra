from __future__ import annotations

import httpx
import pytest

from cyra.providers import (
    AnthropicProvider,
    CohereProvider,
    GeminiProvider,
    OllamaProvider,
    OpenAICompatibleProvider,
    OpenAIProvider,
)
from cyra.types import Message, ProviderRequest

_EMPTY_TRANSPORT = httpx.MockTransport(lambda request: httpx.Response(200, content=b""))


def _request(model: str) -> ProviderRequest:
    return ProviderRequest(model=model, messages=[Message(role="user", content="hi")])


@pytest.mark.parametrize(
    ("provider", "body", "expected"),
    [
        (
            OpenAIProvider(
                "k",
                default_model="m",
                transport=_EMPTY_TRANSPORT,
                async_transport=_EMPTY_TRANSPORT,
            ),
            'data: {"type":"response.output_text.delta","delta":"openai"}\n\n'
            'data: {"type":"response.completed"}\n\n',
            "openai",
        ),
        (
            OpenAICompatibleProvider(
                name="compatible",
                api_key="",
                base_url="https://example.test/v1",
                default_model="m",
                transport=_EMPTY_TRANSPORT,
                async_transport=_EMPTY_TRANSPORT,
            ),
            'data: {"model":"m","choices":[{"delta":{"content":"compat"}}]}\n\ndata: [DONE]\n\n',
            "compat",
        ),
        (
            AnthropicProvider(
                "k",
                default_model="m",
                transport=_EMPTY_TRANSPORT,
                async_transport=_EMPTY_TRANSPORT,
            ),
            'data: {"type":"content_block_delta","delta":{"text":"claude"}}\n\n'
            'data: {"type":"message_stop"}\n\n',
            "claude",
        ),
        (
            GeminiProvider(
                "k",
                default_model="m",
                transport=_EMPTY_TRANSPORT,
                async_transport=_EMPTY_TRANSPORT,
            ),
            'data: {"candidates":[{"content":{"parts":[{"text":"gemini"}]}}]}\n\n',
            "gemini",
        ),
        (
            CohereProvider(
                "k",
                default_model="m",
                transport=_EMPTY_TRANSPORT,
                async_transport=_EMPTY_TRANSPORT,
            ),
            '{"type":"content-delta","delta":{"message":{"content":{"text":"cohere"}}}}\n'
            '{"type":"message-end"}\n',
            "cohere",
        ),
        (
            OllamaProvider(
                default_model="m",
                transport=_EMPTY_TRANSPORT,
                async_transport=_EMPTY_TRANSPORT,
            ),
            '{"model":"m","message":{"content":"ollama"},"done":false}\n'
            '{"model":"m","message":{"content":""},"done":true}\n',
            "ollama",
        ),
    ],
)
def test_sync_provider_streams(
    provider: object,
    body: str,
    expected: str,
) -> None:
    adapter = provider
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=body.encode()))
    adapter._client.close()  # type: ignore[attr-defined]
    adapter._client = httpx.Client(transport=transport)  # type: ignore[attr-defined]
    chunks = list(adapter.stream(_request("m")))  # type: ignore[attr-defined]
    assert "".join(chunk.text for chunk in chunks) == expected


@pytest.mark.asyncio
async def test_async_openai_compatible_stream() -> None:
    body = 'data: {"model":"m","choices":[{"delta":{"content":"async"}}]}\n\ndata: [DONE]\n\n'
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=body.encode()))
    provider = OpenAICompatibleProvider(
        name="custom",
        api_key="",
        base_url="https://example.test/v1",
        default_model="m",
        transport=_EMPTY_TRANSPORT,
        async_transport=transport,
    )
    chunks = [chunk async for chunk in provider.stream_async(_request("m"))]
    assert "".join(chunk.text for chunk in chunks) == "async"


def test_cohere_and_ollama_complete() -> None:
    cohere_transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            json={
                "message": {"content": [{"type": "text", "text": "ok"}]},
                "usage": {"tokens": {"input_tokens": 1, "output_tokens": 2}},
                "finish_reason": "COMPLETE",
            },
        )
    )
    cohere = CohereProvider(
        "k",
        default_model="m",
        transport=cohere_transport,
        async_transport=_EMPTY_TRANSPORT,
    )
    assert cohere.complete(_request("m")).text == "ok"

    ollama_transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            json={
                "model": "m",
                "message": {"content": "local"},
                "done": True,
                "prompt_eval_count": 3,
                "eval_count": 2,
            },
        )
    )
    ollama = OllamaProvider(
        default_model="m",
        transport=ollama_transport,
        async_transport=_EMPTY_TRANSPORT,
    )
    assert ollama.complete(_request("m")).usage.total_tokens == 5
