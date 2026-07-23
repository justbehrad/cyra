from __future__ import annotations

import httpx
import pytest

from cyra.providers import (
    AnthropicProvider,
    GeminiProvider,
    OpenAICompatibleProvider,
    OpenAIProvider,
)
from cyra.types import Message, ProviderRequest


def _request(model: str) -> ProviderRequest:
    return ProviderRequest(model=model, messages=[Message(role="user", content="hello")])


def test_openai_responses_parser() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/responses"
        return httpx.Response(
            200,
            json={
                "model": "gpt-test",
                "status": "completed",
                "output": [{"content": [{"type": "output_text", "text": "hello back"}]}],
                "usage": {"input_tokens": 4, "output_tokens": 2},
            },
        )

    transport = httpx.MockTransport(handler)
    provider = OpenAIProvider(
        "key",
        default_model="gpt-test",
        transport=transport,
        async_transport=transport,
    )
    response = provider.complete(_request("gpt-test"))
    assert response.text == "hello back"
    assert response.usage.total_tokens == 6


def test_openai_compatible_parser() -> None:
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            json={
                "model": "m",
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 2, "completion_tokens": 1},
            },
        )
    )
    provider = OpenAICompatibleProvider(
        name="custom",
        api_key="",
        base_url="https://example.test/v1",
        default_model="m",
        transport=transport,
        async_transport=transport,
    )
    assert provider.complete(_request("m")).text == "ok"


def test_anthropic_parser() -> None:
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            json={
                "model": "claude",
                "content": [{"type": "text", "text": "anthropic ok"}],
                "usage": {"input_tokens": 3, "output_tokens": 2},
                "stop_reason": "end_turn",
            },
        )
    )
    provider = AnthropicProvider(
        "key",
        default_model="claude",
        transport=transport,
        async_transport=transport,
    )
    assert provider.complete(_request("claude")).text == "anthropic ok"


@pytest.mark.asyncio
async def test_gemini_async_parser() -> None:
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {"parts": [{"text": "gemini ok"}]},
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 2,
                    "candidatesTokenCount": 2,
                },
            },
        )
    )
    provider = GeminiProvider(
        "key",
        default_model="gemini-test",
        transport=transport,
        async_transport=transport,
    )
    response = await provider.complete_async(_request("gemini-test"))
    assert response.text == "gemini ok"
