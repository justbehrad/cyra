from __future__ import annotations

import httpx
import pytest

from cyra import AIResponse
from cyra.exceptions import ProviderError
from cyra.providers import (
    AnthropicProvider,
    CohereProvider,
    CustomHTTPProvider,
    GeminiProvider,
    OllamaProvider,
    OpenAICompatibleProvider,
    OpenAIProvider,
)
from cyra.providers.anthropic import _anthropic_message
from cyra.providers.cohere import _cohere_message
from cyra.providers.gemini import _gemini_message, _gemini_text
from cyra.providers.ollama import _ollama_message
from cyra.providers.openai import _extract_output_text, _response_message
from cyra.providers.openai_compatible import _openai_message, _openai_usage
from cyra.types import Media, Message, ProviderRequest, StreamChunk

_EMPTY = httpx.MockTransport(lambda request: httpx.Response(200, content=b""))


def _request(*, media: list[Media] | None = None) -> ProviderRequest:
    return ProviderRequest(
        model="m",
        messages=[
            Message(role="system", content="system"),
            Message(role="assistant", content="previous"),
            Message(role="user", content="hello", media=media or []),
        ],
        temperature=0.2,
        max_tokens=100,
        top_p=0.8,
        stop=["stop"],
        response_schema={"type": "object"},
    )


def test_provider_payload_options_and_media_mappings() -> None:
    image_data = Media(kind="image", mime_type="image/png", data="aW1hZ2U=")
    image_url = Media(kind="image", mime_type="image/png", url="https://example.test/image.png")
    audio = Media(kind="audio", mime_type="audio/wav", data="YXVkaW8=")
    video = Media(kind="video", mime_type="video/mp4", url="https://example.test/video.mp4")

    openai = OpenAIProvider(
        "key",
        organization="org",
        project="project",
        transport=_EMPTY,
        async_transport=_EMPTY,
    )
    assert openai.headers["OpenAI-Organization"] == "org"
    payload = openai._payload(_request(media=[image_data, audio, video]))
    assert payload["temperature"] == 0.2
    assert payload["max_output_tokens"] == 100
    assert payload["top_p"] == 0.8
    assert payload["text"]["format"]["type"] == "json_schema"
    response_content = _response_message(_request(media=[image_data, audio, video]).messages[-1])[
        "content"
    ]
    assert len(response_content) == 4

    compatible = OpenAICompatibleProvider(
        name="compatible",
        api_key="key",
        base_url="https://example.test/v1/",
        default_model="default",
        headers={"X-Test": "yes"},
        transport=_EMPTY,
        async_transport=_EMPTY,
    )
    compatible_payload = compatible._payload(_request(media=[image_url, audio, video]))
    assert compatible.headers["Authorization"] == "Bearer key"
    assert compatible.headers["X-Test"] == "yes"
    assert compatible_payload["stop"] == ["stop"]
    assert compatible_payload["response_format"]["type"] == "json_schema"
    compatible_content = _openai_message(_request(media=[image_url, audio, video]).messages[-1])[
        "content"
    ]
    assert len(compatible_content) == 4

    anthropic = AnthropicProvider("key", transport=_EMPTY, async_transport=_EMPTY)
    anthropic_payload = anthropic._payload(_request(media=[image_data]))
    assert anthropic_payload["system"] == "system"
    assert anthropic_payload["stop_sequences"] == ["stop"]
    assert (
        _anthropic_message(Message(role="user", content="x", media=[image_url]))["content"][1][
            "source"
        ]["type"]
        == "url"
    )

    gemini = GeminiProvider("key", transport=_EMPTY, async_transport=_EMPTY)
    gemini_payload = gemini._payload(_request(media=[image_data, video]))
    assert gemini_payload["systemInstruction"]["parts"][0]["text"] == "system"
    assert gemini_payload["generationConfig"]["responseMimeType"] == "application/json"
    assert gemini._url("", stream=True).endswith(":streamGenerateContent?alt=sse")
    gemini_message = Message(role="assistant", content="x", media=[image_data, video])
    assert len(_gemini_message(gemini_message)["parts"]) == 3

    cohere = CohereProvider("key", transport=_EMPTY, async_transport=_EMPTY)
    cohere_payload = cohere._payload(_request(media=[image_url]))
    assert cohere_payload["stop_sequences"] == ["stop"]
    assert cohere_payload["response_format"]["type"] == "json_object"

    ollama = OllamaProvider(transport=_EMPTY, async_transport=_EMPTY)
    ollama_payload = ollama._payload(_request(media=[image_data]))
    assert ollama_payload["options"] == {
        "temperature": 0.2,
        "num_predict": 100,
        "top_p": 0.8,
    }
    assert ollama_payload["format"] == {"type": "object"}
    assert _ollama_message(Message(role="user", content="x", media=[image_data]))["images"]


@pytest.mark.parametrize(
    ("mapping", "media", "message"),
    [
        (
            _anthropic_message,
            Media(kind="audio", mime_type="audio/wav", data="x"),
            "does not accept",
        ),
        (_anthropic_message, Media(kind="image", mime_type="image/png"), "neither data nor URL"),
        (_cohere_message, Media(kind="audio", mime_type="audio/wav", data="x"), "does not accept"),
        (_cohere_message, Media(kind="image", mime_type="image/png", data="x"), "requires a URL"),
        (_ollama_message, Media(kind="video", mime_type="video/mp4", data="x"), "text and image"),
    ],
)
def test_unsupported_media_errors(
    mapping: object,
    media: Media,
    message: str,
) -> None:
    with pytest.raises(ProviderError, match=message):
        mapping(Message(role="user", content="x", media=[media]))  # type: ignore[operator]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "body", "expected"),
    [
        (
            OpenAIProvider("k", default_model="m", transport=_EMPTY, async_transport=_EMPTY),
            'data: {"type":"response.output_text.delta","delta":"openai"}\n\n',
            "openai",
        ),
        (
            AnthropicProvider("k", default_model="m", transport=_EMPTY, async_transport=_EMPTY),
            'data: {"type":"content_block_delta","delta":{"text":"anthropic"}}\n\n',
            "anthropic",
        ),
        (
            GeminiProvider("k", default_model="m", transport=_EMPTY, async_transport=_EMPTY),
            'data: {"candidates":[{"content":{"parts":[{"text":"gemini"}]}}]}\n\n',
            "gemini",
        ),
        (
            CohereProvider("k", default_model="m", transport=_EMPTY, async_transport=_EMPTY),
            '{"type":"content-delta","delta":{"message":{"content":{"text":"cohere"}}}}\n',
            "cohere",
        ),
        (
            OllamaProvider(default_model="m", transport=_EMPTY, async_transport=_EMPTY),
            '{"model":"m","message":{"content":"ollama"},"done":false}\n',
            "ollama",
        ),
    ],
)
async def test_async_provider_streams(provider: object, body: str, expected: str) -> None:
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=body.encode()))
    await provider._async_client.aclose()  # type: ignore[attr-defined]
    provider._async_client = httpx.AsyncClient(transport=transport)  # type: ignore[attr-defined]
    chunks = [chunk async for chunk in provider.stream_async(_request())]  # type: ignore[attr-defined]
    assert "".join(chunk.text for chunk in chunks) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "raw", "expected"),
    [
        (
            OpenAIProvider("k", transport=_EMPTY, async_transport=_EMPTY),
            {
                "model": "m",
                "output_text": "openai",
                "usage": {
                    "input_tokens": 2,
                    "output_tokens": 1,
                    "input_tokens_details": {"cached_tokens": 1},
                },
            },
            "openai",
        ),
        (
            AnthropicProvider("k", transport=_EMPTY, async_transport=_EMPTY),
            {
                "model": "m",
                "content": [{"type": "text", "text": "anthropic"}],
                "usage": {
                    "input_tokens": 2,
                    "output_tokens": 1,
                    "cache_read_input_tokens": 1,
                },
            },
            "anthropic",
        ),
        (
            CohereProvider("k", transport=_EMPTY, async_transport=_EMPTY),
            {
                "message": {"content": [{"type": "text", "text": "cohere"}]},
                "usage": {"tokens": {"input_tokens": 2, "output_tokens": 1}},
            },
            "cohere",
        ),
        (
            OllamaProvider(transport=_EMPTY, async_transport=_EMPTY),
            {
                "model": "m",
                "message": {"content": "ollama"},
                "prompt_eval_count": 2,
                "eval_count": 1,
            },
            "ollama",
        ),
    ],
)
async def test_async_provider_complete(
    provider: object,
    raw: dict[str, object],
    expected: str,
) -> None:
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=raw))
    await provider._async_client.aclose()  # type: ignore[attr-defined]
    provider._async_client = httpx.AsyncClient(transport=transport)  # type: ignore[attr-defined]
    response = await provider.complete_async(_request())  # type: ignore[attr-defined]
    assert response.text == expected


def test_provider_parser_errors_and_alternate_shapes() -> None:
    openai = OpenAIProvider("k", transport=_EMPTY, async_transport=_EMPTY)
    with pytest.raises(ProviderError, match="status"):
        openai._response(_request(), {"status": "failed"}, 0)
    assert _extract_output_text({"output": "bad"}) == ""
    assert (
        _extract_output_text(
            {
                "output": [
                    "skip",
                    {"content": "skip"},
                    {"content": ["skip", {"type": "text", "text": "ok"}]},
                ]
            }
        )
        == "ok"
    )

    compatible = OpenAICompatibleProvider(
        name="x",
        api_key="",
        base_url="https://example.test",
        default_model="m",
        transport=_EMPTY,
        async_transport=_EMPTY,
    )
    with pytest.raises(ProviderError, match="no choices"):
        compatible._response(_request(), {}, 0)
    with pytest.raises(ProviderError, match="Invalid choice"):
        compatible._response(_request(), {"choices": ["bad"]}, 0)
    response = compatible._response(
        _request(),
        {
            "choices": [
                {
                    "message": {
                        "content": [
                            {"type": "text", "text": "a"},
                            {"type": "output_text", "text": "b"},
                        ]
                    }
                }
            ]
        },
        0,
    )
    assert response.text == "ab"
    assert _openai_usage(None).total_tokens == 0
    assert (
        _openai_usage(
            {
                "prompt_tokens": 2,
                "completion_tokens": 1,
                "prompt_tokens_details": {"cached_tokens": 1},
            }
        ).cached_tokens
        == 1
    )

    anthropic = AnthropicProvider("k", transport=_EMPTY, async_transport=_EMPTY)
    with pytest.raises(ProviderError, match="no content"):
        anthropic._response(_request(), {}, 0)
    with pytest.raises(ProviderError, match="no candidates"):
        _gemini_text({"promptFeedback": "blocked"})
    with pytest.raises(ProviderError, match="Invalid Gemini candidate"):
        _gemini_text({"candidates": ["bad"]})
    ollama = OllamaProvider(transport=_EMPTY, async_transport=_EMPTY)
    with pytest.raises(ProviderError, match="no message"):
        ollama._response(_request(), {}, 0)


@pytest.mark.asyncio
async def test_custom_provider_async_native_and_fallback_streams() -> None:
    body = b'{"delta":"a"}\ninvalid\n{"delta":"b"}\n'
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            content=body if request.headers.get("x-stream") == "1" else b'{"answer":"ok"}',
        )
    )

    def build(request: ProviderRequest) -> dict[str, str]:
        return {"prompt": request.messages[-1].content}

    def parse(raw: dict[str, object], request: ProviderRequest) -> AIResponse:
        return AIResponse(
            request_id=request.request_id,
            text=str(raw["answer"]),
            provider="custom",
            model=request.model,
            latency_ms=1,
        )

    def stream(line: str, request: ProviderRequest) -> StreamChunk | None:
        if not line.startswith('{"'):
            return None
        return StreamChunk(
            text=line.split('"')[3],
            provider="custom",
            model=request.model,
            request_id=request.request_id,
        )

    native = CustomHTTPProvider(
        name="custom",
        endpoint="https://example.test",
        default_model="m",
        request_builder=build,
        response_parser=parse,
        stream_parser=stream,
        headers={"x-stream": "1"},
        transport=transport,
        async_transport=transport,
    )
    native_chunks = [chunk.text async for chunk in native.stream_async(_request())]
    assert "".join(native_chunks) == "ab"

    fallback = CustomHTTPProvider(
        name="custom",
        endpoint="https://example.test",
        default_model="m",
        request_builder=build,
        response_parser=parse,
        transport=transport,
        async_transport=transport,
    )
    assert "".join(chunk.text for chunk in fallback.stream(_request())) == "ok"
    fallback_chunks = [chunk.text async for chunk in fallback.stream_async(_request())]
    assert "".join(fallback_chunks) == "ok"
