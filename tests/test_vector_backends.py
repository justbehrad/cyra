from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from cyra.memory import ChromaMemory, MemoryRecord, PineconeMemory, QdrantMemory


def _record() -> MemoryRecord:
    return MemoryRecord(session_id="s", role="user", content="Bitcoin price")


def test_qdrant_memory_http(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_proxies(monkeypatch)
    record = _record()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/points/query"):
            return httpx.Response(
                200,
                json={
                    "result": {
                        "points": [
                            {
                                "score": 0.99,
                                "payload": {
                                    "id": record.id,
                                    "session_id": "s",
                                    "role": "user",
                                    "content": "Bitcoin price",
                                    "created_at": record.created_at.isoformat(),
                                },
                            }
                        ]
                    }
                },
            )
        return httpx.Response(200, json={"status": "ok"})

    transport = httpx.MockTransport(handler)
    memory = QdrantMemory(metadata_path=tmp_path / "qdrant.db")
    memory.client.close()
    memory.client = httpx.Client(transport=transport)
    memory.add(record)
    assert memory.search("BTC value")[0].score == 0.99
    memory.clear("s")


@pytest.mark.asyncio
async def test_qdrant_memory_async(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_proxies(monkeypatch)
    record = _record()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/points/query"):
            return httpx.Response(
                200,
                json={
                    "result": {
                        "points": [
                            {
                                "score": 1,
                                "payload": {
                                    "id": record.id,
                                    "session_id": "s",
                                    "role": "user",
                                    "content": record.content,
                                    "created_at": record.created_at.isoformat(),
                                },
                            }
                        ]
                    }
                },
            )
        return httpx.Response(200, json={})

    memory = QdrantMemory(metadata_path=tmp_path / "qdrant-async.db")
    await memory.async_client.aclose()
    memory.async_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    await memory.add_async(record)
    assert (await memory.search_async("Bitcoin"))[0].content == "Bitcoin price"
    await memory.clear_async("s")


def test_pinecone_memory_http(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_proxies(monkeypatch)
    record = _record()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/query":
            return httpx.Response(
                200,
                json={
                    "matches": [
                        {
                            "score": 0.95,
                            "metadata": {
                                "id": record.id,
                                "session_id": "s",
                                "role": "user",
                                "content": record.content,
                                "created_at": record.created_at.isoformat(),
                            },
                        }
                    ]
                },
            )
        return httpx.Response(200, json={})

    memory = PineconeMemory(
        host="https://index.test",
        api_key="k",
        metadata_path=tmp_path / "pinecone.db",
    )
    memory.client.close()
    memory.client = httpx.Client(transport=httpx.MockTransport(handler))
    memory.add(record)
    assert memory.search("Bitcoin")[0].content == record.content
    memory.clear()


def test_chroma_memory_http(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_proxies(monkeypatch)
    record = _record()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/query"):
            return httpx.Response(
                200,
                json={
                    "metadatas": [
                        [
                            {
                                "id": record.id,
                                "session_id": "s",
                                "role": "user",
                                "content": record.content,
                                "created_at": record.created_at.isoformat(),
                            }
                        ]
                    ],
                    "distances": [[0.1]],
                },
            )
        return httpx.Response(200, json={})

    memory = ChromaMemory(
        collection_id="collection",
        metadata_path=tmp_path / "chroma.db",
    )
    memory.client.close()
    memory.client = httpx.Client(transport=httpx.MockTransport(handler))
    memory.add(record)
    result = memory.search("price")[0]
    assert result.score == pytest.approx(0.9)
    memory.clear("s")


def _clear_proxies(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "ALL_PROXY",
        "HTTPS_PROXY",
        "HTTP_PROXY",
        "all_proxy",
        "https_proxy",
        "http_proxy",
    ):
        monkeypatch.delenv(name, raising=False)
