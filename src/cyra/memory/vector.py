"""HTTP vector-memory backends for Chroma, Pinecone, and Qdrant."""

from __future__ import annotations

import asyncio
import hashlib
import math
import re
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from cyra.exceptions import MemoryBackendError
from cyra.memory.base import BaseMemory, MemoryRecord
from cyra.memory.sqlite import SQLiteMemory

EmbeddingFunction = Callable[[str], list[float]]
_TOKEN = re.compile(r"\w+", re.UNICODE)
_ALIASES = {
    "btc": "bitcoin",
    "worth": "price",
    "value": "price",
    "cost": "price",
}
_STOPWORDS = {
    "a",
    "an",
    "current",
    "is",
    "of",
    "the",
    "what",
}


class HashEmbedding:
    """Dependency-free deterministic embedding for local semantic matching.

    It is intentionally simple. Production users can pass any embedding callable
    returning a fixed-size float vector.
    """

    def __init__(self, dimensions: int = 256) -> None:
        if dimensions < 16:
            raise ValueError("dimensions must be at least 16")
        self.dimensions = dimensions

    def __call__(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for raw_token in _TOKEN.findall(text.casefold()):
            if raw_token in _STOPWORDS:
                continue
            token = _ALIASES.get(raw_token, raw_token)
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            value = int.from_bytes(digest, "big")
            index = value % self.dimensions
            sign = 1.0 if value & 1 else -1.0
            vector[index] += sign
        magnitude = math.sqrt(sum(item * item for item in vector))
        return [item / magnitude for item in vector] if magnitude else vector


class _VectorMemory(BaseMemory, ABC):
    def __init__(
        self,
        *,
        embedding: EmbeddingFunction | None,
        metadata_path: str | Path,
        timeout: float,
    ) -> None:
        self.embedding = embedding or HashEmbedding()
        self.metadata = SQLiteMemory(metadata_path)
        self.client = httpx.Client(timeout=timeout)
        self.async_client = httpx.AsyncClient(timeout=timeout)

    def add(self, record: MemoryRecord) -> None:
        vector = self.embedding(record.content)
        self._upsert(record, vector)
        self.metadata.add(record)

    async def add_async(self, record: MemoryRecord) -> None:
        vector = await asyncio.to_thread(self.embedding, record.content)
        await self._upsert_async(record, vector)
        await self.metadata.add_async(record)

    def recent(self, session_id: str, limit: int = 20) -> list[MemoryRecord]:
        return self.metadata.recent(session_id, limit)

    async def recent_async(self, session_id: str, limit: int = 20) -> list[MemoryRecord]:
        return await self.metadata.recent_async(session_id, limit)

    def search(
        self,
        query: str,
        *,
        session_id: str | None = None,
        limit: int = 5,
    ) -> list[MemoryRecord]:
        return self._query(self.embedding(query), session_id=session_id, limit=limit)

    async def search_async(
        self,
        query: str,
        *,
        session_id: str | None = None,
        limit: int = 5,
    ) -> list[MemoryRecord]:
        vector = await asyncio.to_thread(self.embedding, query)
        return await self._query_async(vector, session_id=session_id, limit=limit)

    def get_summary(self, session_id: str) -> str | None:
        return self.metadata.get_summary(session_id)

    async def get_summary_async(self, session_id: str) -> str | None:
        return await self.metadata.get_summary_async(session_id)

    def set_summary(self, session_id: str, summary: str) -> None:
        self.metadata.set_summary(session_id, summary)

    async def set_summary_async(self, session_id: str, summary: str) -> None:
        await self.metadata.set_summary_async(session_id, summary)

    def clear(self, session_id: str | None = None) -> None:
        self._delete(session_id)
        self.metadata.clear(session_id)

    async def clear_async(self, session_id: str | None = None) -> None:
        await self._delete_async(session_id)
        await self.metadata.clear_async(session_id)

    @abstractmethod
    def _upsert(self, record: MemoryRecord, vector: list[float]) -> None: ...

    @abstractmethod
    async def _upsert_async(self, record: MemoryRecord, vector: list[float]) -> None: ...

    @abstractmethod
    def _query(
        self,
        vector: list[float],
        *,
        session_id: str | None,
        limit: int,
    ) -> list[MemoryRecord]: ...

    @abstractmethod
    async def _query_async(
        self,
        vector: list[float],
        *,
        session_id: str | None,
        limit: int,
    ) -> list[MemoryRecord]: ...

    @abstractmethod
    def _delete(self, session_id: str | None) -> None: ...

    @abstractmethod
    async def _delete_async(self, session_id: str | None) -> None: ...


class QdrantMemory(_VectorMemory):
    """Qdrant memory using its HTTP API."""

    def __init__(
        self,
        *,
        url: str = "http://127.0.0.1:6333",
        collection: str = "cyra_memory",
        api_key: str | None = None,
        embedding: EmbeddingFunction | None = None,
        dimensions: int = 256,
        metadata_path: str | Path = ".cyra/qdrant-memory.db",
        timeout: float = 30.0,
    ) -> None:
        chosen_embedding = embedding or HashEmbedding(dimensions)
        super().__init__(
            embedding=chosen_embedding,
            metadata_path=metadata_path,
            timeout=timeout,
        )
        self.url = url.rstrip("/")
        self.collection = collection
        self.headers = {"api-key": api_key} if api_key else {}
        self.dimensions = dimensions
        self._ready = False

    def _ensure(self) -> None:
        if self._ready:
            return
        response = self.client.put(
            f"{self.url}/collections/{self.collection}",
            headers=self.headers,
            json={"vectors": {"size": self.dimensions, "distance": "Cosine"}},
        )
        if response.status_code not in {200, 201, 409}:
            raise MemoryBackendError(f"Qdrant collection error: {response.text[:500]}")
        self._ready = True

    async def _ensure_async(self) -> None:
        if self._ready:
            return
        response = await self.async_client.put(
            f"{self.url}/collections/{self.collection}",
            headers=self.headers,
            json={"vectors": {"size": self.dimensions, "distance": "Cosine"}},
        )
        if response.status_code not in {200, 201, 409}:
            raise MemoryBackendError(f"Qdrant collection error: {response.text[:500]}")
        self._ready = True

    def _upsert(self, record: MemoryRecord, vector: list[float]) -> None:
        self._ensure()
        response = self.client.put(
            f"{self.url}/collections/{self.collection}/points",
            headers=self.headers,
            json={"points": [{"id": record.id, "vector": vector, "payload": _payload(record)}]},
        )
        _check(response, "Qdrant upsert")

    async def _upsert_async(self, record: MemoryRecord, vector: list[float]) -> None:
        await self._ensure_async()
        response = await self.async_client.put(
            f"{self.url}/collections/{self.collection}/points",
            headers=self.headers,
            json={"points": [{"id": record.id, "vector": vector, "payload": _payload(record)}]},
        )
        _check(response, "Qdrant upsert")

    def _query(
        self,
        vector: list[float],
        *,
        session_id: str | None,
        limit: int,
    ) -> list[MemoryRecord]:
        self._ensure()
        response = self.client.post(
            f"{self.url}/collections/{self.collection}/points/query",
            headers=self.headers,
            json=_qdrant_query(vector, session_id, limit),
        )
        _check(response, "Qdrant query")
        return _qdrant_results(response.json())

    async def _query_async(
        self,
        vector: list[float],
        *,
        session_id: str | None,
        limit: int,
    ) -> list[MemoryRecord]:
        await self._ensure_async()
        response = await self.async_client.post(
            f"{self.url}/collections/{self.collection}/points/query",
            headers=self.headers,
            json=_qdrant_query(vector, session_id, limit),
        )
        _check(response, "Qdrant query")
        return _qdrant_results(response.json())

    def _delete(self, session_id: str | None) -> None:
        self._ensure()
        selector: dict[str, Any]
        if session_id:
            selector = {"filter": {"must": [{"key": "session_id", "match": {"value": session_id}}]}}
        else:
            selector = {"filter": {}}
        response = self.client.post(
            f"{self.url}/collections/{self.collection}/points/delete",
            headers=self.headers,
            json=selector,
        )
        _check(response, "Qdrant delete")

    async def _delete_async(self, session_id: str | None) -> None:
        await self._ensure_async()
        selector: dict[str, Any]
        if session_id:
            selector = {"filter": {"must": [{"key": "session_id", "match": {"value": session_id}}]}}
        else:
            selector = {"filter": {}}
        response = await self.async_client.post(
            f"{self.url}/collections/{self.collection}/points/delete",
            headers=self.headers,
            json=selector,
        )
        _check(response, "Qdrant delete")


class PineconeMemory(_VectorMemory):
    """Pinecone memory for an existing serverless index host."""

    def __init__(
        self,
        *,
        host: str,
        api_key: str,
        namespace: str = "cyra",
        embedding: EmbeddingFunction | None = None,
        metadata_path: str | Path = ".cyra/pinecone-memory.db",
        timeout: float = 30.0,
    ) -> None:
        super().__init__(
            embedding=embedding,
            metadata_path=metadata_path,
            timeout=timeout,
        )
        self.host = host.rstrip("/")
        self.namespace = namespace
        self.headers = {"Api-Key": api_key, "Content-Type": "application/json"}

    def _upsert(self, record: MemoryRecord, vector: list[float]) -> None:
        response = self.client.post(
            f"{self.host}/vectors/upsert",
            headers=self.headers,
            json={
                "namespace": self.namespace,
                "vectors": [{"id": record.id, "values": vector, "metadata": _payload(record)}],
            },
        )
        _check(response, "Pinecone upsert")

    async def _upsert_async(self, record: MemoryRecord, vector: list[float]) -> None:
        response = await self.async_client.post(
            f"{self.host}/vectors/upsert",
            headers=self.headers,
            json={
                "namespace": self.namespace,
                "vectors": [{"id": record.id, "values": vector, "metadata": _payload(record)}],
            },
        )
        _check(response, "Pinecone upsert")

    def _query(
        self,
        vector: list[float],
        *,
        session_id: str | None,
        limit: int,
    ) -> list[MemoryRecord]:
        response = self.client.post(
            f"{self.host}/query",
            headers=self.headers,
            json=_pinecone_query(vector, self.namespace, session_id, limit),
        )
        _check(response, "Pinecone query")
        return _pinecone_results(response.json())

    async def _query_async(
        self,
        vector: list[float],
        *,
        session_id: str | None,
        limit: int,
    ) -> list[MemoryRecord]:
        response = await self.async_client.post(
            f"{self.host}/query",
            headers=self.headers,
            json=_pinecone_query(vector, self.namespace, session_id, limit),
        )
        _check(response, "Pinecone query")
        return _pinecone_results(response.json())

    def _delete(self, session_id: str | None) -> None:
        payload: dict[str, Any] = {"namespace": self.namespace}
        if session_id:
            payload["filter"] = {"session_id": {"$eq": session_id}}
        else:
            payload["deleteAll"] = True
        response = self.client.post(
            f"{self.host}/vectors/delete",
            headers=self.headers,
            json=payload,
        )
        _check(response, "Pinecone delete")

    async def _delete_async(self, session_id: str | None) -> None:
        payload: dict[str, Any] = {"namespace": self.namespace}
        if session_id:
            payload["filter"] = {"session_id": {"$eq": session_id}}
        else:
            payload["deleteAll"] = True
        response = await self.async_client.post(
            f"{self.host}/vectors/delete",
            headers=self.headers,
            json=payload,
        )
        _check(response, "Pinecone delete")


class ChromaMemory(_VectorMemory):
    """Chroma memory for an existing collection ID."""

    def __init__(
        self,
        *,
        collection_id: str,
        url: str = "http://127.0.0.1:8000",
        tenant: str = "default_tenant",
        database: str = "default_database",
        token: str | None = None,
        embedding: EmbeddingFunction | None = None,
        metadata_path: str | Path = ".cyra/chroma-memory.db",
        timeout: float = 30.0,
    ) -> None:
        super().__init__(
            embedding=embedding,
            metadata_path=metadata_path,
            timeout=timeout,
        )
        self.collection_id = collection_id
        self.base = (
            f"{url.rstrip('/')}/api/v2/tenants/{tenant}/databases/{database}"
            f"/collections/{collection_id}"
        )
        self.headers = {"Authorization": f"Bearer {token}"} if token else {}

    def _upsert(self, record: MemoryRecord, vector: list[float]) -> None:
        response = self.client.post(
            f"{self.base}/upsert",
            headers=self.headers,
            json={
                "ids": [record.id],
                "embeddings": [vector],
                "documents": [record.content],
                "metadatas": [_payload(record)],
            },
        )
        _check(response, "Chroma upsert")

    async def _upsert_async(self, record: MemoryRecord, vector: list[float]) -> None:
        response = await self.async_client.post(
            f"{self.base}/upsert",
            headers=self.headers,
            json={
                "ids": [record.id],
                "embeddings": [vector],
                "documents": [record.content],
                "metadatas": [_payload(record)],
            },
        )
        _check(response, "Chroma upsert")

    def _query(
        self,
        vector: list[float],
        *,
        session_id: str | None,
        limit: int,
    ) -> list[MemoryRecord]:
        response = self.client.post(
            f"{self.base}/query",
            headers=self.headers,
            json=_chroma_query(vector, session_id, limit),
        )
        _check(response, "Chroma query")
        return _chroma_results(response.json())

    async def _query_async(
        self,
        vector: list[float],
        *,
        session_id: str | None,
        limit: int,
    ) -> list[MemoryRecord]:
        response = await self.async_client.post(
            f"{self.base}/query",
            headers=self.headers,
            json=_chroma_query(vector, session_id, limit),
        )
        _check(response, "Chroma query")
        return _chroma_results(response.json())

    def _delete(self, session_id: str | None) -> None:
        payload = {"where": {"session_id": session_id}} if session_id else {}
        response = self.client.post(f"{self.base}/delete", headers=self.headers, json=payload)
        _check(response, "Chroma delete")

    async def _delete_async(self, session_id: str | None) -> None:
        payload = {"where": {"session_id": session_id}} if session_id else {}
        response = await self.async_client.post(
            f"{self.base}/delete",
            headers=self.headers,
            json=payload,
        )
        _check(response, "Chroma delete")


def _payload(record: MemoryRecord) -> dict[str, str]:
    return {
        **record.metadata,
        "id": record.id,
        "session_id": record.session_id,
        "role": record.role,
        "content": record.content,
        "created_at": record.created_at.isoformat(),
    }


def _record(payload: object, score: float | None = None) -> MemoryRecord:
    if not isinstance(payload, dict):
        raise MemoryBackendError("Vector backend returned invalid metadata")
    return MemoryRecord(
        id=str(payload["id"]),
        session_id=str(payload["session_id"]),
        role=str(payload["role"]),
        content=str(payload["content"]),
        created_at=str(payload["created_at"]),
        metadata={
            str(key): str(value)
            for key, value in payload.items()
            if key not in {"id", "session_id", "role", "content", "created_at"}
        },
        score=score,
    )


def _check(response: httpx.Response, operation: str) -> None:
    if not response.is_success:
        raise MemoryBackendError(
            f"{operation} failed with HTTP {response.status_code}: {response.text[:500]}"
        )


def _qdrant_query(
    vector: list[float],
    session_id: str | None,
    limit: int,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"query": vector, "limit": limit, "with_payload": True}
    if session_id:
        payload["filter"] = {"must": [{"key": "session_id", "match": {"value": session_id}}]}
    return payload


def _qdrant_results(raw: object) -> list[MemoryRecord]:
    if not isinstance(raw, dict):
        return []
    result = raw.get("result", {})
    points = result.get("points", []) if isinstance(result, dict) else result
    if not isinstance(points, list):
        return []
    return [
        _record(item.get("payload"), float(item.get("score", 0.0)))
        for item in points
        if isinstance(item, dict)
    ]


def _pinecone_query(
    vector: list[float],
    namespace: str,
    session_id: str | None,
    limit: int,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "namespace": namespace,
        "vector": vector,
        "topK": limit,
        "includeMetadata": True,
    }
    if session_id:
        payload["filter"] = {"session_id": {"$eq": session_id}}
    return payload


def _pinecone_results(raw: object) -> list[MemoryRecord]:
    matches = raw.get("matches", []) if isinstance(raw, dict) else []
    if not isinstance(matches, list):
        return []
    return [
        _record(item.get("metadata"), float(item.get("score", 0.0)))
        for item in matches
        if isinstance(item, dict)
    ]


def _chroma_query(
    vector: list[float],
    session_id: str | None,
    limit: int,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "query_embeddings": [vector],
        "n_results": limit,
        "include": ["metadatas", "distances"],
    }
    if session_id:
        payload["where"] = {"session_id": session_id}
    return payload


def _chroma_results(raw: object) -> list[MemoryRecord]:
    if not isinstance(raw, dict):
        return []
    metadatas = raw.get("metadatas", [[]])
    distances = raw.get("distances", [[]])
    if not isinstance(metadatas, list) or not metadatas:
        return []
    first_meta = metadatas[0] if isinstance(metadatas[0], list) else []
    first_dist = (
        distances[0]
        if isinstance(distances, list) and distances and isinstance(distances[0], list)
        else []
    )
    return [
        _record(meta, 1.0 - float(first_dist[index]) if index < len(first_dist) else None)
        for index, meta in enumerate(first_meta)
    ]
