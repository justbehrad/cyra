"""Shared public data models."""

from __future__ import annotations

import base64
import mimetypes
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

Role = Literal["system", "user", "assistant", "tool"]
Optimize = Literal["balanced", "cost", "quality", "speed", "reasoning"]
MediaKind = Literal["image", "audio", "video"]


class Media(BaseModel):
    """A multimodal input represented by a URL or base64 data."""

    model_config = ConfigDict(frozen=True)

    kind: MediaKind
    mime_type: str
    url: str | None = None
    data: str | None = None
    name: str | None = None

    @classmethod
    def from_path(cls, path: str | Path, *, kind: MediaKind | None = None) -> Media:
        """Load media bytes from a local path and base64-encode them."""
        resolved = Path(path)
        mime_type = mimetypes.guess_type(resolved.name)[0] or "application/octet-stream"
        inferred = kind or _kind_from_mime(mime_type)
        return cls(
            kind=inferred,
            mime_type=mime_type,
            data=base64.b64encode(resolved.read_bytes()).decode("ascii"),
            name=resolved.name,
        )

    @classmethod
    def from_bytes(
        cls,
        data: bytes,
        *,
        kind: MediaKind,
        mime_type: str,
        name: str | None = None,
    ) -> Media:
        """Create a media item from in-memory bytes."""
        return cls(
            kind=kind,
            mime_type=mime_type,
            data=base64.b64encode(data).decode("ascii"),
            name=name,
        )


def _kind_from_mime(mime_type: str) -> MediaKind:
    prefix = mime_type.split("/", 1)[0]
    if prefix in {"image", "audio", "video"}:
        return prefix  # type: ignore[return-value]
    raise ValueError(f"Cannot infer media kind from MIME type {mime_type!r}")


class Message(BaseModel):
    """A provider-neutral chat message."""

    role: Role
    content: str
    media: list[Media] = Field(default_factory=list)


class Usage(BaseModel):
    """Normalized token usage."""

    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        """Return total input and output tokens."""
        return self.input_tokens + self.output_tokens


class ProviderRequest(BaseModel):
    """Normalized request sent to a provider adapter."""

    request_id: str = Field(default_factory=lambda: str(uuid4()))
    model: str
    messages: list[Message]
    temperature: float | None = None
    max_tokens: int | None = None
    top_p: float | None = None
    stop: list[str] | None = None
    response_schema: dict[str, Any] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class AIResponse(BaseModel):
    """Normalized provider response."""

    request_id: str
    text: str
    provider: str
    model: str
    usage: Usage = Field(default_factory=Usage)
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    cache_hit: bool = False
    finish_reason: str | None = None
    raw: dict[str, Any] | None = None


class StreamChunk(BaseModel):
    """A normalized streaming chunk."""

    text: str
    provider: str
    model: str
    request_id: str
    finish_reason: str | None = None


class ModelSpec(BaseModel):
    """Routing and cost metadata for a model."""

    model_config = ConfigDict(frozen=True)

    provider: str
    model: str
    quality: float = Field(ge=0.0, le=1.0)
    speed: float = Field(ge=0.0, le=1.0)
    reasoning: float = Field(ge=0.0, le=1.0)
    input_cost_per_million: float | None = Field(default=None, ge=0.0)
    output_cost_per_million: float | None = Field(default=None, ge=0.0)
    context_window: int = Field(default=128_000, gt=0)
    multimodal: bool = False
    structured_output: bool = True
    pricing_source: str | None = None
    pricing_updated_at: str | None = None

    @property
    def blended_cost(self) -> float:
        """Return a routing cost score; unknown pricing is treated conservatively."""
        if self.input_cost_per_million is None or self.output_cost_per_million is None:
            return 100.0
        return self.input_cost_per_million * 0.75 + self.output_cost_per_million * 0.25


class CostEstimate(BaseModel):
    """Estimated request cost before execution."""

    provider: str
    model: str
    estimated_input_tokens: int
    estimated_output_tokens: int
    estimated_cost_usd: float
    pricing_known: bool


class UsageStats(BaseModel):
    """Aggregated telemetry for a requested period."""

    period: str
    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    average_latency_ms: float = 0.0
    cache_hits: int = 0
    errors: int = 0


class RouteDecision(BaseModel):
    """Router output with ordered fallbacks."""

    optimize: Optimize
    candidates: list[ModelSpec]
    reason: str
