"""Environment-driven Cyra configuration."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Settings(BaseModel):
    """Core settings loaded without a third-party settings dependency."""

    model_config = ConfigDict(validate_assignment=True)

    default_model: str | None = None
    default_provider: str | None = None
    timeout_seconds: float = Field(default=60.0, gt=0.0)
    max_retries: int = Field(default=2, ge=0, le=10)
    data_dir: Path = Path(".cyra")
    telemetry_enabled: bool = True
    log_content: bool = True
    memory_session_id: str = "default"
    max_context_tokens: int = Field(default=24_000, ge=1_000)
    memory_recent_messages: int = Field(default=20, ge=2)
    semantic_cache_threshold: float = Field(default=0.92, ge=0.0, le=1.0)
    daily_budget_usd: float | None = Field(default=None, gt=0.0)
    monthly_budget_usd: float | None = Field(default=None, gt=0.0)

    @field_validator("data_dir", mode="before")
    @classmethod
    def _expand_data_dir(cls, value: object) -> Path:
        return Path(str(value)).expanduser()

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        """Load settings from CYRA_* environment variables."""
        source = env if env is not None else os.environ
        return cls(
            default_model=_optional(source.get("CYRA_DEFAULT_MODEL")),
            default_provider=_optional(source.get("CYRA_DEFAULT_PROVIDER")),
            timeout_seconds=_float(source.get("CYRA_TIMEOUT_SECONDS"), 60.0),
            max_retries=_int(source.get("CYRA_MAX_RETRIES"), 2),
            data_dir=Path(source.get("CYRA_DATA_DIR", ".cyra")),
            telemetry_enabled=_bool(source.get("CYRA_TELEMETRY_ENABLED"), True),
            log_content=_bool(source.get("CYRA_LOG_CONTENT"), True),
            memory_session_id=source.get("CYRA_MEMORY_SESSION_ID", "default"),
            max_context_tokens=_int(source.get("CYRA_MAX_CONTEXT_TOKENS"), 24_000),
            memory_recent_messages=_int(source.get("CYRA_MEMORY_RECENT_MESSAGES"), 20),
            semantic_cache_threshold=_float(
                source.get("CYRA_SEMANTIC_CACHE_THRESHOLD"),
                0.92,
            ),
            daily_budget_usd=_optional_float(source.get("CYRA_DAILY_BUDGET_USD")),
            monthly_budget_usd=_optional_float(source.get("CYRA_MONTHLY_BUDGET_USD")),
        )


def _optional(value: str | None) -> str | None:
    stripped = value.strip() if value else ""
    return stripped or None


def _float(value: str | None, default: float) -> float:
    return float(value) if value else default


def _optional_float(value: str | None) -> float | None:
    return float(value) if value else None


def _int(value: str | None, default: int) -> int:
    return int(value) if value else default


def _bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}
