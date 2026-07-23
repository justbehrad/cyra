"""High-level universal AI interface."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, AbstractContextManager
from typing import Any, Literal, TypeVar, overload
from uuid import uuid4

from pydantic import BaseModel, ValidationError

from cyra.cache import BaseCache, InMemoryCache
from cyra.cache.base import make_entry, request_cache_key
from cyra.catalog import ModelCatalog
from cyra.config import Settings
from cyra.cost import (
    calculate_cost,
    enforce_budget,
    estimate_cost,
    estimate_tokens,
    near_budget,
    savings_suggestion,
)
from cyra.exceptions import (
    AllProvidersFailedError,
    ProviderError,
    StructuredOutputError,
)
from cyra.guardrails import SafetyGuard
from cyra.memory import BaseMemory, InMemoryMemory, MemoryRecord
from cyra.observability import (
    BaseTelemetry,
    InMemoryTelemetry,
    RequestEvent,
    SQLiteTelemetry,
)
from cyra.providers import BaseProvider, ProviderRegistry
from cyra.routing import Router
from cyra.types import (
    AIResponse,
    CostEstimate,
    Media,
    Message,
    ModelSpec,
    Optimize,
    ProviderRequest,
    Usage,
    UsageStats,
)

StructuredT = TypeVar("StructuredT", bound=BaseModel)


class AI(AbstractContextManager["AI"], AbstractAsyncContextManager["AI"]):
    """Universal interface for providers, routing, memory, cache, and safety."""

    def __init__(
        self,
        *,
        providers: ProviderRegistry | Mapping[str, BaseProvider] | None = None,
        settings: Settings | None = None,
        catalog: ModelCatalog | None = None,
        memory: BaseMemory | None = None,
        cache: BaseCache | None = None,
        guard: SafetyGuard | None = None,
        telemetry: BaseTelemetry | None = None,
        system_prompt: str | None = None,
    ) -> None:
        self.settings = settings or Settings.from_env()
        if providers is None:
            self.providers = ProviderRegistry.from_env(self.settings)
        elif isinstance(providers, ProviderRegistry):
            self.providers = providers
        else:
            self.providers = ProviderRegistry(providers)
        self.catalog = catalog or ModelCatalog()
        self.router = Router(self.providers, self.catalog)
        self.memory = memory or InMemoryMemory()
        self.cache = cache if cache is not None else InMemoryCache()
        self.guardrail = guard or SafetyGuard()
        self.system_prompt = system_prompt
        if telemetry is not None:
            self.telemetry = telemetry
        elif self.settings.telemetry_enabled:
            self.telemetry = SQLiteTelemetry(self.settings.data_dir / "telemetry.db")
        else:
            self.telemetry = InMemoryTelemetry()

    @property
    def budget_daily(self) -> float | None:
        """Configured daily budget in USD."""
        return self.settings.daily_budget_usd

    @budget_daily.setter
    def budget_daily(self, value: float | None) -> None:
        self.settings.daily_budget_usd = value

    @property
    def budget_monthly(self) -> float | None:
        """Configured monthly budget in USD."""
        return self.settings.monthly_budget_usd

    @budget_monthly.setter
    def budget_monthly(self, value: float | None) -> None:
        self.settings.monthly_budget_usd = value

    @overload
    def ask(
        self,
        prompt: str,
        *,
        model: str | None = None,
        provider: str | None = None,
        optimize: Optimize = "balanced",
        media: Sequence[Media] | None = None,
        guard: bool = False,
        use_cache: bool = True,
        semantic_cache: bool = True,
        session_id: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        top_p: float | None = None,
        stop: list[str] | None = None,
        metadata: Mapping[str, str] | None = None,
        return_response: Literal[False] = False,
        _response_schema: dict[str, Any] | None = None,
    ) -> str: ...

    @overload
    def ask(
        self,
        prompt: str,
        *,
        model: str | None = None,
        provider: str | None = None,
        optimize: Optimize = "balanced",
        media: Sequence[Media] | None = None,
        guard: bool = False,
        use_cache: bool = True,
        semantic_cache: bool = True,
        session_id: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        top_p: float | None = None,
        stop: list[str] | None = None,
        metadata: Mapping[str, str] | None = None,
        return_response: Literal[True],
        _response_schema: dict[str, Any] | None = None,
    ) -> AIResponse: ...

    def ask(
        self,
        prompt: str,
        *,
        model: str | None = None,
        provider: str | None = None,
        optimize: Optimize = "balanced",
        media: Sequence[Media] | None = None,
        guard: bool = False,
        use_cache: bool = True,
        semantic_cache: bool = True,
        session_id: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        top_p: float | None = None,
        stop: list[str] | None = None,
        metadata: Mapping[str, str] | None = None,
        return_response: bool = False,
        _response_schema: dict[str, Any] | None = None,
    ) -> str | AIResponse:
        """Ask any configured model using a synchronous API."""
        response = self._ask_response(
            prompt,
            model=model,
            provider=provider,
            optimize=optimize,
            media=media,
            guard=guard,
            use_cache=use_cache,
            semantic_cache=semantic_cache,
            session_id=session_id,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            stop=stop,
            metadata=metadata,
            response_schema=_response_schema,
        )
        return response if return_response else response.text

    @overload
    async def ask_async(
        self,
        prompt: str,
        *,
        model: str | None = None,
        provider: str | None = None,
        optimize: Optimize = "balanced",
        media: Sequence[Media] | None = None,
        guard: bool = False,
        use_cache: bool = True,
        semantic_cache: bool = True,
        session_id: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        top_p: float | None = None,
        stop: list[str] | None = None,
        metadata: Mapping[str, str] | None = None,
        return_response: Literal[False] = False,
        _response_schema: dict[str, Any] | None = None,
    ) -> str: ...

    @overload
    async def ask_async(
        self,
        prompt: str,
        *,
        model: str | None = None,
        provider: str | None = None,
        optimize: Optimize = "balanced",
        media: Sequence[Media] | None = None,
        guard: bool = False,
        use_cache: bool = True,
        semantic_cache: bool = True,
        session_id: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        top_p: float | None = None,
        stop: list[str] | None = None,
        metadata: Mapping[str, str] | None = None,
        return_response: Literal[True],
        _response_schema: dict[str, Any] | None = None,
    ) -> AIResponse: ...

    async def ask_async(
        self,
        prompt: str,
        *,
        model: str | None = None,
        provider: str | None = None,
        optimize: Optimize = "balanced",
        media: Sequence[Media] | None = None,
        guard: bool = False,
        use_cache: bool = True,
        semantic_cache: bool = True,
        session_id: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        top_p: float | None = None,
        stop: list[str] | None = None,
        metadata: Mapping[str, str] | None = None,
        return_response: bool = False,
        _response_schema: dict[str, Any] | None = None,
    ) -> str | AIResponse:
        """Ask any configured model using an asynchronous API."""
        response = await self._ask_response_async(
            prompt,
            model=model,
            provider=provider,
            optimize=optimize,
            media=media,
            guard=guard,
            use_cache=use_cache,
            semantic_cache=semantic_cache,
            session_id=session_id,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            stop=stop,
            metadata=metadata,
            response_schema=_response_schema,
        )
        return response if return_response else response.text

    def stream(
        self,
        prompt: str,
        *,
        model: str | None = None,
        provider: str | None = None,
        optimize: Optimize = "balanced",
        media: Sequence[Media] | None = None,
        guard: bool = False,
        use_cache: bool = True,
        semantic_cache: bool = True,
        session_id: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        metadata: Mapping[str, str] | None = None,
    ) -> Iterator[str]:
        """Stream text chunks with pre-stream fallback."""
        prepared = self._prepare(
            prompt,
            model=model,
            provider=provider,
            optimize=optimize,
            media=media,
            guard=guard,
            session_id=session_id,
            needs_structured=False,
        )
        clean_prompt, messages, session, decision = prepared
        cached = self._cache_lookup(
            messages,
            clean_prompt,
            decision.candidates[0],
            use_cache=use_cache,
            semantic=semantic_cache,
        )
        if cached is not None:
            self._remember(session, clean_prompt, cached.text)
            self._record_cache_hit(cached, clean_prompt, metadata)
            yield cached.text
            return
        failures: list[ProviderError] = []
        for spec in decision.candidates:
            request = ProviderRequest(
                model=spec.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                metadata=dict(metadata or {}),
            )
            adapter = self.providers.get(spec.provider)
            started = time.perf_counter()
            chunks: list[str] = []
            emitted = False
            try:
                for chunk in adapter.stream(request):
                    if chunk.text:
                        emitted = True
                        chunks.append(chunk.text)
                        yield chunk.text
                text = "".join(chunks)
                response = self._finish_stream(
                    request,
                    spec,
                    text,
                    started,
                    clean_prompt,
                    messages,
                    session,
                    metadata,
                    use_cache,
                )
                self.router.mark_success(spec, response.latency_ms)
                return
            except ProviderError as exc:
                self.router.mark_failure(spec)
                failures.append(exc)
                self._record_error(request, spec, clean_prompt, exc, started, metadata)
                if emitted:
                    raise
        raise AllProvidersFailedError(failures)

    async def stream_async(
        self,
        prompt: str,
        *,
        model: str | None = None,
        provider: str | None = None,
        optimize: Optimize = "balanced",
        media: Sequence[Media] | None = None,
        guard: bool = False,
        use_cache: bool = True,
        semantic_cache: bool = True,
        session_id: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        metadata: Mapping[str, str] | None = None,
    ) -> AsyncIterator[str]:
        """Asynchronously stream text chunks with pre-stream fallback."""
        clean_prompt, messages, session, decision = await self._prepare_async(
            prompt,
            model=model,
            provider=provider,
            optimize=optimize,
            media=media,
            guard=guard,
            session_id=session_id,
            needs_structured=False,
        )
        cached = await self._cache_lookup_async(
            messages,
            clean_prompt,
            decision.candidates[0],
            use_cache=use_cache,
            semantic=semantic_cache,
        )
        if cached is not None:
            await self._remember_async(session, clean_prompt, cached.text)
            await self._record_cache_hit_async(cached, clean_prompt, metadata)
            yield cached.text
            return
        failures: list[ProviderError] = []
        for spec in decision.candidates:
            request = ProviderRequest(
                model=spec.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                metadata=dict(metadata or {}),
            )
            adapter = self.providers.get(spec.provider)
            started = time.perf_counter()
            chunks: list[str] = []
            emitted = False
            try:
                async for chunk in adapter.stream_async(request):
                    if chunk.text:
                        emitted = True
                        chunks.append(chunk.text)
                        yield chunk.text
                text = "".join(chunks)
                response = await self._finish_stream_async(
                    request,
                    spec,
                    text,
                    started,
                    clean_prompt,
                    messages,
                    session,
                    metadata,
                    use_cache,
                )
                self.router.mark_success(spec, response.latency_ms)
                return
            except ProviderError as exc:
                self.router.mark_failure(spec)
                failures.append(exc)
                await self._record_error_async(
                    request,
                    spec,
                    clean_prompt,
                    exc,
                    started,
                    metadata,
                )
                if emitted:
                    raise
        raise AllProvidersFailedError(failures)

    def generate(
        self,
        schema: type[StructuredT],
        *,
        prompt: str,
        retries: int = 2,
        **kwargs: Any,
    ) -> StructuredT:
        """Generate and validate a Pydantic model, retrying malformed output."""
        current_prompt = _structured_prompt(prompt, schema)
        errors: list[str] = []
        for _attempt in range(retries + 1):
            options = dict(kwargs)
            options["use_cache"] = False
            text = self.ask(
                current_prompt,
                _response_schema=schema.model_json_schema(),
                **options,
            )
            try:
                return schema.model_validate_json(_extract_json(text))
            except (ValidationError, ValueError, json.JSONDecodeError) as exc:
                errors.append(str(exc))
                current_prompt = (
                    f"{current_prompt}\n\nThe previous output failed validation: {exc}. "
                    "Return only a corrected JSON object."
                )
        raise StructuredOutputError(
            f"Could not produce valid {schema.__name__} after {retries + 1} attempts: {errors[-1]}"
        )

    async def generate_async(
        self,
        schema: type[StructuredT],
        *,
        prompt: str,
        retries: int = 2,
        **kwargs: Any,
    ) -> StructuredT:
        """Asynchronously generate and validate a Pydantic model."""
        current_prompt = _structured_prompt(prompt, schema)
        errors: list[str] = []
        for _attempt in range(retries + 1):
            options = dict(kwargs)
            options["use_cache"] = False
            text = await self.ask_async(
                current_prompt,
                _response_schema=schema.model_json_schema(),
                **options,
            )
            try:
                return schema.model_validate_json(_extract_json(text))
            except (ValidationError, ValueError, json.JSONDecodeError) as exc:
                errors.append(str(exc))
                current_prompt = (
                    f"{current_prompt}\n\nThe previous output failed validation: {exc}. "
                    "Return only a corrected JSON object."
                )
        raise StructuredOutputError(
            f"Could not produce valid {schema.__name__} after {retries + 1} attempts: {errors[-1]}"
        )

    def cost(
        self,
        prompt: str,
        *,
        model: str | None = None,
        provider: str | None = None,
        optimize: Optimize = "balanced",
        estimated_output_tokens: int = 512,
    ) -> CostEstimate:
        """Estimate cost before making a provider request."""
        optimize = self._budget_optimize(optimize)
        decision = self.router.route(optimize=optimize, provider=provider, model=model)
        return estimate_cost(
            decision.candidates[0],
            prompt,
            estimated_output_tokens=estimated_output_tokens,
        )

    @overload
    def stats(self, period: None = None) -> dict[str, UsageStats]: ...

    @overload
    def stats(
        self,
        period: Literal["today", "month", "all"],
    ) -> UsageStats: ...

    def stats(
        self,
        period: Literal["today", "month", "all"] | None = None,
    ) -> UsageStats | dict[str, UsageStats]:
        """Return one period or today's and this month's usage."""
        if period is not None:
            return self.telemetry.stats(period)
        return {
            "today": self.telemetry.stats("today"),
            "month": self.telemetry.stats("month"),
        }

    @overload
    async def stats_async(self, period: None = None) -> dict[str, UsageStats]: ...

    @overload
    async def stats_async(
        self,
        period: Literal["today", "month", "all"],
    ) -> UsageStats: ...

    async def stats_async(
        self,
        period: Literal["today", "month", "all"] | None = None,
    ) -> UsageStats | dict[str, UsageStats]:
        """Return usage asynchronously."""
        if period is not None:
            return await self.telemetry.stats_async(period)
        return {
            "today": await self.telemetry.stats_async("today"),
            "month": await self.telemetry.stats_async("month"),
        }

    def savings(self, *, provider: str, model: str) -> str | None:
        """Suggest a materially cheaper model with a similar routing score."""
        current = self.catalog.get(provider, model)
        return savings_suggestion(current, self.catalog.for_providers(self.providers.names()))

    def models(self) -> list[ModelSpec]:
        """List catalog models for configured providers."""
        return self.catalog.for_providers(self.providers.names())

    def close(self) -> None:
        """Close provider HTTP clients."""
        self.providers.close()

    async def close_async(self) -> None:
        """Close provider HTTP clients asynchronously."""
        await self.providers.close_async()

    def __enter__(self) -> AI:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    async def __aenter__(self) -> AI:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.close_async()

    def _ask_response(
        self,
        prompt: str,
        **options: Any,
    ) -> AIResponse:
        clean_prompt, messages, session, decision = self._prepare(
            prompt,
            model=options["model"],
            provider=options["provider"],
            optimize=options["optimize"],
            media=options["media"],
            guard=options["guard"],
            session_id=options["session_id"],
            needs_structured=options["response_schema"] is not None,
        )
        cached = self._cache_lookup(
            messages,
            clean_prompt,
            decision.candidates[0],
            use_cache=options["use_cache"],
            semantic=options["semantic_cache"],
        )
        if cached is not None:
            self._remember(session, clean_prompt, cached.text)
            self._record_cache_hit(cached, clean_prompt, options["metadata"])
            return cached
        failures: list[ProviderError] = []
        for spec in decision.candidates:
            request = ProviderRequest(
                model=spec.model,
                messages=messages,
                temperature=options["temperature"],
                max_tokens=options["max_tokens"],
                top_p=options["top_p"],
                stop=options["stop"],
                response_schema=options["response_schema"],
                metadata=dict(options["metadata"] or {}),
            )
            started = time.perf_counter()
            try:
                response = self.providers.get(spec.provider).complete(request)
                return self._handle_success(
                    response,
                    request,
                    spec,
                    clean_prompt,
                    messages,
                    session,
                    options["metadata"],
                    options["use_cache"],
                )
            except ProviderError as exc:
                self.router.mark_failure(spec)
                failures.append(exc)
                self._record_error(
                    request,
                    spec,
                    clean_prompt,
                    exc,
                    started,
                    options["metadata"],
                )
        raise AllProvidersFailedError(failures)

    async def _ask_response_async(self, prompt: str, **options: Any) -> AIResponse:
        clean_prompt, messages, session, decision = await self._prepare_async(
            prompt,
            model=options["model"],
            provider=options["provider"],
            optimize=options["optimize"],
            media=options["media"],
            guard=options["guard"],
            session_id=options["session_id"],
            needs_structured=options["response_schema"] is not None,
        )
        cached = await self._cache_lookup_async(
            messages,
            clean_prompt,
            decision.candidates[0],
            use_cache=options["use_cache"],
            semantic=options["semantic_cache"],
        )
        if cached is not None:
            await self._remember_async(session, clean_prompt, cached.text)
            await self._record_cache_hit_async(cached, clean_prompt, options["metadata"])
            return cached
        failures: list[ProviderError] = []
        for spec in decision.candidates:
            request = ProviderRequest(
                model=spec.model,
                messages=messages,
                temperature=options["temperature"],
                max_tokens=options["max_tokens"],
                top_p=options["top_p"],
                stop=options["stop"],
                response_schema=options["response_schema"],
                metadata=dict(options["metadata"] or {}),
            )
            started = time.perf_counter()
            try:
                response = await self.providers.get(spec.provider).complete_async(request)
                return await self._handle_success_async(
                    response,
                    request,
                    spec,
                    clean_prompt,
                    messages,
                    session,
                    options["metadata"],
                    options["use_cache"],
                )
            except ProviderError as exc:
                self.router.mark_failure(spec)
                failures.append(exc)
                await self._record_error_async(
                    request,
                    spec,
                    clean_prompt,
                    exc,
                    started,
                    options["metadata"],
                )
        raise AllProvidersFailedError(failures)

    def _prepare(
        self,
        prompt: str,
        *,
        model: str | None,
        provider: str | None,
        optimize: Optimize,
        media: Sequence[Media] | None,
        guard: bool,
        session_id: str | None,
        needs_structured: bool,
    ) -> tuple[str, list[Message], str, Any]:
        if not prompt.strip():
            raise ValueError("prompt must not be empty")
        clean = self.guardrail.inspect(prompt).text if guard else prompt
        session = session_id or self.settings.memory_session_id
        optimize = self._budget_optimize(optimize)
        decision = self.router.route(
            optimize=optimize,
            provider=provider or self.settings.default_provider,
            model=model or self.settings.default_model,
            needs_multimodal=bool(media),
            needs_structured=needs_structured,
        )
        self._enforce_budget(clean, decision.candidates[0])
        messages = self._messages(clean, session, list(media or []))
        return clean, messages, session, decision

    async def _prepare_async(
        self,
        prompt: str,
        *,
        model: str | None,
        provider: str | None,
        optimize: Optimize,
        media: Sequence[Media] | None,
        guard: bool,
        session_id: str | None,
        needs_structured: bool,
    ) -> tuple[str, list[Message], str, Any]:
        if not prompt.strip():
            raise ValueError("prompt must not be empty")
        clean = self.guardrail.inspect(prompt).text if guard else prompt
        session = session_id or self.settings.memory_session_id
        optimize = await self._budget_optimize_async(optimize)
        decision = self.router.route(
            optimize=optimize,
            provider=provider or self.settings.default_provider,
            model=model or self.settings.default_model,
            needs_multimodal=bool(media),
            needs_structured=needs_structured,
        )
        await self._enforce_budget_async(clean, decision.candidates[0])
        messages = await self._messages_async(clean, session, list(media or []))
        return clean, messages, session, decision

    def _messages(self, prompt: str, session: str, media: list[Media]) -> list[Message]:
        messages: list[Message] = []
        if self.system_prompt:
            messages.append(Message(role="system", content=self.system_prompt))
        summary = self.memory.get_summary(session)
        if summary:
            messages.append(Message(role="system", content=f"Conversation summary:\n{summary}"))
        recent = self.memory.recent(session, self.settings.memory_recent_messages)
        relevant = self.memory.search(prompt, session_id=session, limit=5)
        recent_ids = {item.id for item in recent}
        recalled = [item for item in relevant if item.id not in recent_ids]
        if recalled:
            context = "\n".join(f"{item.role}: {item.content}" for item in recalled)
            messages.append(Message(role="system", content=f"Relevant memory:\n{context}"))
        messages.extend(Message(role=item.role, content=item.content) for item in recent)
        messages.append(Message(role="user", content=prompt, media=media))
        return messages

    async def _messages_async(
        self,
        prompt: str,
        session: str,
        media: list[Media],
    ) -> list[Message]:
        messages: list[Message] = []
        if self.system_prompt:
            messages.append(Message(role="system", content=self.system_prompt))
        summary = await self.memory.get_summary_async(session)
        if summary:
            messages.append(Message(role="system", content=f"Conversation summary:\n{summary}"))
        recent = await self.memory.recent_async(
            session,
            self.settings.memory_recent_messages,
        )
        relevant = await self.memory.search_async(prompt, session_id=session, limit=5)
        recent_ids = {item.id for item in recent}
        recalled = [item for item in relevant if item.id not in recent_ids]
        if recalled:
            context = "\n".join(f"{item.role}: {item.content}" for item in recalled)
            messages.append(Message(role="system", content=f"Relevant memory:\n{context}"))
        messages.extend(Message(role=item.role, content=item.content) for item in recent)
        messages.append(Message(role="user", content=prompt, media=media))
        return messages

    def _cache_lookup(
        self,
        messages: list[Message],
        prompt: str,
        spec: ModelSpec,
        *,
        use_cache: bool,
        semantic: bool,
    ) -> AIResponse | None:
        if not use_cache or self.cache is None:
            return None
        key = request_cache_key(messages, spec.provider, spec.model)
        entry = self.cache.get(key)
        if entry is None and semantic:
            entry = self.cache.find_similar(
                prompt,
                threshold=self.settings.semantic_cache_threshold,
            )
        if (
            entry is None
            or entry.response.provider != spec.provider
            or entry.response.model != spec.model
        ):
            return None
        return entry.response.model_copy(update={"cache_hit": True, "request_id": str(uuid4())})

    async def _cache_lookup_async(
        self,
        messages: list[Message],
        prompt: str,
        spec: ModelSpec,
        *,
        use_cache: bool,
        semantic: bool,
    ) -> AIResponse | None:
        if not use_cache or self.cache is None:
            return None
        key = request_cache_key(messages, spec.provider, spec.model)
        entry = await self.cache.get_async(key)
        if entry is None and semantic:
            entry = await self.cache.find_similar_async(
                prompt,
                threshold=self.settings.semantic_cache_threshold,
            )
        if (
            entry is None
            or entry.response.provider != spec.provider
            or entry.response.model != spec.model
        ):
            return None
        return entry.response.model_copy(update={"cache_hit": True, "request_id": str(uuid4())})

    def _handle_success(
        self,
        response: AIResponse,
        request: ProviderRequest,
        spec: ModelSpec,
        prompt: str,
        messages: list[Message],
        session: str,
        metadata: Mapping[str, str] | None,
        use_cache: bool,
    ) -> AIResponse:
        response.cost_usd = calculate_cost(spec, response.usage)
        self.router.mark_success(spec, response.latency_ms)
        self._remember(session, prompt, response.text)
        self._record_success(response, prompt, metadata)
        if use_cache and self.cache is not None:
            key = request_cache_key(messages, spec.provider, spec.model)
            self.cache.set(make_entry(key, prompt, response, ttl=self.cache.ttl))
        self._maybe_summarize(session)
        return response

    async def _handle_success_async(
        self,
        response: AIResponse,
        request: ProviderRequest,
        spec: ModelSpec,
        prompt: str,
        messages: list[Message],
        session: str,
        metadata: Mapping[str, str] | None,
        use_cache: bool,
    ) -> AIResponse:
        del request
        response.cost_usd = calculate_cost(spec, response.usage)
        self.router.mark_success(spec, response.latency_ms)
        await self._remember_async(session, prompt, response.text)
        await self._record_success_async(response, prompt, metadata)
        if use_cache and self.cache is not None:
            key = request_cache_key(messages, spec.provider, spec.model)
            await self.cache.set_async(make_entry(key, prompt, response, ttl=self.cache.ttl))
        await self._maybe_summarize_async(session)
        return response

    def _finish_stream(
        self,
        request: ProviderRequest,
        spec: ModelSpec,
        text: str,
        started: float,
        prompt: str,
        messages: list[Message],
        session: str,
        metadata: Mapping[str, str] | None,
        use_cache: bool,
    ) -> AIResponse:
        usage = Usage(
            input_tokens=estimate_tokens("\n".join(item.content for item in messages)),
            output_tokens=estimate_tokens(text),
        )
        response = AIResponse(
            request_id=request.request_id,
            text=text,
            provider=spec.provider,
            model=spec.model,
            usage=usage,
            latency_ms=(time.perf_counter() - started) * 1000,
        )
        return self._handle_success(
            response,
            request,
            spec,
            prompt,
            messages,
            session,
            metadata,
            use_cache,
        )

    async def _finish_stream_async(
        self,
        request: ProviderRequest,
        spec: ModelSpec,
        text: str,
        started: float,
        prompt: str,
        messages: list[Message],
        session: str,
        metadata: Mapping[str, str] | None,
        use_cache: bool,
    ) -> AIResponse:
        usage = Usage(
            input_tokens=estimate_tokens("\n".join(item.content for item in messages)),
            output_tokens=estimate_tokens(text),
        )
        response = AIResponse(
            request_id=request.request_id,
            text=text,
            provider=spec.provider,
            model=spec.model,
            usage=usage,
            latency_ms=(time.perf_counter() - started) * 1000,
        )
        return await self._handle_success_async(
            response,
            request,
            spec,
            prompt,
            messages,
            session,
            metadata,
            use_cache,
        )

    def _remember(self, session: str, prompt: str, response: str) -> None:
        self.memory.add(MemoryRecord(session_id=session, role="user", content=prompt))
        self.memory.add(MemoryRecord(session_id=session, role="assistant", content=response))

    async def _remember_async(self, session: str, prompt: str, response: str) -> None:
        await self.memory.add_async(MemoryRecord(session_id=session, role="user", content=prompt))
        await self.memory.add_async(
            MemoryRecord(session_id=session, role="assistant", content=response)
        )

    def _maybe_summarize(self, session: str) -> None:
        records = self.memory.recent(session, 200)
        total = sum(estimate_tokens(item.content) for item in records)
        if total <= self.settings.max_context_tokens:
            return
        self.memory.set_summary(session, _summarize(records))

    async def _maybe_summarize_async(self, session: str) -> None:
        records = await self.memory.recent_async(session, 200)
        total = sum(estimate_tokens(item.content) for item in records)
        if total <= self.settings.max_context_tokens:
            return
        await self.memory.set_summary_async(session, _summarize(records))

    def _budget_optimize(self, optimize: Optimize) -> Optimize:
        today = self.telemetry.stats("today")
        month = self.telemetry.stats("month")
        if near_budget(today, self.budget_daily) or near_budget(month, self.budget_monthly):
            return "cost"
        return optimize

    async def _budget_optimize_async(self, optimize: Optimize) -> Optimize:
        today = await self.telemetry.stats_async("today")
        month = await self.telemetry.stats_async("month")
        if near_budget(today, self.budget_daily) or near_budget(month, self.budget_monthly):
            return "cost"
        return optimize

    def _enforce_budget(self, prompt: str, spec: ModelSpec) -> None:
        enforce_budget(
            estimate_cost(spec, prompt),
            today=self.telemetry.stats("today"),
            month=self.telemetry.stats("month"),
            daily_budget=self.budget_daily,
            monthly_budget=self.budget_monthly,
        )

    async def _enforce_budget_async(self, prompt: str, spec: ModelSpec) -> None:
        enforce_budget(
            estimate_cost(spec, prompt),
            today=await self.telemetry.stats_async("today"),
            month=await self.telemetry.stats_async("month"),
            daily_budget=self.budget_daily,
            monthly_budget=self.budget_monthly,
        )

    def _record_success(
        self,
        response: AIResponse,
        prompt: str,
        metadata: Mapping[str, str] | None,
    ) -> None:
        self.telemetry.record(
            RequestEvent(
                request_id=response.request_id,
                status="success",
                provider=response.provider,
                model=response.model,
                prompt=prompt if self.settings.log_content else None,
                response=response.text if self.settings.log_content else None,
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
                cost_usd=response.cost_usd,
                latency_ms=response.latency_ms,
                metadata=dict(metadata or {}),
            )
        )

    async def _record_success_async(
        self,
        response: AIResponse,
        prompt: str,
        metadata: Mapping[str, str] | None,
    ) -> None:
        await self.telemetry.record_async(
            RequestEvent(
                request_id=response.request_id,
                status="success",
                provider=response.provider,
                model=response.model,
                prompt=prompt if self.settings.log_content else None,
                response=response.text if self.settings.log_content else None,
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
                cost_usd=response.cost_usd,
                latency_ms=response.latency_ms,
                metadata=dict(metadata or {}),
            )
        )

    def _record_cache_hit(
        self,
        response: AIResponse,
        prompt: str,
        metadata: Mapping[str, str] | None,
    ) -> None:
        self.telemetry.record(
            RequestEvent(
                request_id=response.request_id,
                status="cache_hit",
                provider=response.provider,
                model=response.model,
                prompt=prompt if self.settings.log_content else None,
                response=response.text if self.settings.log_content else None,
                metadata=dict(metadata or {}),
            )
        )

    async def _record_cache_hit_async(
        self,
        response: AIResponse,
        prompt: str,
        metadata: Mapping[str, str] | None,
    ) -> None:
        await self.telemetry.record_async(
            RequestEvent(
                request_id=response.request_id,
                status="cache_hit",
                provider=response.provider,
                model=response.model,
                prompt=prompt if self.settings.log_content else None,
                response=response.text if self.settings.log_content else None,
                metadata=dict(metadata or {}),
            )
        )

    def _record_error(
        self,
        request: ProviderRequest,
        spec: ModelSpec,
        prompt: str,
        error: ProviderError,
        started: float,
        metadata: Mapping[str, str] | None,
    ) -> None:
        self.telemetry.record(
            RequestEvent(
                request_id=request.request_id,
                status="error",
                provider=spec.provider,
                model=spec.model,
                prompt=prompt if self.settings.log_content else None,
                latency_ms=(time.perf_counter() - started) * 1000,
                error_type=type(error).__name__,
                error_message=str(error),
                metadata=dict(metadata or {}),
            )
        )

    async def _record_error_async(
        self,
        request: ProviderRequest,
        spec: ModelSpec,
        prompt: str,
        error: ProviderError,
        started: float,
        metadata: Mapping[str, str] | None,
    ) -> None:
        await self.telemetry.record_async(
            RequestEvent(
                request_id=request.request_id,
                status="error",
                provider=spec.provider,
                model=spec.model,
                prompt=prompt if self.settings.log_content else None,
                latency_ms=(time.perf_counter() - started) * 1000,
                error_type=type(error).__name__,
                error_message=str(error),
                metadata=dict(metadata or {}),
            )
        )


def _structured_prompt(prompt: str, schema: type[BaseModel]) -> str:
    return (
        f"{prompt}\n\nReturn only valid JSON matching this JSON Schema:\n"
        f"{json.dumps(schema.model_json_schema(), ensure_ascii=False)}"
    )


def _extract_json(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    start = min(
        (index for index in (stripped.find("{"), stripped.find("[")) if index >= 0),
        default=0,
    )
    return stripped[start:]


def _summarize(records: list[MemoryRecord]) -> str:
    lines: list[str] = []
    for record in records[:-10]:
        compact = " ".join(record.content.split())
        lines.append(f"{record.role}: {compact[:240]}")
    return "Earlier conversation facts and decisions:\n" + "\n".join(lines[-80:])
