"""Token estimation, pricing, budget enforcement, and savings suggestions."""

from __future__ import annotations

from collections.abc import Iterable

from cyra.exceptions import BudgetExceededError
from cyra.types import CostEstimate, ModelSpec, Usage, UsageStats


def estimate_tokens(text: str) -> int:
    """Estimate tokens without a tokenizer dependency.

    The estimate uses UTF-8 bytes because it behaves better than character count
    for multilingual text. Providers' reported usage remains authoritative.
    """
    return max(1, (len(text.encode("utf-8")) + 3) // 4)


def estimate_cost(
    spec: ModelSpec,
    prompt: str,
    *,
    estimated_output_tokens: int = 512,
) -> CostEstimate:
    """Estimate a request cost from catalog rates."""
    input_tokens = estimate_tokens(prompt)
    known = spec.input_cost_per_million is not None and spec.output_cost_per_million is not None
    cost = calculate_cost(
        spec,
        Usage(input_tokens=input_tokens, output_tokens=estimated_output_tokens),
    )
    return CostEstimate(
        provider=spec.provider,
        model=spec.model,
        estimated_input_tokens=input_tokens,
        estimated_output_tokens=estimated_output_tokens,
        estimated_cost_usd=cost,
        pricing_known=known,
    )


def calculate_cost(spec: ModelSpec, usage: Usage) -> float:
    """Calculate actual cost from provider-reported token usage."""
    input_price = spec.input_cost_per_million or 0.0
    output_price = spec.output_cost_per_million or 0.0
    uncached_input = max(0, usage.input_tokens - usage.cached_tokens)
    return (uncached_input * input_price + usage.output_tokens * output_price) / 1_000_000


def enforce_budget(
    estimate: CostEstimate,
    *,
    today: UsageStats,
    month: UsageStats,
    daily_budget: float | None,
    monthly_budget: float | None,
) -> None:
    """Reject a request that is estimated to cross a hard budget."""
    if daily_budget is not None and today.cost_usd + estimate.estimated_cost_usd > daily_budget:
        raise BudgetExceededError(
            f"Estimated request would exceed daily budget ${daily_budget:.2f}"
        )
    if monthly_budget is not None and month.cost_usd + estimate.estimated_cost_usd > monthly_budget:
        raise BudgetExceededError(
            f"Estimated request would exceed monthly budget ${monthly_budget:.2f}"
        )


def near_budget(
    stats: UsageStats,
    budget: float | None,
    *,
    threshold: float = 0.8,
) -> bool:
    """Return whether spend is near a configured limit."""
    return budget is not None and stats.cost_usd >= budget * threshold


def savings_suggestion(current: ModelSpec, candidates: Iterable[ModelSpec]) -> str | None:
    """Suggest a model with at least 95% of quality and at most 20% of cost."""
    current_cost = current.blended_cost
    if current_cost <= 0 or current_cost >= 100:
        return None
    alternatives = [
        item
        for item in candidates
        if item.blended_cost <= current_cost * 0.20 and item.quality >= current.quality * 0.95
    ]
    if not alternatives:
        return None
    best = min(alternatives, key=lambda item: item.blended_cost)
    quality_pct = best.quality / current.quality * 100
    cost_pct = best.blended_cost / current_cost * 100
    return (
        f"{best.provider}/{best.model} offers approximately {quality_pct:.0f}% "
        f"of the routing quality score at {cost_pct:.0f}% of the token price."
    )
