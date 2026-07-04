"""Token/cost usage tracker for v6."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..types import CostUsage


@dataclass
class CostTracker:
    by_agent: dict[str, CostUsage] = field(default_factory=dict)

    def record(
        self,
        agent_name: str,
        *,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        estimated_cost_usd: float = 0.0,
    ) -> None:
        usage = self.by_agent.get(agent_name, CostUsage())
        usage.prompt_tokens += int(prompt_tokens)
        usage.completion_tokens += int(completion_tokens)
        usage.total_tokens = usage.prompt_tokens + usage.completion_tokens
        usage.estimated_cost_usd = round(usage.estimated_cost_usd + float(estimated_cost_usd), 6)
        self.by_agent[agent_name] = usage

    def record_from_run_result(self, agent_name: str, run_result: Any, *, fallback_cost_usd: float = 0.0) -> None:
        prompt_tokens = 0
        completion_tokens = 0
        # Best effort extraction for providers that expose usage on processed response.
        processed = getattr(run_result, "_last_processed_response", None)
        model_response = getattr(processed, "model_response", None) if processed else None
        usage = getattr(model_response, "usage", None) if model_response else None
        if usage is not None:
            prompt_tokens = int(getattr(usage, "input_tokens", 0) or getattr(usage, "prompt_tokens", 0) or 0)
            completion_tokens = int(getattr(usage, "output_tokens", 0) or getattr(usage, "completion_tokens", 0) or 0)
        self.record(
            agent_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            estimated_cost_usd=fallback_cost_usd,
        )

    def to_dict(self) -> dict[str, CostUsage]:
        return dict(self.by_agent)
