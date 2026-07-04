"""Search agent that executes policy-approved tool plans."""
from __future__ import annotations

import logging
import time
from typing import Any

from ..policy import enforce_plan
from ..tool_adapters import run_research_query, to_evidence_item
from ..types import EvidenceItem, ResearchPlan

logger = logging.getLogger(__name__)


class SearchAgent:
    def __init__(self, max_replans: int = 3, step_timeout_seconds: int = 20):
        self.max_replans = max_replans
        self.step_timeout_seconds = step_timeout_seconds

    def execute(self, db_session, plan: ResearchPlan, correlation_id: str) -> list[EvidenceItem]:
        enforce_plan(plan)

        evidence: list[EvidenceItem] = []
        for idx, step in enumerate(plan.steps):
            started = time.perf_counter()
            result = run_research_query(db_session, step.tool_name, step.params)
            elapsed = time.perf_counter() - started

            logger.info(
                "[research-v3] correlation_id=%s step=%s tool=%s row_count=%s error=%s elapsed_ms=%s",
                correlation_id,
                idx + 1,
                step.tool_name.value,
                result.get("row_count", 0),
                result.get("error"),
                int(elapsed * 1000),
            )

            item = to_evidence_item(
                evidence_id=f"E{idx + 1}",
                tool_name=step.tool_name,
                params=step.params,
                result=result,
            )
            evidence.append(item)

            if elapsed > self.step_timeout_seconds:
                item.error = (item.error or "") + " Step exceeded timeout budget."

        return evidence

    @staticmethod
    def evidence_is_insufficient(evidence: list[EvidenceItem]) -> bool:
        if not evidence:
            return True
        if all(item.row_count == 0 for item in evidence):
            return True
        if all(item.error for item in evidence):
            return True
        return False
