"""Research Agent v3 orchestrator."""
from __future__ import annotations

import logging
import os
import re
import uuid
from dataclasses import dataclass

from .agents import PlannerAgent, SearchAgent, SynthesisAgent, Verifier
from .types import AgentResponse, PlannedStep, ResearchPlan, ResearchRequest, ToolName

logger = logging.getLogger(__name__)


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def is_research_agent_v3_enabled() -> bool:
    return _env_bool("RESEARCH_AGENT_V3_ENABLED", default=False)


@dataclass
class InputNormalizer:
    def normalize(self, request: ResearchRequest) -> ResearchRequest:
        text = " ".join(request.query.split())
        request.query = text

        filters = dict(request.user_filters or {})
        query_lower = text.lower()

        # Lightweight hint extraction; planner still decides final plan.
        state_match = re.findall(r"\b([A-Z]{2})\b", text)
        if state_match and "states" not in filters:
            filters["states"] = sorted({item.upper() for item in state_match})

        if "federal" in query_lower and "source_type" not in filters:
            filters["source_type"] = "federal"
        elif "state" in query_lower and "source_type" not in filters:
            filters["source_type"] = "state"

        request.user_filters = filters or None
        return request


class ResearchAgentOrchestrator:
    def __init__(
        self,
        planner: PlannerAgent | None = None,
        searcher: SearchAgent | None = None,
        synthesizer: SynthesisAgent | None = None,
        verifier: Verifier | None = None,
        max_replans: int = 3,
    ):
        self.normalizer = InputNormalizer()
        self.planner = planner or PlannerAgent()
        self.searcher = searcher or SearchAgent(max_replans=max_replans)
        self.synthesizer = synthesizer or SynthesisAgent()
        self.verifier = verifier or Verifier()
        self.max_replans = max_replans

    def run(self, db_session, request: ResearchRequest) -> AgentResponse:
        normalized = self.normalizer.normalize(request)
        correlation_id = str(uuid.uuid4())
        logger.info("[research-v3] correlation_id=%s query=%s", correlation_id, normalized.query)

        plan = self.planner.plan(normalized)
        if normalized.user_filters:
            _merge_user_filters(plan, normalized.user_filters)

        if plan.needs_clarification:
            plan.steps = []
            empty_answer = self.synthesizer.synthesize(normalized, plan, evidence=[])
            verifier_result = self.verifier.verify(empty_answer, evidence=[])
            return AgentResponse(
                correlation_id=correlation_id,
                request=normalized,
                plan=plan,
                evidence=[],
                answer=empty_answer,
                verifier=verifier_result,
            )

        evidence = self.searcher.execute(db_session, plan, correlation_id=correlation_id)

        replans = 0
        while replans < self.max_replans and self.searcher.evidence_is_insufficient(evidence):
            replans += 1
            logger.info("[research-v3] correlation_id=%s insufficient evidence; replan=%s", correlation_id, replans)
            if not any(step.tool_name == ToolName.full_context for step in plan.steps):
                plan.steps.append(
                    PlannedStep(
                        tool_name=ToolName.full_context,
                        params={
                            "start_date": _first_date_from_steps(plan, "start_date"),
                            "end_date": _first_date_from_steps(plan, "end_date"),
                            "source_type": _first_param_from_steps(plan, "source_type"),
                        },
                        purpose="Fallback broad context retrieval due sparse prior evidence",
                        expected_signal="Non-empty context rows for synthesis",
                    )
                )
            evidence = self.searcher.execute(db_session, plan, correlation_id=correlation_id)

        answer = self.synthesizer.synthesize(normalized, plan, evidence)
        verifier_result = self.verifier.verify(answer, evidence)

        if not verifier_result.approved:
            answer.limitations.append("Verifier found unsupported or invalid citations.")

        return AgentResponse(
            correlation_id=correlation_id,
            request=normalized,
            plan=plan,
            evidence=evidence,
            answer=answer,
            verifier=verifier_result,
        )


def _first_param_from_steps(plan: ResearchPlan, key: str):
    for step in plan.steps:
        value = step.params.get(key)
        if value not in (None, ""):
            return value
    return None


def _first_date_from_steps(plan: ResearchPlan, key: str):
    value = _first_param_from_steps(plan, key)
    return value


def _merge_user_filters(plan: ResearchPlan, user_filters: dict):
    if not plan.steps:
        return
    for step in plan.steps:
        for key in ("states", "source_type", "start_date", "end_date"):
            if key in user_filters and key not in step.params:
                step.params[key] = user_filters[key]
