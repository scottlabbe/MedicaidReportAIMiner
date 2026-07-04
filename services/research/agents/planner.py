"""Planner agent for intent, decomposition, and research plan creation."""
from __future__ import annotations

import os
from datetime import date, timedelta

import instructor
from instructor import Mode
from openai import OpenAI
from pydantic import BaseModel, Field

from ..json_utils import dumps_json_safe
from ..types import PlannedStep, ResearchPlan, ResearchRequest, ToolName


DEFAULT_MODEL = os.environ.get("RESEARCH_AGENT_V3_MODEL", "gpt-5-mini")
CLARIFICATION_THRESHOLD = float(os.environ.get("RESEARCH_AGENT_V3_CLARIFY_THRESHOLD", "0.7"))


class PlannerOutput(BaseModel):
    intent: str
    confidence: float = Field(ge=0, le=1)
    needs_clarification: bool
    clarification_questions: list[str] = Field(default_factory=list, max_length=2)
    assumptions: list[str] = Field(default_factory=list)
    research_questions: list[str] = Field(default_factory=list, min_length=1)
    steps: list[PlannedStep] = Field(default_factory=list)
    success_criteria: list[str] = Field(default_factory=list)


class PlannerAgent:
    def __init__(self, model: str = DEFAULT_MODEL):
        self.model = model
        self.client = instructor.patch(
            OpenAI(api_key=os.environ.get("OPENAI_API_KEY")),
            mode=Mode.TOOLS,
        )

    def plan(self, request: ResearchRequest) -> ResearchPlan:
        plan = self._plan_with_agents_sdk(request)
        if plan is not None:
            return plan
        return self._plan_with_instructor(request)

    def _plan_with_agents_sdk(self, request: ResearchRequest) -> ResearchPlan | None:
        """Best-effort Agents SDK path; falls back if SDK is unavailable."""
        try:
            from agents import Agent, Runner
        except Exception:
            return None

        tool_names = ", ".join(tool.value for tool in ToolName)
        today = date.today().isoformat()
        instructions = (
            "You are a planning agent for Medicaid audit research. "
            "Output structured JSON that matches the supplied schema. "
            "Use only approved tool names. Never request raw SQL. "
            f"Approved tools: {tool_names}. "
            f"If confidence < {CLARIFICATION_THRESHOLD:.2f}, set needs_clarification=true "
            "and include up to two concise clarification questions."
        )

        payload = {
            "today": today,
            "request": request.model_dump(),
            "rules": [
                "Create 2-8 research questions for complex prompts.",
                "Prefer scoped, composable steps over broad dumps unless necessary.",
                "Use DB-only tools and include intended signals.",
            ],
            "output_schema": PlannerOutput.model_json_schema(),
        }

        agent = Agent(
            name="PlannerAgent",
            instructions=instructions,
            model=self.model,
            output_type=PlannerOutput,
        )

        result = Runner.run_sync(agent, input=dumps_json_safe(payload, ensure_ascii=True))
        output = result.final_output
        if not isinstance(output, PlannerOutput):
            return None

        return ResearchPlan(**output.model_dump())

    def _plan_with_instructor(self, request: ResearchRequest) -> ResearchPlan:
        today = date.today()
        one_year_back = (today - timedelta(days=365)).isoformat()
        two_year_back = (today - timedelta(days=730)).isoformat()

        system_prompt = (
            "You are PlannerAgent for a Medicaid audit research system. "
            "Produce a structured research plan. "
            "Allowed tools: recommendation_categories, theme_trends, "
            "keyword_severity_correlation, federal_vs_state, significant_findings, "
            "reports_filtered, full_context. "
            "Never request raw SQL and do not invent tools."
        )

        user_payload = {
            "request": request.model_dump(),
            "clarification_threshold": CLARIFICATION_THRESHOLD,
            "defaults": {
                "recent_start": one_year_back,
                "prior_start": two_year_back,
                "today": today.isoformat(),
            },
            "guidance": [
                "Hybrid clarification: ask only if low confidence or conflicting constraints.",
                "Plan in bounded steps with clear expected signal.",
                "Include assumptions when proceeding without clarification.",
            ],
        }

        response = self.client.chat.completions.create(
            model=self.model,
            response_model=PlannerOutput,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": dumps_json_safe(user_payload, ensure_ascii=True)},
            ],
        )

        # Enforce hybrid clarification policy server-side as a final guard.
        if response.confidence < CLARIFICATION_THRESHOLD and not response.needs_clarification:
            response.needs_clarification = True
            response.clarification_questions = response.clarification_questions[:2] or [
                "Should I focus on a specific state, timeframe, or source type?"
            ]

        return ResearchPlan(**response.model_dump())
