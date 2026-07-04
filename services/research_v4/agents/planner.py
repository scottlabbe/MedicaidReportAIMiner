"""QuestionPlannerAgent for v4."""
from __future__ import annotations

import os

import instructor
from instructor import Mode
from openai import OpenAI

from ..config import ResearchV4Config
from ..json_utils import dumps_json_safe
from ..schema_catalog import SchemaCatalog
from ..types import PlanOutput, ResearchV4Request


class QuestionPlannerAgent:
    def __init__(self, config: ResearchV4Config):
        self.config = config

    def plan(self, request: ResearchV4Request, today_iso: str, schema_catalog: SchemaCatalog) -> PlanOutput:
        capabilities = schema_catalog.capability_profile()
        instructions = (
            "You are QuestionPlannerAgent for Medicaid audit report analysis. "
            "Create exactly 3 hypothesis-style subquestions that can be answered with SQL over the provided schema. "
            "Prioritize decision-useful questions for oversight, MCO ops, fraud, and policy audiences. "
            "Be concrete about intended signals and metric types."
        )
        payload = {
            "today": today_iso,
            "request": request.model_dump(),
            "schema_capabilities": capabilities,
            "rules": [
                "Output exactly 3 subquestions.",
                "Each subquestion must be analytically distinct.",
                "Prefer trends, compliance risk, cost anomalies, and access gaps where relevant.",
                "If transactional tables are unavailable, avoid subquestions that require claims, denials, appeals, or prior-auth request logs.",
                "Use only metrics that are feasible with the provided schema capabilities.",
            ],
            "output_schema": PlanOutput.model_json_schema(),
        }

        try:
            from agents import Agent, Runner
            agent = Agent(
                name="QuestionPlannerAgent",
                instructions=instructions,
                model=self.config.planner_model,
                output_type=PlanOutput,
            )
            result = Runner.run_sync(agent, input=dumps_json_safe(payload))
            output = result.final_output
            if not isinstance(output, PlanOutput):
                raise RuntimeError("Planner did not return valid PlanOutput")
            return output
        except Exception:
            client = instructor.patch(OpenAI(api_key=os.environ.get("OPENAI_API_KEY")), mode=Mode.TOOLS)
            return client.chat.completions.create(
                model=self.config.planner_model,
                response_model=PlanOutput,
                messages=[
                    {"role": "system", "content": instructions},
                    {"role": "user", "content": dumps_json_safe(payload)},
                ],
            )

    def apply_capability_guardrails(self, plan: PlanOutput, schema_catalog: SchemaCatalog) -> PlanOutput:
        capabilities = schema_catalog.capability_profile()
        if capabilities.get("supports_transactional_access_metrics"):
            return plan

        blocked_tokens = {
            "denial",
            "appeal",
            "prior-auth",
            "prior authorization",
            "authorization request",
            "claims",
            "provider-level",
            "time-to-service",
            "member-month",
            "pmpm",
        }

        for index, subq in enumerate(plan.subquestions, start=1):
            question_lower = subq.question.lower()
            if any(token in question_lower for token in blocked_tokens):
                subq.hypothesis = (
                    "Managed-care themes in available audit report metadata shifted during 2024-2026 and can be measured "
                    "using report publication, finding severity, and recommendation-category signals."
                )
                subq.question = (
                    f"Using available report/finding/recommendation data only, what changed in managed-care audit signals "
                    f"(volume, severity, and recommendation themes) across 2024-2026 for analytic lens {index}?"
                )
                subq.intended_signal = (
                    "Year-over-year report counts, finding severity distributions, recommendation-category prevalence, and keyword trend deltas."
                )
                subq.expected_metric_types = [
                    "count",
                    "severity-weighted score",
                    "year-over-year percent change",
                    "recommendation category share",
                ]
                subq.initial_confidence_target = min(subq.initial_confidence_target, 0.75)

        return plan
