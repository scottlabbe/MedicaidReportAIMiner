"""Deterministic planner for v5."""
from __future__ import annotations

from .types import PlanOutput, PlannedQuestion, ResearchV5Request


class QuestionPlannerAgentV5:
    def plan(
        self,
        request: ResearchV5Request,
        *,
        active_rules: list[dict],
        recent_run_summaries: list[dict],
    ) -> PlanOutput:
        query = request.query.strip()
        filter_bits: list[str] = []
        user_filters = request.user_filters or {}
        if user_filters.get("state"):
            filter_bits.append(f"state={user_filters.get('state')}")
        if user_filters.get("publication_year"):
            filter_bits.append(f"year={user_filters.get('publication_year')}")
        filter_suffix = f" with filters ({', '.join(filter_bits)})" if filter_bits else ""

        rule_hint = ""
        if active_rules:
            first_rule = active_rules[0]
            rule_hint = f" Apply active heuristic: {first_rule.get('description', '')}."

        intent = (
            "Narrow Medicaid audit corpus research focusing on direct report relevance, coverage gaps, "
            "and evidence-backed observations for decision support."
        )

        questions = [
            PlannedQuestion(
                question_id="Q1",
                hypothesis=f"The corpus contains directly relevant reports for '{query}'.",
                question=f"Which reports most directly address '{query}'{filter_suffix}?{rule_hint}",
                intended_signal="Direct topical relevance using title, summary, findings, recommendations, and chunk evidence.",
            ),
            PlannedQuestion(
                question_id="Q2",
                hypothesis=f"Relevance to '{query}' varies by state/year coverage in available reports.",
                question=f"What state/year coverage patterns appear for '{query}' in the available reports{filter_suffix}?",
                intended_signal="Coverage breadth by state and publication timeline among matched reports.",
            ),
            PlannedQuestion(
                question_id="Q3",
                hypothesis=f"Findings and recommendation signals for '{query}' are present even in sparse evidence conditions.",
                question=f"What findings or recommendation observations can be grounded for '{query}'{filter_suffix}?",
                intended_signal="Grounded observation extraction from findings, recommendations, and chunk snippets.",
            ),
        ]

        # Keep deterministic structure while allowing mild adaptation from recent run outcomes.
        if recent_run_summaries and len(recent_run_summaries) >= 3:
            none_count = sum(1 for item in recent_run_summaries if item.get("report_band") == "none")
            if none_count >= 2:
                questions[1].question += " Include broader keyword variants when exact phrase matching is weak."

        return PlanOutput(intent=intent, questions=questions)
