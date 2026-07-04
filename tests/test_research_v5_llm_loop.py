import os
import unittest

from services.research_v5.config import ResearchV5Config
from services.research_v5.llm_agents import LLMSQLPlanner, LLMTaskDirector
from services.research_v5.types import CoverageSnapshot, ResearchTask


class ResearchV5LLMLoopTests(unittest.TestCase):
    def test_fallback_director_plan_is_topic_agnostic(self):
        prev_key = os.environ.pop("OPENAI_API_KEY", None)
        try:
            director = LLMTaskDirector(ResearchV5Config())
            plan = director.create_initial_plan(
                query="pharmacy benefit integrity",
                user_filters={},
                active_rules=[],
                recent_runs=[],
                schema_payload={"tables": {}, "capabilities": {}},
            )
            self.assertGreaterEqual(len(plan.tasks), 4)
            joined = " ".join(task.question.lower() for task in plan.tasks)
            self.assertNotIn("managed care", joined)
            self.assertIn("pharmacy benefit integrity", joined)
        finally:
            if prev_key is not None:
                os.environ["OPENAI_API_KEY"] = prev_key

    def test_fallback_followups_respect_coverage_gaps(self):
        director = LLMTaskDirector(ResearchV5Config())
        followups = director._fallback_followups(  # pylint: disable=protected-access
            coverage=CoverageSnapshot(
                trend_coverage=0.8,
                source_coverage=0.8,
                findings_coverage=0.8,
                severity_coverage=0.8,
                financial_coverage=0.1,
                recency_coverage=0.7,
                geography_coverage=0.1,
            ),
            task_limit_remaining=2,
        )
        dims = {task.coverage_dimension for task in followups}
        self.assertIn("financial", dims)
        self.assertIn("geography", dims)

    def test_sql_planner_topic_term_expansion(self):
        planner = LLMSQLPlanner(ResearchV5Config())
        terms = planner._expand_topic_terms(  # pylint: disable=protected-access
            "Managed care Medicaid audits between 2022 and 2026"
        )
        joined = " ".join(terms)
        self.assertIn("managed care", joined)
        self.assertIn("mco", joined)
        self.assertIn("capitation", joined)

    def test_sql_planner_uses_candidate_ids_for_metadata_tasks(self):
        planner = LLMSQLPlanner(ResearchV5Config())
        task = ResearchTask(
            task_id="T2_extract_report_metadata",
            task_kind="extraction",
            status="pending",
            priority=1,
            question="For each identified report, extract structured metadata.",
            rationale="Need concrete report metadata.",
            coverage_dimension="general",
        )
        candidate = planner.plan_sql(
            task=task,
            query="Managed care Medicaid audits between 2022-03-05 and 2026-03-05",
            user_filters={},
            schema_payload={},
            prior_attempts=[],
            candidate_report_ids=[118, 119, 118],
        )
        self.assertIn("r.id IN (118, 119)", candidate.sql)
        self.assertNotIn("JSONB_ARRAY_ELEMENTS_TEXT", candidate.sql)

    def test_strict_topic_clause_requires_anchor_and_support_terms(self):
        planner = LLMSQLPlanner(ResearchV5Config())
        clause, params = planner._topic_where_clause(  # pylint: disable=protected-access
            planner._expand_topic_terms("Managed care Medicaid audits"),
            strict=True,
        )
        self.assertIn("AND", clause)
        self.assertTrue(any(key.startswith("anchor_") for key in params))
        self.assertTrue(any(key.startswith("support_") for key in params))


if __name__ == "__main__":
    unittest.main()
