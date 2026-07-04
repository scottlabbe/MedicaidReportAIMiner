import json
import tempfile
import unittest
from pathlib import Path

from services.research_v6.config import ResearchV6Config
from services.research_v6.orchestrator import ResearchAgentV6Orchestrator
from services.research_v6.types import ResearchV6Request


class _FakeRowResult:
    def __init__(self, rows):
        self._rows = rows

    def mappings(self):
        return self

    def all(self):
        return self._rows


class _FakeSession:
    def __init__(self, factory):
        self.factory = factory

    def execute(self, stmt, params=None):
        del params
        sql = str(stmt).lower()
        if "set local statement_timeout" in sql:
            return _FakeRowResult([])

        if self.factory.mode == "empty":
            return _FakeRowResult([])

        if self.factory.mode == "poisoned" and " from reports " in sql and self.factory.poisoned_failures == 0:
            self.factory.poisoned_failures += 1
            raise RuntimeError("current transaction is aborted, commands ignored until end of transaction block")

        if " from findings " in sql:
            if self.factory.mode == "retry" and self.factory.findings_failures == 0:
                self.factory.findings_failures += 1
                raise RuntimeError("transient failure")
            return _FakeRowResult(
                [
                    {
                        "report_id": 100,
                        "report_title": "Managed Care Oversight 2025",
                        "state": "TX",
                        "audit_organization": "State Auditor",
                        "publication_date": "2025-05-01",
                        "finding_id": 1,
                        "severity_score": 7,
                        "severity_label": "noncompliance",
                        "finding_text": "Managed care contract controls were inconsistent.",
                    }
                ]
            )

        if " from recommendations " in sql:
            return _FakeRowResult(
                [
                    {
                        "report_id": 100,
                        "report_title": "Managed Care Oversight 2025",
                        "state": "TX",
                        "audit_organization": "State Auditor",
                        "publication_date": "2025-05-01",
                        "recommendation_id": 11,
                        "category": "oversight",
                        "recommendation_text": "Strengthen monitoring controls.",
                    }
                ]
            )

        if " from reports " in sql:
            return _FakeRowResult(
                [
                    {
                        "report_id": 100,
                        "report_title": "Managed Care Oversight 2025",
                        "state": "TX",
                        "audit_organization": "State Auditor",
                        "publication_year": 2025,
                        "publication_month": 5,
                        "publication_date": "2025-05-01",
                        "llm_insight": "Oversight gaps were recurring.",
                    }
                ]
            )

        return _FakeRowResult([])

    def rollback(self):
        self.factory.rollback_calls += 1

    def close(self):
        self.factory.closed += 1


class _FakeSessionFactory:
    def __init__(self, mode: str = "normal"):
        self.mode = mode
        self.findings_failures = 0
        self.poisoned_failures = 0
        self.rollback_calls = 0
        self.closed = 0
        self.sessions_created = 0

    def __call__(self):
        self.sessions_created += 1
        return _FakeSession(self)


class ResearchV6OrchestratorTests(unittest.TestCase):
    def test_end_to_end_generates_workspace_outputs_and_run_summary(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            config = ResearchV6Config(
                force_fallback_logic=True,
                max_iterations=1,
                workspace_root=tmp_dir,
            )
            orchestrator = ResearchAgentV6Orchestrator(config=config)
            req = ResearchV6Request(query="managed care oversight")
            factory = _FakeSessionFactory(mode="normal")
            result = orchestrator.run(factory, req)

            self.assertIn(result.status, {"completed", "partial"})
            self.assertIn("## Executive Summary", result.report_markdown_public)
            self.assertGreaterEqual(len(result.citations), 1)
            self.assertTrue(Path(result.output_paths["final_report_md"]).exists())
            self.assertTrue(Path(result.output_paths["research_plan_md"]).exists())
            self.assertTrue(Path(result.output_paths["findings_md"]).exists())
            self.assertTrue(Path(result.output_paths["eval_comments_md"]).exists())
            self.assertTrue(Path(result.output_paths["run_summary_json"]).exists())

            run_summary = json.loads(Path(result.output_paths["run_summary_json"]).read_text(encoding="utf-8"))
            self.assertEqual(run_summary["status"], result.status)
            self.assertIn("sql_metrics", run_summary)

    def test_retry_path_records_error_then_success_with_fresh_sessions(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            config = ResearchV6Config(
                force_fallback_logic=True,
                max_iterations=1,
                max_sql_retries=2,
                workspace_root=tmp_dir,
            )
            orchestrator = ResearchAgentV6Orchestrator(config=config)
            req = ResearchV6Request(query="managed care oversight")
            factory = _FakeSessionFactory(mode="retry")
            result = orchestrator.run(factory, req)

            records = result.executed_queries
            self.assertTrue(any(item.status == "error" for item in records))
            self.assertTrue(any(item.status == "ok" and item.attempt_index > 1 for item in records))
            self.assertGreaterEqual(factory.sessions_created, len(records))
            self.assertGreaterEqual(factory.rollback_calls, 1)

    def test_empty_results_capture_limitations(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            config = ResearchV6Config(
                force_fallback_logic=True,
                max_iterations=1,
                workspace_root=tmp_dir,
            )
            orchestrator = ResearchAgentV6Orchestrator(config=config)
            req = ResearchV6Request(query="niche unknown term")
            factory = _FakeSessionFactory(mode="empty")
            result = orchestrator.run(factory, req)

            self.assertGreaterEqual(len(result.limitations), 1)
            plan_text = Path(result.output_paths["research_plan_md"]).read_text(encoding="utf-8")
            findings_text = Path(result.output_paths["findings_md"]).read_text(encoding="utf-8")
            diagnostics_text = Path(result.output_paths["diagnostics_md"]).read_text(encoding="utf-8")
            self.assertIn("## Status\nincomplete", plan_text)
            self.assertNotIn("## Task:", findings_text)
            self.assertIn("Task task_001 had no successful SQL retrieval", diagnostics_text)
            self.assertIn("## Run summary", diagnostics_text)

    def test_session_error_uses_fresh_session_instead_of_recovery_action(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            config = ResearchV6Config(
                force_fallback_logic=True,
                max_iterations=1,
                max_sql_retries=2,
                workspace_root=tmp_dir,
            )
            orchestrator = ResearchAgentV6Orchestrator(config=config)
            req = ResearchV6Request(query="managed care oversight")
            factory = _FakeSessionFactory(mode="poisoned")
            result = orchestrator.run(factory, req)

            self.assertGreaterEqual(factory.rollback_calls, 1)
            self.assertGreaterEqual(factory.sessions_created, 2)
            self.assertFalse(any(item.recovery_action for item in result.executed_queries if item.status == "error"))
            self.assertTrue(any(item.status == "ok" for item in result.executed_queries))

    def test_regression_run_does_not_emit_duplicate_limit_or_missing_bind_sql(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            config = ResearchV6Config(
                force_fallback_logic=True,
                max_iterations=1,
                max_sql_retries=2,
                workspace_root=tmp_dir,
            )
            orchestrator = ResearchAgentV6Orchestrator(config=config)
            req = ResearchV6Request(query="managed care oversight")
            factory = _FakeSessionFactory(mode="retry")
            result = orchestrator.run(factory, req)

            rendered_sql = "\n".join(item.sql for item in result.executed_queries)
            rendered_errors = "\n".join(item.error or "" for item in result.executed_queries)
            self.assertNotIn("limit 200 limit 200", rendered_sql.lower())
            self.assertNotIn("%(report_ids)s", rendered_sql)
            self.assertNotIn("%(r1)s", rendered_sql)
            self.assertNotIn("concurrent operations are not permitted", rendered_errors.lower())


if __name__ == "__main__":
    unittest.main()
