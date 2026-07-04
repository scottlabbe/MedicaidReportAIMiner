import unittest

from services.research_v6.api import handle_research_v6_request
from services.research_v6.types import CitationItem, ResearchV6RunResult, SQLQueryAttempt


class _FakeOrchestrator:
    def __init__(self, result: ResearchV6RunResult):
        self.result = result

    def run(self, db_session, request):
        del db_session, request
        return self.result


class ResearchV6APITests(unittest.TestCase):
    def _build_result(self, status: str = "completed") -> ResearchV6RunResult:
        return ResearchV6RunResult(
            correlation_id="corr-1",
            report_markdown_public="# Report\n\nBody",
            eval_comments_markdown="# Evaluation Comments\n\nLooks grounded.",
            citations=[
                CitationItem(
                    citation_id="C-100",
                    task_id="task_001",
                    report_id=100,
                    report_title="Managed Care Oversight 2025",
                )
            ],
            executed_queries=[
                SQLQueryAttempt(
                    query_id="Q-1",
                    task_id="task_001",
                    attempt_index=1,
                    sql="SELECT 1",
                    row_count=1,
                )
            ],
            limitations=["None"],
            status=status,
            latency_ms=123,
            iterations_used=1,
            workspace_dir="/tmp/research-v6/corr-1/workspace",
            output_paths={},
            cost_usage={},
            trace_events=[],
        )

    def test_feature_flag_off_returns_403(self):
        body, code = handle_research_v6_request(
            payload={"query": "managed care"},
            db_session=None,
            orchestrator=_FakeOrchestrator(self._build_result()),
            feature_enabled=False,
        )
        self.assertEqual(code, 403)
        self.assertIn("feature_flag", body)

    def test_validation_missing_query_returns_400(self):
        body, code = handle_research_v6_request(
            payload={},
            db_session=None,
            orchestrator=_FakeOrchestrator(self._build_result()),
            feature_enabled=True,
        )
        self.assertEqual(code, 400)
        self.assertIn("query", body["error"].lower())

    def test_removed_fields_rejected(self):
        body, code = handle_research_v6_request(
            payload={"query": "managed care", "report_mode": "brief"},
            db_session=None,
            orchestrator=_FakeOrchestrator(self._build_result()),
            feature_enabled=True,
        )
        self.assertEqual(code, 400)
        self.assertIn("report_mode", body["error"])
        self.assertIn("only 'query'", body["error"])

    def test_validation_short_query_returns_400(self):
        body, code = handle_research_v6_request(
            payload={"query": "hi"},
            db_session=None,
            orchestrator=_FakeOrchestrator(self._build_result()),
            feature_enabled=True,
        )
        self.assertEqual(code, 400)
        self.assertIn("at least 3", body["error"].lower())

    def test_unknown_fields_rejected(self):
        body, code = handle_research_v6_request(
            payload={"query": "managed care", "foo": "bar"},
            db_session=None,
            orchestrator=_FakeOrchestrator(self._build_result()),
            feature_enabled=True,
        )
        self.assertEqual(code, 400)
        self.assertIn("Unknown field", body["error"])

    def test_success_shape_includes_report_and_eval(self):
        body, code = handle_research_v6_request(
            payload={"query": "managed care"},
            db_session=None,
            orchestrator=_FakeOrchestrator(self._build_result(status="partial")),
            feature_enabled=True,
        )
        self.assertEqual(code, 206)
        self.assertEqual(body["correlation_id"], "corr-1")
        self.assertIn("report_markdown_public", body)
        self.assertIn("eval_comments_markdown", body)
        self.assertEqual(len(body["citations"]), 1)
        self.assertEqual(len(body["executed_queries"]), 1)


if __name__ == "__main__":
    unittest.main()
