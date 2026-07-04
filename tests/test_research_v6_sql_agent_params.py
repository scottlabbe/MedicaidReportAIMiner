import unittest
from unittest.mock import patch

from services.research_v6.agents.sql_agent.agent import SQLAgent
from services.research_v6.config import ResearchV6Config
from services.research_v6.tools.db import QueryToolResult
from services.research_v6.tools.topic_resolution import resolve_topic


class ResearchV6SQLAgentParamTests(unittest.TestCase):
    def setUp(self):
        self.agent = SQLAgent(
            config=ResearchV6Config(force_fallback_logic=True),
            system_prompt="sql",
            session_factory=lambda: object(),
        )

    def test_build_params_uses_compact_topic_phrase(self):
        topic = resolve_topic(
            "Identify the most relevant reports about managed care oversight across all states with metadata."
        )
        params = self.agent._build_params_from_topic(topic, 1)
        self.assertEqual(params["topic_like"], "%managed care%")
        self.assertNotIn("Identify the most relevant reports", params["topic_like"])
        self.assertEqual(set(params.keys()), {"topic_like"})

    def test_retry_attempt_broadens_topic_phrase(self):
        topic = resolve_topic("Find managed care oversight findings with severity context.")
        first = self.agent._build_params_from_topic(topic, 1)
        second = self.agent._build_params_from_topic(topic, 2)
        self.assertNotEqual(first["topic_like"], second["topic_like"])
        self.assertEqual(second["topic_like"], "%oversight%")

    def test_rejects_unsupported_bind_params_and_placeholder_styles(self):
        bad_params = self.agent._unsupported_bind_params("SELECT * FROM reports WHERE id = :report_id LIMIT :row_limit")
        self.assertEqual(bad_params, ["report_id", "row_limit"])
        pyformat_params = self.agent._unsupported_bind_params(
            "SELECT * FROM reports WHERE id IN (%(report_ids)s) AND report_title ILIKE :topic_like"
        )
        self.assertEqual(pyformat_params, ["mixed_placeholder_style", "pyformat:report_ids"])

    def test_retry_progression_moves_direct_to_context_without_row_limit_bind(self):
        calls: list[str] = []

        def _fake_execute(_session, *, sql, row_limit_default, row_limit_hard_max, statement_timeout_ms, params=None):
            del _session, row_limit_default, row_limit_hard_max, statement_timeout_ms, params
            calls.append(sql)
            if len(calls) == 1:
                return QueryToolResult(
                    ok=True,
                    sql=sql,
                    row_count=0,
                    rows=[],
                    duration_ms=1,
                    truncated=False,
                    error=None,
                )
            return QueryToolResult(
                ok=True,
                sql=sql,
                row_count=1,
                rows=[
                    {
                        "report_id": 7,
                        "report_title": "Managed care oversight review",
                        "state": "TX",
                        "audit_organization": "OIG",
                        "publication_date": "2025-01-01",
                        "finding_id": 10,
                        "severity_score": 9,
                        "severity_label": "significant_deficiency",
                        "extracted_amount_cents": 1000,
                        "financial_impact": 10.0,
                        "finding_text": "Controls over encounter data were weak.",
                    }
                ],
                duration_ms=1,
                truncated=False,
                error=None,
            )

        with patch("services.research_v6.agents.sql_agent.agent.execute_query", side_effect=_fake_execute):
            result = self.agent.dispatch_sql_task(
                task_id="task_001",
                task_description="Identify managed care findings with severity context.",
            )

        self.assertEqual(len(result.attempts), 2)
        self.assertIn("COALESCE(f.finding_text, '') ILIKE :topic_like", calls[0])
        self.assertIn("report_keywords_association", calls[0])
        self.assertNotIn("COALESCE(f.finding_text, '') ILIKE :topic_like", calls[1])
        self.assertNotIn(":row_limit", calls[0])
        self.assertNotIn(":row_limit", calls[1])
        self.assertIn("Contextual evidence was used", " ".join(result.limitations))

    def test_pyformat_sql_is_rejected_before_execution(self):
        agent = SQLAgent(
            config=ResearchV6Config(force_fallback_logic=True),
            system_prompt="sql",
            session_factory=lambda: object(),
        )

        with patch.object(
            agent,
            "_select_sql",
            return_value=type("Selection", (), {
                "sql": "SELECT * FROM reports WHERE id IN (%(report_ids)s)",
                "skill_name": None,
                "source": "fallback",
                "evidence_kind": "direct",
                "note": None,
            })(),
        ), patch("services.research_v6.agents.sql_agent.agent.execute_query") as execute_mock:
            result = agent.dispatch_sql_task(
                task_id="task_002",
                task_description="What reports are most relevant to managed care oversight?",
            )

        self.assertEqual(len(result.attempts), 3)
        self.assertTrue(all(item.status == "error" for item in result.attempts))
        execute_mock.assert_not_called()
        self.assertIn("pyformat:report_ids", " ".join(result.limitations))


if __name__ == "__main__":
    unittest.main()
