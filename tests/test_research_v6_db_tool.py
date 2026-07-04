import unittest

from services.research_v6.tools.db import execute_query


class _ExplodingSession:
    def __init__(self):
        self.rollback_calls = 0

    def execute(self, stmt, params=None):
        del stmt, params
        raise RuntimeError("boom")

    def rollback(self):
        self.rollback_calls += 1


class ResearchV6DBToolTests(unittest.TestCase):
    def test_execute_query_rolls_back_on_error(self):
        session = _ExplodingSession()
        result = execute_query(
            session,
            sql="SELECT id FROM reports",
            params={},
            row_limit_default=10,
            row_limit_hard_max=50,
            statement_timeout_ms=1000,
        )

        self.assertFalse(result.ok)
        self.assertIn("boom", result.error or "")
        self.assertEqual(session.rollback_calls, 1)


if __name__ == "__main__":
    unittest.main()
