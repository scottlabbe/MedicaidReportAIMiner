import unittest

from services.research_v6.sql_safety import validate_read_only_sql


class ResearchV6SQLSafetyTests(unittest.TestCase):
    def test_select_is_allowed_and_limit_is_added(self):
        approved, normalized, reasons = validate_read_only_sql(
            sql="SELECT id, report_title FROM reports",
            row_limit_default=200,
            row_limit_hard_max=200,
        )
        self.assertTrue(approved)
        self.assertIsNotNone(normalized)
        self.assertIn("LIMIT 200", normalized)
        self.assertEqual(reasons, [])

    def test_with_cte_is_allowed(self):
        approved, normalized, reasons = validate_read_only_sql(
            sql="WITH x AS (SELECT 1) SELECT * FROM x LIMIT 10",
            row_limit_default=200,
            row_limit_hard_max=200,
        )
        self.assertTrue(approved)
        self.assertIsNotNone(normalized)
        self.assertEqual(reasons, [])

    def test_write_sql_is_blocked(self):
        approved, normalized, reasons = validate_read_only_sql(
            sql="UPDATE reports SET hidden = true",
            row_limit_default=200,
            row_limit_hard_max=200,
        )
        self.assertFalse(approved)
        self.assertIsNone(normalized)
        self.assertTrue(any("Forbidden SQL keyword" in reason for reason in reasons))

    def test_duplicate_limit_is_blocked(self):
        approved, normalized, reasons = validate_read_only_sql(
            sql="SELECT id FROM reports LIMIT 10 LIMIT 20",
            row_limit_default=200,
            row_limit_hard_max=200,
        )
        self.assertFalse(approved)
        self.assertIsNone(normalized)
        self.assertTrue(any("Multiple LIMIT clauses" in reason for reason in reasons))

    def test_bind_limit_is_blocked(self):
        approved, normalized, reasons = validate_read_only_sql(
            sql="SELECT id FROM reports LIMIT :row_limit",
            row_limit_default=200,
            row_limit_hard_max=200,
        )
        self.assertFalse(approved)
        self.assertIsNone(normalized)
        self.assertTrue(any("LIMIT must be numeric" in reason for reason in reasons))


if __name__ == "__main__":
    unittest.main()
