import unittest
from types import SimpleNamespace

from scripts.discovery_intake import (
    Candidate,
    normalize_url,
    queue_candidates,
    report_possible_duplicates,
    stable_candidate_key,
)


class FakeCursor:
    def __init__(self, connection):
        self.connection = connection
        self.rows = []

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def execute(self, statement, params=None):
        normalized = " ".join(statement.split()).lower()
        self.connection.executed.append((normalized, params))
        if "from reports" in normalized:
            self.rows = list(self.connection.report_rows)
        elif "from scraping_queue" in normalized and normalized.startswith("select id, url"):
            self.rows = list(self.connection.queue_rows)
        elif normalized.startswith("insert into scraping_queue"):
            self.rows = [{"id": 99}]
        elif normalized.startswith("select id from scraping_queue"):
            self.rows = [{"id": 99}]
        else:
            self.rows = []

    def fetchall(self):
        return self.rows

    def fetchone(self):
        return self.rows[0] if self.rows else None


class FakeConnection:
    def __init__(self, reports=None, queue=None):
        self.report_rows = reports or []
        self.queue_rows = queue or []
        self.executed = []
        self.committed = False
        self.rolled_back = False

    def cursor(self, **_kwargs):
        return FakeCursor(self)

    def commit(self):
        self.committed = True

    def rollback(self):
        self.rolled_back = True


class DiscoveryIntakeTests(unittest.TestCase):
    def test_normalize_url_removes_tracking_without_removing_identity(self):
        self.assertEqual(
            normalize_url("https://Example.gov/report/?b=2&utm_source=x&a=1#page"),
            "https://example.gov/report?a=1&b=2",
        )

    def test_stable_key_prefers_publisher_and_report_number(self):
        candidate = Candidate(
            title="A Medicaid Audit",
            landing_url="https://example.gov/report",
            publisher="Example Auditor",
            report_number="2026-01",
            relevance_reason="Contains Medicaid findings and recommendations.",
        )
        self.assertEqual(stable_candidate_key(candidate), stable_candidate_key(candidate))
        self.assertEqual(len(stable_candidate_key(candidate)), 64)

    def test_title_and_date_match_is_only_a_possible_duplicate(self):
        candidate = Candidate(
            title="A Medicaid Audit",
            landing_url="https://example.gov/new-report",
            publisher="Example Auditor",
            publication_date="2026-10",
            relevance_reason="Contains Medicaid findings and recommendations.",
        )
        reports = [SimpleNamespace(
            id=42,
            report_title="A Medicaid Audit",
            publication_year=2026,
            publication_month=10,
            publication_day=3,
        )]
        self.assertEqual(report_possible_duplicates(candidate, reports), [42])

    def test_dry_run_never_inserts(self):
        connection = FakeConnection()
        results = queue_candidates({"candidates": [{
            "title": "A Medicaid Audit",
            "landing_url": "https://example.gov/report",
            "publisher": "Example Auditor",
            "publication_date": "2026-10-01",
            "relevance_reason": "Contains Medicaid findings and recommendations.",
        }]}, False, connection)
        self.assertEqual(results[0]["outcome"], "queued")
        self.assertTrue(connection.rolled_back)
        self.assertFalse(any(sql.startswith("insert") for sql, _ in connection.executed))

    def test_apply_only_inserts_pending_review(self):
        connection = FakeConnection()
        results = queue_candidates({"candidates": [{
            "title": "A Medicaid Audit",
            "landing_url": "https://example.gov/report",
            "publisher": "Example Auditor",
            "publication_date": "2026-10-01",
            "relevance_reason": "Contains Medicaid findings and recommendations.",
        }]}, True, connection)
        insert_sql = next(sql for sql, _ in connection.executed if sql.startswith("insert"))
        self.assertIn("'pending_review'", insert_sql)
        self.assertEqual(results[0]["queue_id"], 99)
        self.assertTrue(connection.committed)


if __name__ == "__main__":
    unittest.main()
