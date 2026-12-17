import unittest
from types import SimpleNamespace

from utils.ai_extraction import ReportData, _concise_extraction_error, _failed_usage
from utils.download_policy import (
    NonPdfDownloadError,
    extract_pdf_candidate_urls,
    require_pdf_content,
    should_retry_http_status,
)


def report_payload(**overrides):
    payload = {
        "report_title": "Louisiana Medicaid Audit",
        "audit_organization": "Test Audit Agency",
        "publication_year": 2026,
        "publication_month": 11,
        "llm_insight": "A test extraction.",
        "audit_scope": "Medicaid services were reviewed.",
    }
    payload.update(overrides)
    return payload


class ExtractionJurisdictionRecoveryTests(unittest.TestCase):
    def test_unknown_subject_proposal_does_not_discard_report_extraction(self):
        report = ReportData.model_validate(
            report_payload(
                jurisdiction_scope_type="multi_jurisdiction",
                subject_jurisdictions=[
                    {
                        "code": "unknown",
                        "relationship": "primary_subject",
                        "evidence_source": "source_document",
                        "evidence_snapshot": "The authoritative list was unavailable.",
                    }
                ],
            )
        )

        self.assertEqual(report.jurisdiction_scope_type, "unknown")
        self.assertEqual(report.subject_jurisdictions, [])

    def test_duplicate_subject_proposal_keeps_strongest_relationship(self):
        report = ReportData.model_validate(
            report_payload(
                jurisdiction_scope_type="single_jurisdiction",
                subject_jurisdictions=[
                    {
                        "code": "LA",
                        "relationship": "included_in_scope",
                        "evidence_source": "audit_scope",
                        "evidence_snapshot": "Louisiana was reviewed.",
                    },
                    {
                        "code": "LA",
                        "relationship": "primary_subject",
                        "evidence_source": "report_title",
                        "evidence_snapshot": "Louisiana Medicaid Audit",
                    },
                ],
            )
        )

        self.assertEqual(len(report.subject_jurisdictions), 1)
        self.assertEqual(report.subject_jurisdictions[0].code, "LA")
        self.assertEqual(
            report.subject_jurisdictions[0].relationship, "primary_subject"
        )
        self.assertEqual(
            report.subject_jurisdictions[0].evidence_source, "report_title"
        )

    def test_failed_validation_retains_usage_without_logging_completion(self):
        error = RuntimeError("retry wrapper with a very large completion")
        error.total_usage = SimpleNamespace(
            prompt_tokens=7300,
            completion_tokens=436,
            total_tokens=7736,
        )
        error.failed_attempts = [
            SimpleNamespace(exception=ValueError("unknown jurisdiction code"))
        ]

        self.assertEqual(_failed_usage(error), (7300, 436, 7736))
        summary = _concise_extraction_error(error)
        self.assertEqual(summary, "ValueError: unknown jurisdiction code")
        self.assertNotIn("very large completion", summary)


class DownloadPolicyTests(unittest.TestCase):
    def test_permanent_not_found_is_not_retried(self):
        self.assertFalse(should_retry_http_status(404))

    def test_rate_limit_and_server_errors_are_retried(self):
        self.assertTrue(should_retry_http_status(429))
        self.assertTrue(should_retry_http_status(503))

    def test_pdf_magic_bytes_are_accepted_despite_leading_whitespace(self):
        require_pdf_content(b"\n %PDF-1.7\n", "https://example.test/report")

    def test_summary_page_is_rejected_before_ingestion(self):
        with self.assertRaisesRegex(NonPdfDownloadError, "summary page"):
            require_pdf_content(
                b"<!doctype html><title>Report summary</title>",
                "https://example.test/summary",
            )

    def test_full_report_pdf_is_resolved_from_summary_page(self):
        html = """
            <a href="/about">About this audit</a>
            <a href="/reports/audit-42.pdf">View the full report</a>
            <a href="/appendix.pdf">Appendix PDF</a>
        """
        candidates = extract_pdf_candidate_urls(
            html, "https://oversight.example.test/audits/42"
        )

        self.assertEqual(
            candidates[0], "https://oversight.example.test/reports/audit-42.pdf"
        )
        self.assertIn(
            "https://oversight.example.test/appendix.pdf", candidates
        )

    def test_non_http_landing_page_links_are_ignored(self):
        html = """
            <a href="javascript:downloadReport()">Full report</a>
            <a href="mailto:reports@example.test">Report PDF</a>
        """
        self.assertEqual(
            extract_pdf_candidate_urls(html, "https://example.test/summary"), []
        )


if __name__ == "__main__":
    unittest.main()
