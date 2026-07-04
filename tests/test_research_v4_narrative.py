import unittest
from dataclasses import dataclass

from services.research_v4.agents.narrative_synthesizer import NarrativeReportSynthesizerAgent
from services.research_v4.source_grounding import build_grounding_bundle
from services.research_v4.types import ClaimSupportItem, ResearchV4Response, SubQuestionResult


class _FakeRowResult:
    def __init__(self, rows):
        self._rows = rows

    def mappings(self):
        return self

    def all(self):
        return self._rows

    def first(self):
        return self._rows[0] if self._rows else None


class _FakeSession:
    def execute(self, stmt, params=None):
        sql = str(stmt)
        params = params or {}
        if "FROM reports" in sql:
            return _FakeRowResult(
                [
                    {
                        "id": rid,
                        "report_title": f"Report {rid}",
                        "audit_organization": "State Auditor",
                        "state": "TX",
                        "publication_date": None,
                        "publication_year": 2025,
                        "publication_month": 1,
                        "original_report_source_url": "https://example.org/report",
                    }
                    for rid in params.get("report_ids", [])
                ]
            )
        if "FROM findings" in sql:
            report_id = params.get("report_id")
            if report_id == 11:
                return _FakeRowResult([])
            return _FakeRowResult([{"quote_text": f"Finding quote for {report_id}", "source_type": "finding"}])
        if "FROM chunks" in sql:
            report_id = params.get("report_id")
            return _FakeRowResult([{"quote_text": f"Chunk quote for {report_id}", "source_type": "chunk"}])
        return _FakeRowResult([])


@dataclass
class _FakeAttempt:
    sample_rows: list[dict]


@dataclass
class _FakeSubResult:
    subquestion_id: str
    evidence_summary: str


@dataclass
class _FakeOutcome:
    subresult: _FakeSubResult
    attempts: list[_FakeAttempt]


class ResearchV4NarrativeTests(unittest.TestCase):
    def test_source_grounding_extracts_ids_and_fallback_quotes(self):
        outcome = _FakeOutcome(
            subresult=_FakeSubResult(subquestion_id="Q1", evidence_summary="Evidence summary."),
            attempts=[_FakeAttempt(sample_rows=[{"report_id": 10}, {"id": 11}, {"report_pk": 12}])],
        )
        bundle = build_grounding_bundle(_FakeSession(), outcomes=[outcome], max_quotes_total=8)
        self.assertEqual(len(bundle.citations), 3)
        self.assertEqual(len(bundle.claim_support), 1)
        self.assertGreaterEqual(len(bundle.quotes), 1)
        self.assertTrue(any("Chunk quote for 11" in quote.text for quote in bundle.quotes))

    def test_narrative_validation_marks_missing_citation_claims(self):
        claim_support = [
            ClaimSupportItem(
                claim_id="claim-Q1-1",
                subquestion_id="Q1",
                claim_text="Claim text",
                citation_ids=[],
                quote_ids=[],
            )
        ]
        updated = NarrativeReportSynthesizerAgent._enforce_citation_backing(
            ["Finding one"], claim_support
        )
        self.assertIn("Preliminary finding:", updated[0].claim_text)

    def test_markdown_alias_contract(self):
        response = ResearchV4Response(
            correlation_id="abc",
            report_markdown="",
            report_markdown_public="Narrative body",
            subquestion_results=[
                SubQuestionResult(
                    subquestion_id="Q1",
                    hypothesis="h",
                    question="q",
                    status="approved",
                    confidence=0.8,
                    verifier_approved=True,
                    verifier_rationale="ok",
                    evidence_summary="sum",
                    key_points=[],
                    attempt_ids=[],
                    limitations=[],
                )
            ],
            overall_confidence=0.8,
            limitations=[],
            trace_summary={},
        )
        self.assertEqual(response.report_markdown, "Narrative body")
        self.assertEqual(response.report_markdown_public, "Narrative body")

    def test_public_style_sanitizer_removes_internal_terms(self):
        text = "confidence sql verifier attempt_id"
        cleaned = NarrativeReportSynthesizerAgent._sanitize_public_body(text)
        self.assertNotIn("confidence", cleaned.lower())
        self.assertNotIn("sql", cleaned.lower())
        self.assertNotIn("verifier", cleaned.lower())
        self.assertNotIn("attempt_id", cleaned.lower())


if __name__ == "__main__":
    unittest.main()
