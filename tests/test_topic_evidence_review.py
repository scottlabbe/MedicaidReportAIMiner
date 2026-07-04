import unittest
import uuid
from types import SimpleNamespace

from services.topic_evidence.review_logic import (
    decision_kind,
    evidence_candidates,
    resolved_evidence,
)
from utils.source_identity import entity_text_sha256


class TopicEvidenceReviewTests(unittest.TestCase):
    def report_fixture(self):
        return SimpleNamespace(
            findings=[
                SimpleNamespace(
                    id=10,
                    source_uid=uuid.uuid4(),
                    finding_text="The agency did not monitor encounter data.",
                )
            ],
            recommendations=[
                SimpleNamespace(
                    id=20,
                    source_uid=uuid.uuid4(),
                    recommendation_text="Improve encounter-data monitoring.",
                )
            ],
            report_title="Managed Care Oversight",
            audit_organization="State Auditor",
            audit_scope="Calendar year 2024",
            overall_conclusion=None,
            potential_objective_summary=None,
        )

    def test_candidates_contain_stable_hashes_and_owned_tokens(self):
        report = self.report_fixture()
        candidates = evidence_candidates(report)
        finding = candidates[0]
        self.assertEqual(
            finding["token"], f"finding:{report.findings[0].source_uid}"
        )
        self.assertEqual(
            finding["textSha256"],
            entity_text_sha256(report.findings[0].finding_text),
        )
        self.assertTrue(
            any(item["token"] == "report_metadata:report_title" for item in candidates)
        )

    def test_unknown_evidence_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "does not belong"):
            resolved_evidence({}, ["finding:not-owned"])

    def test_resolved_evidence_is_ranked_and_deduplicated(self):
        candidate = {
            "token": "report_metadata:report_title",
            "sourceType": "report_metadata",
            "fieldName": "report_title",
            "valueSha256": "a" * 64,
            "snapshot": "Title",
            "label": "Title",
        }
        resolved = resolved_evidence(
            {candidate["token"]: candidate},
            [candidate["token"], candidate["token"]],
        )
        self.assertEqual(len(resolved), 1)
        self.assertEqual(resolved[0]["rank"], 1)
        self.assertNotIn("token", resolved[0])

    def test_changed_state_is_recorded_as_correction(self):
        proposal = SimpleNamespace(
            proposed_state="exclude",
            model_rationale="No evidence.",
        )
        self.assertEqual(
            decision_kind(
                proposal,
                "include",
                "Finding supports managed care.",
                [{"sourceType": "finding", "sourceUid": str(uuid.uuid4())}],
                set(),
            ),
            "corrected",
        )

    def test_rejected_inclusion_is_retained(self):
        proposal = SimpleNamespace(
            proposed_state="include",
            model_rationale="Model rationale",
        )
        self.assertEqual(
            decision_kind(proposal, "exclude", "Reviewer rejected it.", [], set()),
            "reject",
        )


if __name__ == "__main__":
    unittest.main()
