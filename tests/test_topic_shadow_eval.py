import unittest
import uuid

from services.topic_evidence.adjudicator import resolve_evidence_tokens
from services.topic_evidence.auto_review import is_sampled
from services.topic_evidence.schemas import (
    FindingEvidence,
    ReportMetadataEvidence,
)
from services.topic_evidence.shadow_eval import aggregate_rows, classify_disagreement


def row(**overrides):
    values = {
        "inputId": str(uuid.uuid4()),
        "topicKey": "managed-care",
        "proposedState": "include",
        "agentState": "include",
        "humanState": "include",
        "humanDecisionKind": "approve",
        "defaulted": False,
        "adjudicated": False,
    }
    values.update(overrides)
    return values


class SamplingTests(unittest.TestCase):
    def test_boundary_rates(self):
        input_id = uuid.uuid4()
        self.assertFalse(is_sampled(input_id, 0))
        self.assertFalse(is_sampled(input_id, -1))
        self.assertTrue(is_sampled(input_id, 1))

    def test_sampling_is_deterministic_per_input(self):
        input_id = uuid.uuid4()
        results = {is_sampled(input_id, 0.5) for _ in range(10)}
        self.assertEqual(len(results), 1)

    def test_sampling_rate_is_approximately_honored(self):
        sampled = sum(is_sampled(uuid.uuid4(), 0.1) for _ in range(2000))
        self.assertGreater(sampled, 100)
        self.assertLess(sampled, 320)


class ResolveEvidenceTokensTests(unittest.TestCase):
    def content_fixture(self, finding_uid):
        return {
            "findings": [{"sourceUid": str(finding_uid), "textSha256": "e" * 64}],
            "recommendations": [],
            "report": {"auditScope": "Calendar year 2025", "title": ""},
        }

    def test_owned_citations_resolve_even_with_wrong_hashes(self):
        finding_uid = uuid.uuid4()
        evidence = [
            FindingEvidence(
                source_uid=finding_uid,
                text_sha256="f" * 64,
                explanation="Cited finding.",
                rank=1,
            ),
            ReportMetadataEvidence(
                field_name="audit_scope",
                value_sha256="f" * 64,
                explanation="Scope names the program.",
                rank=2,
            ),
        ]
        tokens = resolve_evidence_tokens(evidence, self.content_fixture(finding_uid))
        self.assertEqual(
            tokens,
            (f"finding:{finding_uid}", "report_metadata:audit_scope"),
        )

    def test_unowned_finding_invalidates_adjudication(self):
        evidence = [
            FindingEvidence(
                source_uid=uuid.uuid4(),
                text_sha256="f" * 64,
                explanation="Invented citation.",
                rank=1,
            )
        ]
        self.assertIsNone(
            resolve_evidence_tokens(evidence, self.content_fixture(uuid.uuid4()))
        )

    def test_empty_report_field_invalidates_adjudication(self):
        evidence = [
            ReportMetadataEvidence(
                field_name="report_title",
                value_sha256="f" * 64,
                explanation="Empty field.",
                rank=1,
            )
        ]
        self.assertIsNone(
            resolve_evidence_tokens(evidence, self.content_fixture(uuid.uuid4()))
        )


class ClassifyDisagreementTests(unittest.TestCase):
    def test_outcomes(self):
        self.assertEqual(classify_disagreement("include", "include"), "agree")
        self.assertEqual(classify_disagreement("exclude", "exclude"), "agree")
        self.assertEqual(
            classify_disagreement("include", "exclude"), "false-include"
        )
        self.assertEqual(
            classify_disagreement("exclude", "include"), "missed-include"
        )


class AggregateRowsTests(unittest.TestCase):
    def test_empty_rows(self):
        summary = aggregate_rows([])
        self.assertEqual(summary["overall"]["total"], 0)
        self.assertIsNone(summary["overall"]["agreementRate"])
        self.assertEqual(summary["perTopic"], {})

    def test_per_topic_and_overall_aggregation(self):
        rows = [
            row(),
            row(agentState="exclude", humanState="include", defaulted=True),
            row(topicKey="rebates", agentState="exclude", humanState="exclude"),
            row(
                topicKey="rebates",
                agentState="include",
                humanState="exclude",
                adjudicated=True,
            ),
        ]
        summary = aggregate_rows(rows)
        overall = summary["overall"]
        self.assertEqual(overall["total"], 4)
        self.assertEqual(overall["agree"], 2)
        self.assertEqual(overall["agreementRate"], 0.5)
        self.assertEqual(overall["falseIncludes"], 1)
        self.assertEqual(overall["missedIncludes"], 1)
        self.assertEqual(overall["defaultedExcludes"], 1)
        self.assertEqual(overall["adjudicated"], 1)

        managed_care = summary["perTopic"]["managed-care"]
        self.assertEqual(managed_care["total"], 2)
        self.assertEqual(managed_care["missedIncludes"], 1)
        rebates = summary["perTopic"]["rebates"]
        self.assertEqual(rebates["falseIncludes"], 1)
        self.assertEqual(list(summary["perTopic"]), ["managed-care", "rebates"])


if __name__ == "__main__":
    unittest.main()
