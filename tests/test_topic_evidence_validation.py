import unittest
import uuid

from services.topic_evidence.schemas import ClassificationOutput
from services.topic_evidence.validation import validate_classification_output
from utils.source_identity import entity_text_sha256


class TopicEvidenceValidationTests(unittest.TestCase):
    def setUp(self):
        self.finding_uid = uuid.uuid4()
        self.finding_text = "The agency did not monitor encounter submissions."
        self.input = {
            "taxonomy": {
                "topics": [
                    {"key": "managed-care"},
                    {"key": "rebates"},
                ]
            },
            "content": {
                "report": {
                    "title": "Managed Care Oversight",
                    "auditOrganization": "State Auditor",
                    "auditScope": "Calendar year 2024",
                    "overallConclusion": None,
                    "potentialObjectiveSummary": None,
                },
                "findings": [
                    {
                        "sourceUid": str(self.finding_uid),
                        "text": self.finding_text,
                        "textSha256": entity_text_sha256(self.finding_text),
                    }
                ],
                "recommendations": [],
            },
        }

    def valid_output(self):
        return ClassificationOutput.model_validate(
            {
                "topics": [
                    {
                        "topic_key": "managed-care",
                        "decision": "include",
                        "rationale": "Encounter monitoring is managed care oversight.",
                        "evidence": [
                            {
                                "source_type": "finding",
                                "source_uid": str(self.finding_uid),
                                "text_sha256": entity_text_sha256(self.finding_text),
                                "explanation": "Direct encounter-data evidence.",
                                "rank": 1,
                            }
                        ],
                    },
                    {
                        "topic_key": "rebates",
                        "decision": "exclude",
                        "rationale": "No rebate evidence.",
                        "evidence": [],
                    },
                ]
            }
        )

    def test_valid_output_matches_input(self):
        self.assertEqual(validate_classification_output(self.valid_output(), self.input), [])

    def test_missing_topic_decision_is_reported(self):
        output = self.valid_output()
        output.topics.pop()
        errors = validate_classification_output(output, self.input)
        self.assertEqual(errors[0].code, "missing-topic-decision")

    def test_cross_report_evidence_is_reported(self):
        output = self.valid_output()
        output.topics[0].evidence[0].source_uid = uuid.uuid4()
        errors = validate_classification_output(output, self.input)
        self.assertEqual(errors[0].code, "finding-not-owned-by-report")

    def test_hash_mismatch_is_reported(self):
        output = self.valid_output()
        output.topics[0].evidence[0].text_sha256 = "b" * 64
        errors = validate_classification_output(output, self.input)
        self.assertEqual(errors[0].code, "finding-hash-mismatch")


if __name__ == "__main__":
    unittest.main()
