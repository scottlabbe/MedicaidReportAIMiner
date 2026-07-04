import unittest
import uuid

from pydantic import ValidationError

from services.topic_evidence.schemas import ClassificationOutput


class TopicEvidenceSchemaTests(unittest.TestCase):
    def finding_evidence(self):
        return {
            "source_type": "finding",
            "source_uid": str(uuid.uuid4()),
            "text_sha256": "a" * 64,
            "explanation": "This finding directly supports the topic.",
            "rank": 1,
        }

    def test_included_topic_requires_evidence(self):
        with self.assertRaises(ValidationError):
            ClassificationOutput.model_validate(
                {
                    "schema_version": "topic-proposal/1",
                    "topics": [
                        {
                            "topic_key": "managed-care",
                            "decision": "include",
                            "rationale": "Managed care oversight.",
                            "evidence": [],
                        }
                    ],
                }
            )

    def test_zero_included_topics_is_valid(self):
        output = ClassificationOutput.model_validate(
            {
                "schema_version": "topic-proposal/1",
                "topics": [
                    {
                        "topic_key": "managed-care",
                        "decision": "exclude",
                        "rationale": "No managed care evidence.",
                        "evidence": [],
                    }
                ],
            }
        )
        self.assertEqual(output.topics[0].decision, "exclude")

    def test_duplicate_topic_keys_are_rejected(self):
        topic = {
            "topic_key": "managed-care",
            "decision": "include",
            "rationale": "Managed care oversight.",
            "evidence": [self.finding_evidence()],
        }
        with self.assertRaises(ValidationError):
            ClassificationOutput.model_validate(
                {
                    "schema_version": "topic-proposal/1",
                    "topics": [topic, topic],
                }
            )


if __name__ == "__main__":
    unittest.main()
