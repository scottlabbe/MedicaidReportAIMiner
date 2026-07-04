import unittest
import uuid

from utils.source_identity import (
    assign_entity_source_uids,
    entity_source_uid,
    entity_text_sha256,
    normalize_entity_text,
)


class SourceIdentityTests(unittest.TestCase):
    def setUp(self):
        self.report_uid = uuid.UUID("6a9b94de-1bd9-452b-a039-cefe1ef6bdc4")

    def test_normalization_is_repeatable_without_lowercasing(self):
        self.assertEqual(normalize_entity_text("  A  finding\r\ntext  "), "A finding\ntext")
        self.assertNotEqual(entity_text_sha256("Finding"), entity_text_sha256("finding"))

    def test_entity_identity_is_deterministic(self):
        first = entity_source_uid(self.report_uid, "finding", "Same text")
        second = entity_source_uid(self.report_uid, "finding", "Same text")
        self.assertEqual(first, second)

    def test_identity_changes_with_report_type_text_or_occurrence(self):
        baseline = entity_source_uid(self.report_uid, "finding", "Same text")
        self.assertNotEqual(
            baseline,
            entity_source_uid(uuid.uuid4(), "finding", "Same text"),
        )
        self.assertNotEqual(
            baseline,
            entity_source_uid(self.report_uid, "recommendation", "Same text"),
        )
        self.assertNotEqual(
            baseline,
            entity_source_uid(self.report_uid, "finding", "Changed text"),
        )
        self.assertNotEqual(
            baseline,
            entity_source_uid(self.report_uid, "finding", "Same text", 1),
        )

    def test_duplicate_texts_receive_stable_distinct_ids(self):
        identities = assign_entity_source_uids(
            self.report_uid,
            "finding",
            ["Repeated", "Repeated", "Different"],
        )
        self.assertEqual(len(set(identities)), 3)
        self.assertEqual(
            identities,
            assign_entity_source_uids(
                self.report_uid,
                "finding",
                ["Repeated", "Repeated", "Different"],
            ),
        )


if __name__ == "__main__":
    unittest.main()
