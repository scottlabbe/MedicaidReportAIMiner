import unittest

from utils.entity_updates import normalize_text_rows, plan_reconciliation


class EntityUpdateTests(unittest.TestCase):
    def test_normalizes_string_and_object_rows(self):
        rows = normalize_text_rows(
            [" First ", {"id": "7", "finding_text": " Second ", "score": 4}, ""],
            "finding_text",
            extra_keys=("score",),
        )

        self.assertEqual(rows, [
            {"id": None, "finding_text": "First"},
            {"id": 7, "finding_text": "Second", "score": 4},
        ])

    def test_ids_preserve_rows_and_make_deletions_explicit(self):
        plan = plan_reconciliation(
            [10, 11, 12],
            [
                {"id": 12, "text": "Moved"},
                {"id": 10, "text": "Edited"},
                {"id": None, "text": "New"},
            ],
        )

        self.assertEqual([item[0] for item in plan.updates], [12, 10])
        self.assertEqual(plan.creates, ({"id": None, "text": "New"},))
        self.assertEqual(plan.deletes, (11,))

    def test_legacy_payload_matches_existing_rows_by_position(self):
        plan = plan_reconciliation(
            [10, 11],
            [{"id": None, "text": "Edited"}, {"id": None, "text": "Same"}],
        )

        self.assertEqual([item[0] for item in plan.updates], [10, 11])
        self.assertEqual(plan.creates, ())
        self.assertEqual(plan.deletes, ())

    def test_unknown_or_duplicate_ids_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown row ID"):
            plan_reconciliation([1], [{"id": 2, "text": "Wrong report"}])

        with self.assertRaisesRegex(ValueError, "duplicate row IDs"):
            plan_reconciliation(
                [1],
                [{"id": 1, "text": "One"}, {"id": 1, "text": "Again"}],
            )


if __name__ == "__main__":
    unittest.main()
