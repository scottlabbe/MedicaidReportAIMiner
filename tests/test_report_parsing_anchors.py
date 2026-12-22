"""Matching stored entities to source passages, and applying reviewed anchors."""

import json
import unittest

from services.report_parsing import jobs
from services.report_parsing.anchoring import anchor_problems, apply_anchors, propose_anchors
from services.report_parsing.anchors import ReportMatcher, quantities, same_quantity
from tests import test_report_parsing_jobs as support
from tests.report_parsing_support import LocalPostgres, migration_statements, postgres_bin


def setUpModule():
    if postgres_bin():
        support.DATABASE = LocalPostgres()
        unittest.addModuleCleanup(support.DATABASE.stop)


def block(index, text, page=1, heading=(), label="text", layer="body"):
    return {
        "block_ref": f"#/texts/{index}", "text": text, "page": page, "page_end": page, "bbox": [1, 2, 3, 4],
        "heading_path": list(heading), "label": label, "content_layer": layer, "table_id": None,
    }


FILLER = [
    block(100 + n, text, page=20 + n)
    for n, text in enumerate([
        "The agency administers the program under a federally approved state plan.",
        "Auditors interviewed staff and reviewed policies, contracts, and prior reports.",
        "Managed care organizations receive a fixed monthly payment for every enrollee.",
        "This audit followed generally accepted government auditing standards.",
        "Eligibility is redetermined annually using electronic data sources.",
    ])
]


class QuantityTests(unittest.TestCase):
    def same(self, stated, source):
        return same_quantity(quantities(stated)[0], quantities(source)[0])

    def test_rounded_amounts_match_and_different_ones_do_not(self):
        self.assertTrue(self.same("$38.4 million", "$38,412,906"))
        self.assertTrue(self.same("over 21,000 enrollees", "21,362"))
        self.assertTrue(self.same("26%", "26.4 percent"))
        self.assertTrue(self.same("1,030 payments", "1,030"))
        self.assertFalse(self.same("$38.4 million", "$39,412,906"))
        self.assertFalse(self.same("21,000 enrollees", "21,362"))
        self.assertFalse(self.same("26%", "$26"))
        self.assertFalse(self.same("5.2%", "26.4%"))

    def test_second_half_of_a_year_range_is_not_a_number(self):
        self.assertEqual([q.text for q in quantities("fiscal year 2018–19")], ["2018"])


class MatcherTests(unittest.TestCase):
    def match(self, text, kind, *blocks):
        return ReportMatcher([*blocks, *FILLER]).match(text, kind)

    def test_paraphrased_finding_finds_its_passage(self):
        result = self.match(
            "Agency paid $38.4 million for members living in other states", "finding",
            block(1, "The agency paid an estimated $38,412,906 in capitation for members who lived in other states.", 7),
            block(2, "Members in other states may receive notices by mail.", 3),
        )
        self.assertEqual((result["status"], result["passages"][0]["page"]), ("strong", 7))
        self.assertEqual(result["quantities"], [{"text": "$38.4 million", "found": "cited"}])

    def test_finding_that_joins_two_points_cites_both(self):
        result = self.match(
            "Duplicate claims totaled $4,120,551; background checks were missing for 17 caregivers", "finding",
            block(1, "Duplicate claims totaled $4,120,551 during the period.", 5),
            block(2, "Background checks were missing for 17 caregivers.", 9),
        )
        self.assertEqual({p["page"] for p in result["passages"]}, {5, 9})

    def test_recommendation_is_preferred_to_the_agency_response(self):
        text = "Regularly monitor incentive funds to ensure efficient use"
        result = self.match(
            text, "recommendation",
            block(1, "LDH Response: LDH agreed with this recommendation and will regularly monitor incentive funds to ensure efficient use.", 31),
            block(2, "Recommendation 5: LDH should regularly monitor incentive funds to ensure efficient use.", 25),
        )
        self.assertEqual(result["passages"][0]["page"], 25)

    def test_unsupported_entity_stays_unanchored_and_its_number_is_reported(self):
        result = self.match("Hospice owners falsified 1,366 burial vouchers", "finding")
        self.assertEqual(result["status"], "unanchored")
        self.assertEqual(result["quantities"], [{"text": "1,366", "found": "not_found"}])

    def test_furniture_and_contents_are_never_cited(self):
        text = "Provider screening was incomplete"
        result = self.match(
            text, "finding", block(1, text, layer="furniture"), block(2, text, label="document_index")
        )
        self.assertEqual(result["status"], "unanchored")


class AnchoringTests(support.DatabaseCase):
    def setUp(self):
        super().setUp()
        self.enqueue()
        self.drain()
        self.database.execute(
            "INSERT INTO findings (report_id, finding_text) VALUES (1, 'Total $5'), (1, 'Ghost caregivers billed $9,413,220')"
        )
        self.database.execute("INSERT INTO recommendations (report_id, recommendation_text) VALUES (1, 'Total $5')")

    def anchors(self):
        return self.database.execute("SELECT * FROM entity_anchors ORDER BY entity_type, entity_id")

    def test_dry_run_writes_no_rows_and_apply_is_idempotent(self):
        before = self.database.snapshot()
        run = propose_anchors(self.session, root=self.root)
        self.assertEqual(run["status"], {"strong": 2, "unanchored": 1})
        self.assertEqual(run["numbers_not_in_source"][0]["numbers"], ["$9,413,220"])
        self.assertEqual(self.anchors(), [])
        self.assertEqual(apply_anchors(self.session, run["run_uid"], root=self.root)["written"], 3)
        rows = self.anchors()
        self.assertEqual(apply_anchors(self.session, run["run_uid"], root=self.root)["written"], 0)
        self.assertEqual(self.anchors(), rows)
        self.assertEqual(self.database.snapshot(), before)
        self.assertEqual(anchor_problems(self.session, self.root), {})
        found = {row["anchor_status"]: row for row in rows}
        self.assertEqual((found["strong"]["block_ref"], found["strong"]["page"]), ("#/tables/0", 1))
        self.assertIsNone(found["unanchored"]["block_ref"])
        self.assertIsNone(found["unanchored"]["anchor_text"])

    def test_changed_entity_or_proposal_is_refused(self):
        run = propose_anchors(self.session, root=self.root)
        path = self.root / run["proposal"]
        original = path.read_text()
        path.write_text(original.replace('"strong"', '"likely"', 1))
        with self.assertRaisesRegex(jobs.ProposalError, "changed after it was written"):
            apply_anchors(self.session, run["run_uid"], root=self.root)
        path.write_text(original)
        self.database.execute("UPDATE findings SET finding_text = 'Total $6' WHERE finding_text = 'Total $5'")
        with self.assertRaisesRegex(jobs.ProposalError, "1 entities"):
            apply_anchors(self.session, run["run_uid"], root=self.root)
        self.assertEqual(self.anchors(), [])

    def test_verification_reports_changed_and_deleted_entities(self):
        run = propose_anchors(self.session, root=self.root)
        apply_anchors(self.session, run["run_uid"], root=self.root)
        self.database.execute("UPDATE findings SET finding_text = 'Total $6' WHERE finding_text = 'Total $5'")
        self.database.execute("DELETE FROM recommendations")
        problems = anchor_problems(self.session, self.root)
        self.assertEqual({name: len(items) for name, items in problems.items()},
                         {"entity_text_changed": 1, "entity_missing": 1})

    def test_only_locations_and_a_short_excerpt_reach_the_database(self):
        run = propose_anchors(self.session, root=self.root)
        apply_anchors(self.session, run["run_uid"], root=self.root)
        for row in self.anchors():
            self.assertLessEqual(len(row["anchor_text"] or ""), 300)
            self.assertNotIn('"text": "Total', json.dumps([row["supporting"], row["candidates"]]))

    def test_migration_can_run_again(self):
        run = propose_anchors(self.session, root=self.root)
        apply_anchors(self.session, run["run_uid"], root=self.root)
        before = self.anchors()
        for statement in migration_statements("add_source_anchors"):
            self.database.execute(statement)
        self.assertEqual(self.anchors(), before)


if __name__ == "__main__":
    unittest.main()
