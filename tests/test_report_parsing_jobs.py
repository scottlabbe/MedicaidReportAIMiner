"""Queue, service, resolver, and verification against a throwaway PostgreSQL."""

import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch
import uuid

from services.report_parsing import jobs, resolve, service
from services.report_parsing.converter import ConverterError
from services.report_parsing.verification import latest_verification, verify_parses
from tests.report_parsing_support import (
    PROJECT_ROOT,
    FakeConverter,
    LocalPostgres,
    add_report,
    make_pdf,
    migration_statements,
    postgres_bin,
)


DATABASE = None


def setUpModule():
    global DATABASE
    if postgres_bin():
        DATABASE = LocalPostgres()
        unittest.addModuleCleanup(DATABASE.stop)


@unittest.skipUnless(postgres_bin(), "PostgreSQL is not installed locally")
class DatabaseCase(unittest.TestCase):
    def setUp(self):
        self.database = DATABASE
        self.database.reset()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.session = self.database.sessions()
        self.addCleanup(self.session.close)
        self.asset_uid = add_report(self.database, self.root, 1, make_pdf("Audit one", "Page two"))

    def enqueue(self, **target):
        target = target or {"all_assets": True}
        run = jobs.propose(self.session, root=self.root, actor="tester", **target)
        return jobs.apply_proposal(self.session, run["run_uid"], root=self.root, actor="tester")

    def drain(self, *errors, **options):
        converter = options.pop("converter", None) or FakeConverter(*errors)
        self.events = []
        self.converter = converter
        return service.drain(
            self.session, root=self.root, converter=converter, emit=self.events.append, **options
        )

    def parse(self, asset_uid=None):
        return self.database.execute(
            "SELECT * FROM asset_parses WHERE asset_id = :a", {"a": asset_uid or self.asset_uid}
        )[0]

    def expire(self):
        self.database.execute("UPDATE asset_parses SET lease_expires_at = NOW() - interval '1 second' WHERE status = 'running'")


class MigrationTests(DatabaseCase):
    def test_migration_can_run_again_and_keeps_rows(self):
        self.enqueue()
        self.drain()
        before = self.database.execute("SELECT * FROM asset_parses")
        for statement in migration_statements("add_report_parsing"):
            self.database.execute(statement)
        self.assertEqual(self.database.execute("SELECT * FROM asset_parses"), before)

    def test_models_match_the_migrated_columns(self):
        source = (PROJECT_ROOT / "models.py").read_text("utf-8")
        for model, table in (("AssetParse", "asset_parses"), ("AssetDerivative", "asset_derivatives")):
            body = re.search(rf"class {model}\(db\.Model\):(.*?)\nclass ", source, re.S).group(1)
            declared = set(re.findall(r"^    (\w+) = Column\(", body, re.M))
            actual = {
                row["column_name"]
                for row in self.database.execute(
                    "SELECT column_name FROM information_schema.columns WHERE table_name = :t", {"t": table}
                )
            }
            self.assertEqual(declared, actual)


class EnqueueTests(DatabaseCase):
    def test_dry_run_changes_no_rows_and_apply_is_idempotent(self):
        run = jobs.propose(self.session, root=self.root, asset_uid=self.asset_uid, actor="t")
        self.assertEqual(run["actions"], {"enqueue": 1, "retry": 0, "skip": 0})
        self.assertEqual(self.database.execute("SELECT * FROM asset_parses"), [])
        first = jobs.apply_proposal(self.session, run["run_uid"], root=self.root)
        second = jobs.apply_proposal(self.session, run["run_uid"], root=self.root)
        self.assertEqual((first["enqueued"], second["enqueued"], second["unchanged"]), (1, 0, 1))
        self.assertEqual(self.enqueue()["enqueued"], 0)

    def test_shared_asset_gets_one_parse(self):
        data = make_pdf("Shared")
        shared = add_report(self.database, self.root, 2, data)
        self.assertEqual(add_report(self.database, self.root, 3, data, hidden=True), shared)
        run = jobs.propose(self.session, root=self.root, report_id=3)
        self.assertEqual(run["items"][0]["report_ids"], [2, 3])
        self.assertEqual(jobs.apply_proposal(self.session, run["run_uid"], root=self.root)["enqueued"], 1)
        self.drain()
        self.assertEqual(
            resolve.resolve_report_parse(self.session, 2, root=self.root).parse_uid,
            resolve.resolve_report_parse(self.session, 3, root=self.root).parse_uid,
        )

    def test_altered_or_outdated_proposal_is_refused(self):
        run = jobs.propose(self.session, root=self.root, all_assets=True)
        path = self.root / run["proposal"]
        original = path.read_text()
        path.write_text(original.replace('"enqueue"', '"retry"'))
        with self.assertRaisesRegex(jobs.ProposalError, "changed"):
            jobs.apply_proposal(self.session, run["run_uid"], root=self.root)
        path.write_text(original)
        self.database.execute("UPDATE report_asset_links SET review_status = 'provisional'")
        with self.assertRaisesRegex(jobs.ProposalError, "changed after the dry run"):
            jobs.apply_proposal(self.session, run["run_uid"], root=self.root)
        with self.assertRaisesRegex(jobs.ProposalError, "no parse proposal"):
            jobs.apply_proposal(self.session, str(uuid.uuid4()), root=self.root)
        self.assertEqual(self.database.execute("SELECT * FROM asset_parses"), [])

    def test_unverified_targets_are_not_proposed(self):
        self.database.execute("UPDATE document_assets SET validation_status = 'corrupt'")
        with self.assertRaises(jobs.ProposalError):
            jobs.propose(self.session, root=self.root, report_id=1)

    def test_failed_parse_is_retried_once_per_reviewed_run(self):
        self.enqueue()
        self.drain(ConverterError("no_text_layer", "scan"))
        run = jobs.propose(self.session, root=self.root, all_assets=True)
        self.assertEqual(run["actions"]["retry"], 1)
        self.assertEqual(jobs.apply_proposal(self.session, run["run_uid"], root=self.root)["retried"], 1)
        self.drain(ConverterError("no_text_layer", "scan"))
        self.assertEqual(jobs.apply_proposal(self.session, run["run_uid"], root=self.root)["retried"], 0)


class WorkerTests(DatabaseCase):
    def test_parse_is_recorded_and_rerun_does_nothing(self):
        before = self.database.snapshot()
        self.enqueue()
        self.assertEqual(self.drain()["completed"], 1)
        row = self.parse()
        self.assertEqual((row["status"], row["grade"], row["attempt_count"]), ("completed", "pass", 1))
        self.assertEqual(row["image_only_pages"][0]["page"], 2)
        self.assertIsNone(row["locked_by"])
        kinds = self.database.execute("SELECT kind, file_count, status FROM asset_derivatives ORDER BY kind")
        self.assertEqual({k["kind"]: k["file_count"] for k in kinds}, {
            "manifest": 1, "structured_document": 1, "normalized_markdown": 1, "plain_text": 1,
            "block_index": 1, "quality_report": 1, "table_set": 3, "figure_set": 1, "page_markdown": 2,
        })
        self.assertTrue(verify_parses(self.session, root=self.root)["passed"])
        self.assertTrue(latest_verification(self.root)["passed"])

        self.assertEqual(self.enqueue()["unchanged"], 1)
        self.assertEqual(self.drain()["jobs"], 0)
        self.assertEqual(self.converter.jobs, [])
        self.assertEqual(self.parse(), row)
        # Reports, links, RAG rows, embeddings, and visibility are untouched.
        self.assertEqual(self.database.snapshot(), before)

    def test_transient_errors_retry_up_to_the_limit(self):
        self.enqueue()
        totals = self.drain(ConverterError("timeout", "slow"), ConverterError("converter_crash", "gone"))
        self.assertEqual((totals["requeued"], totals["completed"]), (2, 1))
        self.assertEqual(self.parse()["attempt_count"], 3)
        self.assertIsNone(self.parse()["error_class"])

        other = add_report(self.database, self.root, 2, make_pdf("Another"))
        self.enqueue(asset_uid=other)
        self.drain(*[ConverterError("timeout", "slow")] * 5)
        self.assertEqual((self.parse(other)["status"], len(self.converter.jobs)), ("failed", 3))

    def test_permanent_error_is_not_retried(self):
        self.enqueue()
        self.assertEqual(self.drain(ConverterError("no_text_layer", "3 of 4 pages"))["failed"], 1)
        row = self.parse()
        self.assertEqual((row["status"], row["error_class"], row["attempt_count"]), ("failed", "no_text_layer", 1))
        self.assertFalse((self.root / "storage/derivatives" / self.asset_uid).exists())
        with self.assertRaises(resolve.ParseNotAvailable) as caught:
            resolve.resolve_report_parse(self.session, 1, root=self.root)
        self.assertEqual(caught.exception.status, "parse_failed")

    def test_altered_source_fails_before_conversion(self):
        self.enqueue()
        path = next((self.root / "storage/assets").rglob("*.pdf"))
        path.write_bytes(path.read_bytes() + b"\n")
        self.drain()
        self.assertEqual(self.parse()["error_class"], "source_hash_mismatch")
        self.assertEqual(self.converter.jobs, [])

    def test_live_lease_excludes_a_second_worker_and_expired_lease_recovers(self):
        self.enqueue()
        claim = jobs.claim_next(self.session, "worker-a")
        with self.assertRaises(jobs.WorkerBusy):
            jobs.claim_next(self.session, "worker-b")
        self.expire()
        second = jobs.claim_next(self.session, "worker-b")
        self.assertEqual((second.parse_uid, second.attempt), (claim.parse_uid, 2))
        # The first worker can no longer finish or fail the parse.
        with self.assertRaises(jobs.LeaseLost):
            jobs.confirm_lease(self.session, claim)
        with self.assertRaises(jobs.LeaseLost):
            jobs.fail(self.session, claim, "timeout", "late")
        self.assertEqual(self.parse()["locked_by"], "worker-b")

    def test_lease_that_keeps_expiring_ends_as_failed(self):
        self.enqueue()
        for _ in range(3):
            self.assertIsNotNone(jobs.claim_next(self.session, "w"))
            self.expire()
        self.assertIsNone(jobs.claim_next(self.session, "w"))
        self.assertEqual((self.parse()["status"], self.parse()["error_class"]), ("failed", "lease_expired"))

    def test_lease_lost_during_conversion_leaves_no_bundle(self):
        self.enqueue()
        converter = FakeConverter()
        converter.before_reply = lambda _staging: self.expire()
        totals = self.drain(converter=converter, max_jobs=1)
        self.assertEqual(totals["lease_lost"], 1)
        self.assertFalse((self.root / "storage/derivatives" / self.asset_uid).exists())

    def test_crash_between_move_and_record_adopts_the_bundle(self):
        self.enqueue()
        with patch.object(jobs, "complete", side_effect=RuntimeError("connection lost")):
            with self.assertRaisesRegex(RuntimeError, "connection lost"):
                self.drain()
        self.assertEqual(self.parse()["status"], "pending")
        self.assertEqual(self.drain()["completed"], 1)
        self.assertEqual(self.converter.jobs, [])
        self.assertTrue(self.events[0]["adopted"])
        self.assertTrue(verify_parses(self.session, root=self.root)["passed"])

    def test_foreign_bundle_is_reported_and_left_alone(self):
        self.enqueue()
        path = self.root / "storage/derivatives" / self.asset_uid / "docling-pdf-v1"
        path.mkdir(parents=True)
        (path / "manifest.json").write_text('{"members": []}')
        self.drain()
        self.assertEqual(self.parse()["error_class"], "orphan_bundle")
        self.assertEqual((path / "manifest.json").read_text(), '{"members": []}')
        self.assertEqual(len(verify_parses(self.session, root=self.root)["orphan_bundles"]), 1)

    def test_bad_converter_output_and_interrupt_release_the_parse(self):
        self.enqueue()
        converter = FakeConverter()
        converter.before_reply = lambda staging: (staging / "copy.pdf").write_bytes(b"%PDF")
        self.drain(converter=converter, max_jobs=1)
        self.assertEqual((self.parse()["status"], self.parse()["error_class"]), ("pending", "child_protocol"))
        with self.assertRaises(KeyboardInterrupt):
            self.drain(KeyboardInterrupt())
        self.assertEqual(self.parse()["status"], "pending")
        self.assertEqual(list((self.root / "storage/derivatives/.staging").iterdir()), [])

    def test_pin_mismatch_stops_before_any_claim(self):
        self.enqueue()
        converter = FakeConverter()
        converter.ensure_started = lambda: (_ for _ in ()).throw(ConverterError("version_pin_mismatch", "torch"))
        with self.assertRaises(ConverterError):
            self.drain(converter=converter)
        self.assertEqual((self.parse()["status"], self.parse()["attempt_count"]), ("pending", 0))


class ResolveTests(DatabaseCase):
    def status(self, report_id=1):
        return self.database.execute(
            "SELECT parse_inventory_status s FROM report_parse_inventory_v WHERE report_id = :r", {"r": report_id}
        )[0]["s"]

    def test_inventory_statuses(self):
        self.database.execute("INSERT INTO reports (id, source_uid, report_title) VALUES (9, gen_random_uuid(), 'x')")
        self.assertEqual((self.status(9), self.status()), ("no_asset", "not_enqueued"))
        self.enqueue()
        self.assertEqual(self.status(), "parse_pending")
        self.drain()
        self.assertEqual(self.status(), "ok")
        self.database.execute("UPDATE asset_parses SET grade = 'fail'")
        self.assertEqual(self.status(), "parse_review")
        self.database.execute(
            "UPDATE asset_parses SET fail_decision = 'accepted', fail_decided_by = 't', fail_decided_at = NOW()"
        )
        self.assertEqual(self.status(), "ok")

    def test_show_page_includes_table_grade_and_scanned_flag(self):
        self.enqueue()
        self.drain()
        page = resolve.show_report(self.session, 1, root=self.root, page=1)
        self.assertEqual(page["asset_uid"], self.asset_uid)
        self.assertEqual(page["blocks"][0]["table_grade"], "review")
        self.assertEqual(page["blocks"][0]["table_flags"], ["mostly empty grid"])
        self.assertFalse(page["page_is_scanned_image"])
        self.assertTrue(resolve.show_report(self.session, 1, root=self.root, page=2)["page_is_scanned_image"])
        self.assertEqual(
            len(resolve.show_report(self.session, 1, root=self.root, block_ref="#/tables/0")["blocks"]), 1
        )
        with self.assertRaises(LookupError):
            resolve.show_report(self.session, 1, root=self.root, page=3)
        self.assertEqual(resolve.parsing_status(self.session)["table_grades"], {"fail": 0, "pass": 0, "review": 1})

    def test_new_source_version_or_unverified_link_has_no_current_parse(self):
        self.enqueue()
        self.drain()
        self.database.execute("UPDATE report_asset_links SET superseded_at = NOW(), review_status = 'superseded'")
        with self.assertRaises(resolve.ParseNotAvailable) as caught:
            resolve.resolve_report_parse(self.session, 1, root=self.root)
        self.assertEqual(caught.exception.status, "no_asset")

    def test_altered_bundle_is_not_served_and_fails_verification(self):
        self.enqueue()
        self.drain()
        path = self.root / resolve.resolve_report_parse(self.session, 1, root=self.root).storage_key
        (path / "document.md").write_text("# Changed\n")
        with self.assertRaisesRegex(resolve.ParseNotAvailable, "changed file: document.md"):
            resolve.resolve_report_parse(self.session, 1, root=self.root)
        self.assertFalse(verify_parses(self.session, root=self.root, report_id=1)["passed"])

    def test_verification_finds_database_drift(self):
        self.enqueue()
        self.drain()
        for change, expected in (
            ("UPDATE asset_parses SET grade = 'review'", "database grade"),
            ("DELETE FROM asset_derivatives WHERE kind = 'plain_text'", "derivative rows do not match"),
            ("UPDATE document_assets SET validation_status = 'quarantined'", "no longer verified"),
        ):
            self.database.execute(change)
            result = verify_parses(self.session, root=self.root, asset_uid=self.asset_uid)
            self.assertIn(expected, json.dumps(result["failures"]))


if __name__ == "__main__":
    unittest.main()
