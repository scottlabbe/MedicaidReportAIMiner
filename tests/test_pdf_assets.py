from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

import fitz

from services.pdf_assets.inventory import (
    build_inventory,
    create_inventory_run,
    scan_pdf_candidates,
)
from services.pdf_assets.storage import canonical_storage_key, store_validated_pdf
from services.pdf_assets.validation import validate_pdf_bytes, validate_pdf_path
from scripts.recover_pdf_assets import evaluate_source
from scripts.review_pdf_sources import identity_evidence
from scripts.apply_pdf_recovery_decisions import _proposal_action


def make_pdf(text: str = "Medicaid audit report") -> bytes:
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), text)
    raw_bytes = document.tobytes()
    document.close()
    return raw_bytes


def report_row(
    report_id: int,
    raw_bytes: bytes,
    *,
    pdf_storage_path: str = "",
    content_sha256: str | None = None,
):
    validation = validate_pdf_bytes(raw_bytes)
    return SimpleNamespace(
        id=report_id,
        source_uid=uuid.uuid4(),
        report_title=f"Report {report_id}",
        hidden=False,
        lifecycle_status="active",
        original_report_source_url=f"https://example.test/{report_id}",
        pdf_storage_path=pdf_storage_path,
        file_hash=validation.raw_sha256,
        content_sha256=content_sha256,
        file_size_bytes=len(raw_bytes),
    )


class PDFValidationTests(unittest.TestCase):
    def test_valid_pdf_records_byte_and_text_identity(self):
        raw_bytes = make_pdf("A traceable Medicaid finding")
        result = validate_pdf_bytes(raw_bytes)

        self.assertTrue(result.is_valid_pdf)
        self.assertEqual(result.raw_sha256, hashlib.sha256(raw_bytes).hexdigest())
        self.assertEqual(result.page_count, 1)
        self.assertGreater(result.extractable_text_chars, 0)
        self.assertEqual(len(result.text_sha256), 64)

    def test_html_with_pdf_extension_is_rejected(self):
        result = validate_pdf_bytes(b"<!doctype html><html>not a report</html>")

        self.assertFalse(result.is_valid_pdf)
        self.assertEqual(result.validation_status, "invalid_format")
        self.assertEqual(result.media_type, "text/html")


class PDFStorageTests(unittest.TestCase):
    def setUp(self):
        from tempfile import TemporaryDirectory

        self.temporary_directory = TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)

    def tearDown(self):
        self.temporary_directory.cleanup()

    def test_storage_uses_raw_hash_and_is_idempotent(self):
        raw_bytes = make_pdf()
        validation = validate_pdf_bytes(raw_bytes)

        storage_key = store_validated_pdf(raw_bytes, validation, self.root)
        second_key = store_validated_pdf(raw_bytes, validation, self.root)

        self.assertEqual(storage_key, canonical_storage_key(validation.raw_sha256))
        self.assertEqual(second_key, storage_key)
        self.assertEqual((self.root / storage_key).read_bytes(), raw_bytes)

    def test_storage_refuses_invalid_content(self):
        with self.assertRaisesRegex(ValueError, "non-verified PDF"):
            store_validated_pdf(b"<html>wrong content</html>", project_root=self.root)


class PDFInventoryTests(unittest.TestCase):
    def setUp(self):
        from tempfile import TemporaryDirectory

        self.temporary_directory = TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        (self.root / "storage/missing").mkdir(parents=True)

    def tearDown(self):
        self.temporary_directory.cleanup()

    def test_exact_raw_hash_recovers_report_from_messy_folder(self):
        raw_bytes = make_pdf("Exact local match")
        source = self.root / "storage/missing/human-readable-name.pdf"
        source.write_bytes(raw_bytes)
        reports = [report_row(7, raw_bytes)]

        files = scan_pdf_candidates(project_root=self.root)
        inventory = build_inventory(reports, files, project_root=self.root)
        row = inventory["reports"][0]

        self.assertEqual(row["status"], "recoverable_raw")
        self.assertEqual(row["proposed_action"], "copy_and_link")
        self.assertEqual(row["selected_path"], "storage/missing/human-readable-name.pdf")

    def test_filename_alone_never_links_a_report(self):
        expected_bytes = make_pdf("Expected report")
        wrong_bytes = make_pdf("Different report")
        (self.root / "storage/missing/expected-name.pdf").write_bytes(wrong_bytes)
        reports = [report_row(8, expected_bytes)]

        files = scan_pdf_candidates(project_root=self.root)
        inventory = build_inventory(reports, files, project_root=self.root)

        self.assertEqual(inventory["reports"][0]["status"], "missing")
        self.assertEqual(inventory["files"][0]["inventory_status"], "unlinked_valid")

    def test_invalid_linked_file_is_explicit(self):
        raw_bytes = b"<html>landing page</html>"
        linked = self.root / "storage/pdfs/not-really.pdf"
        linked.parent.mkdir(parents=True)
        linked.write_bytes(raw_bytes)
        report = SimpleNamespace(
            id=9,
            source_uid=uuid.uuid4(),
            report_title="Invalid legacy file",
            hidden=False,
            lifecycle_status="active",
            original_report_source_url="https://example.test/9",
            pdf_storage_path="storage/pdfs/not-really.pdf",
            file_hash=hashlib.sha256(raw_bytes).hexdigest(),
            content_sha256=None,
            file_size_bytes=len(raw_bytes),
        )

        files = scan_pdf_candidates(project_root=self.root)
        inventory = build_inventory([report], files, project_root=self.root)

        self.assertEqual(inventory["reports"][0]["status"], "invalid_linked")
        self.assertEqual(inventory["files"][0]["inventory_status"], "invalid")

    def test_dry_run_manifests_are_machine_readable_and_idempotent(self):
        raw_bytes = make_pdf("Manifest test")
        (self.root / "storage/missing/report.pdf").write_bytes(raw_bytes)
        report = report_row(10, raw_bytes)
        first_run_uid = str(uuid.uuid4())
        second_run_uid = str(uuid.uuid4())

        first = create_inventory_run(
            [report], mode="dry_run", project_root=self.root, run_uid=first_run_uid
        )
        second = create_inventory_run(
            [report], mode="dry_run", project_root=self.root, run_uid=second_run_uid
        )
        run_dir = self.root / first["summary"]["run_directory"]
        proposals = [
            json.loads(line)
            for line in (run_dir / "proposals.jsonl").read_text("utf-8").splitlines()
        ]

        self.assertEqual(first["summary"]["report_status_counts"], second["summary"]["report_status_counts"])
        self.assertEqual(len(proposals), 1)
        self.assertEqual(proposals[0]["report_id"], 10)
        self.assertEqual(
            validate_pdf_path(self.root / proposals[0]["selected_path"]).raw_sha256,
            proposals[0]["selected_raw_sha256"],
        )

    def test_run_uid_cannot_be_overwritten(self):
        raw_bytes = make_pdf("Immutable run")
        (self.root / "storage/missing/report.pdf").write_bytes(raw_bytes)
        report = report_row(11, raw_bytes)
        run_uid = str(uuid.uuid4())
        create_inventory_run(
            [report], mode="dry_run", project_root=self.root, run_uid=run_uid
        )

        with self.assertRaisesRegex(FileExistsError, "immutable"):
            create_inventory_run(
                [report], mode="dry_run", project_root=self.root, run_uid=run_uid
            )

    def test_verified_asset_link_is_authoritative_over_historical_hash(self):
        historical = make_pdf("Historical rendering")
        official = make_pdf("Current official rendering")
        validation = validate_pdf_bytes(official)
        storage_key = store_validated_pdf(official, validation, self.root)
        report = report_row(12, historical)
        asset = SimpleNamespace(
            id=uuid.uuid4(),
            raw_sha256=validation.raw_sha256,
            storage_key=storage_key,
            validation_status="verified_pdf",
        )
        report.asset_links = [SimpleNamespace(
            is_primary=True,
            review_status="verified",
            superseded_at=None,
            link_basis="source_url",
            asset=asset,
        )]

        files = scan_pdf_candidates(project_root=self.root)
        inventory = build_inventory([report], files, project_root=self.root)

        self.assertEqual(inventory["reports"][0]["status"], "verified_asset")
        self.assertEqual(inventory["reports"][0]["proposed_action"], "none")


class PDFSourceRecoveryTests(unittest.TestCase):
    def _report(self, raw_bytes: bytes) -> dict:
        validation = validate_pdf_bytes(raw_bytes)
        return {
            "report_id": 42,
            "report_source_uid": str(uuid.uuid4()),
            "report_title": "Recovery test",
            "source_url": "https://example.test/report",
            "database_raw_sha256": validation.raw_sha256,
            "database_text_sha256": validation.text_sha256,
            "database_file_size": validation.byte_size,
        }

    def test_exact_source_bytes_are_automatically_recoverable(self):
        raw_bytes = make_pdf("Exact source recovery")
        report = self._report(raw_bytes)

        with patch(
            "scripts.recover_pdf_assets._download_pdf",
            return_value=(raw_bytes, "https://example.test/report.pdf"),
        ):
            result = evaluate_source(report, {})

        self.assertEqual(result["outcome"], "recoverable_raw")
        self.assertEqual(result["resolved_raw_sha256"], report["database_raw_sha256"])

    def test_same_text_different_bytes_is_held_for_review(self):
        original = make_pdf("Same extracted report text")
        revised = original + b"\n% harmless trailing revision\n"
        report = self._report(original)

        with patch(
            "scripts.recover_pdf_assets._download_pdf",
            return_value=(revised, "https://example.test/revised.pdf"),
        ):
            result = evaluate_source(report, {})

        self.assertEqual(result["outcome"], "review_text_match")
        self.assertNotEqual(result["resolved_raw_sha256"], report["database_raw_sha256"])

    def test_changed_source_is_not_silently_linked(self):
        report = self._report(make_pdf("Historical report"))
        changed = make_pdf("Different report at same URL")

        with patch(
            "scripts.recover_pdf_assets._download_pdf",
            return_value=(changed, "https://example.test/changed.pdf"),
        ):
            result = evaluate_source(report, {})

        self.assertEqual(result["outcome"], "source_changed")

    def test_missing_source_url_is_explicit(self):
        report = self._report(make_pdf())
        report["source_url"] = ""

        result = evaluate_source(report, {})

        self.assertEqual(result["outcome"], "no_source_url")

    def test_source_review_confirms_title_from_pdf_text(self):
        raw_bytes = make_pdf("Wisconsin Medicaid Applied Behavior Analysis Audit")
        row = {
            "report_title": "Wisconsin Medicaid Applied Behavior Analysis Audit",
            "source_url": "https://oig.hhs.gov/documents/audit/A-06-23-01002.pdf",
            "resolved_url": "https://oig.hhs.gov/documents/audit/A-06-23-01002.pdf",
        }

        evidence = identity_evidence(row, raw_bytes)

        self.assertTrue(evidence["identity_confirmed"])
        self.assertTrue(evidence["exact_title_match"])

    def test_source_review_uses_original_slug_and_multisegment_report_number(self):
        raw_bytes = make_pdf(
            "OEI-BL-24-00450 Less Than 25 Percent of Medicaid Beneficiaries "
            "With Hepatitis C Received Treatment Within 6 Months"
        )
        row = {
            "report_title": "Report 1eb071c9",
            "source_url": (
                "https://oig.hhs.gov/reports/all/2026/less-than-25-percent-of-"
                "medicaid-beneficiaries-with-hepatitis-c-received-treatment/"
            ),
            "resolved_url": (
                "https://oig.hhs.gov/documents/evaluation/11968/"
                "OEI-BL-24-00450.pdf"
            ),
        }

        evidence = identity_evidence(row, raw_bytes)

        self.assertTrue(evidence["identity_confirmed"])
        self.assertIn("oei-bl-24-00450", evidence["matched_report_numbers"])


class PDFRecoveryDecisionTests(unittest.TestCase):
    def test_existing_hidden_report_is_never_reopened(self):
        self.assertEqual(
            _proposal_action("downloaded", currently_hidden=True, hide_unavailable=True),
            "skip_already_hidden",
        )

    def test_unavailable_report_requires_explicit_hide_policy(self):
        self.assertEqual(
            _proposal_action(
                "no longer available", currently_hidden=False, hide_unavailable=False
            ),
            "no_change",
        )
        self.assertEqual(
            _proposal_action(
                "no longer available", currently_hidden=False, hide_unavailable=True
            ),
            "exclude_unavailable",
        )


if __name__ == "__main__":
    unittest.main()
