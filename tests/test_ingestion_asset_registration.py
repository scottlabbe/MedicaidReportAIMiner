"""Phase 1 regression tests: every ingestion path registers the PDF it uses.

These tests use a mocked session; the ledger queries themselves are covered by
``scripts.pdf_assets verify`` against the real database.
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import fitz

from services.ingestion_service import IngestionAction, IngestionService, PDFMetadata
from services.pdf_assets.registration import AssetVersionConflict
from services.pdf_assets.resolution import AssetIntegrityError, resolve_report_pdf
from services.pdf_assets.storage import canonical_storage_key


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _pdf_bytes(text: str) -> bytes:
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), text)
    data = document.tobytes()
    document.close()
    return data


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _metadata(data: bytes, filename: str = "report.pdf") -> PDFMetadata:
    return PDFMetadata(
        filename=filename,
        file_size=len(data),
        file_hash=_sha(data),
        content_hash="c" * 64,
        page_count=1,
        raw_text="Medicaid audit text " * 20,
        raw_bytes=data,
    )


def _report(**values) -> SimpleNamespace:
    defaults = dict(
        id=7,
        file_hash=None,
        content_sha256="c" * 64,
        pdf_storage_path="",
        original_filename="report.pdf",
        original_report_source_url="https://example.gov/report.pdf",
        has_summary=True,
        has_embeddings=True,
        status="completed",
        hidden=False,
        lifecycle_status="active",
        pages=1,
    )
    defaults.update(values)
    return SimpleNamespace(**defaults)


def _link(raw_sha256: str) -> SimpleNamespace:
    asset = SimpleNamespace(
        id="asset-1",
        raw_sha256=raw_sha256,
        byte_size=0,
        storage_key=canonical_storage_key(raw_sha256),
    )
    return SimpleNamespace(asset=asset, review_status="verified")


class EnsurePdfStoredTests(unittest.TestCase):
    def setUp(self):
        self.session = MagicMock()
        self.service = IngestionService(self.session)
        self.data = _pdf_bytes("Medicaid audit")
        self.metadata = _metadata(self.data)

    def _ensure(self, report, link=None, asset=object()):
        register = MagicMock(return_value=(asset, None, canonical_storage_key(self.metadata.file_hash)))
        with patch("services.pdf_assets.resolution.active_primary_link", return_value=link), \
                patch("services.pdf_assets.registration.register_report_pdf", register):
            self.service._ensure_pdf_stored(report, self.metadata)
        return register

    def test_legacy_file_no_longer_skips_registration(self):
        report = _report(file_hash=self.metadata.file_hash, pdf_storage_path="storage/pdfs/old.pdf")
        register = self._ensure(report)
        register.assert_called_once()
        self.assertEqual(report.pdf_storage_path, canonical_storage_key(self.metadata.file_hash))

    def test_same_bytes_as_active_asset_is_idempotent(self):
        report = _report(file_hash=None)
        register = self._ensure(report, link=_link(self.metadata.file_hash))
        register.assert_called_once()

    def test_different_bytes_from_active_asset_conflict_before_any_write(self):
        report = _report(file_hash=self.metadata.file_hash)
        with self.assertRaises(AssetVersionConflict):
            register = MagicMock()
            with patch("services.pdf_assets.resolution.active_primary_link", return_value=_link("a" * 64)), \
                    patch("services.pdf_assets.registration.register_report_pdf", register):
                self.service._ensure_pdf_stored(report, self.metadata)
        register.assert_not_called()

    def test_unlinked_report_requires_exact_raw_hash(self):
        for recorded in (None, "b" * 64):
            with self.subTest(recorded=recorded):
                register = MagicMock()
                with self.assertRaises(AssetVersionConflict) as raised, \
                        patch("services.pdf_assets.resolution.active_primary_link", return_value=None), \
                        patch("services.pdf_assets.registration.register_report_pdf", register):
                    self.service._ensure_pdf_stored(_report(file_hash=recorded), self.metadata)
                register.assert_not_called()
                self.assertIn("needs review", str(raised.exception))

    def test_missing_ledger_tables_fail_ingestion(self):
        report = _report(file_hash=self.metadata.file_hash)
        with self.assertRaises(RuntimeError):
            self._ensure(report, asset=None)


class IngestPdfPathTests(unittest.TestCase):
    def setUp(self):
        self.session = MagicMock()
        self.service = IngestionService(self.session)
        self.data = _pdf_bytes("Medicaid audit")
        self.metadata = _metadata(self.data)
        self.service.extract_pdf_metadata = MagicMock(return_value=self.metadata)
        self.service._acquire_ingestion_lock = MagicMock()
        self.service.run_summary_extraction = MagicMock(return_value=True)
        self.service.run_embedding_generation = MagicMock(return_value=True)
        self.service._set_publish_state = MagicMock()

    def test_new_report_is_registered_before_pipelines(self):
        report = _report(file_hash=self.metadata.file_hash, has_summary=False, has_embeddings=False)
        order = []
        self.service.find_existing_report = MagicMock(return_value=None)
        self.service.get_or_create_report = MagicMock(return_value=(report, True))
        self.service._ensure_pdf_stored = MagicMock(side_effect=lambda *a, **k: order.append("register"))
        self.service.run_summary_extraction.side_effect = lambda *a, **k: order.append("summary") or True
        self.service.run_embedding_generation.side_effect = lambda *a, **k: order.append("embed") or True
        result = self.service.ingest_pdf(io.BytesIO(self.data), "report.pdf")
        self.assertTrue(result.success)
        self.assertEqual(order, ["register", "summary", "embed"])

    def test_reprocess_with_other_bytes_fails_without_quarantine_or_pipelines(self):
        report = _report(file_hash="a" * 64)
        self.service.find_existing_report = MagicMock(return_value=report)
        self.service.get_or_create_report = MagicMock(return_value=(report, False))
        with patch("services.pdf_assets.resolution.active_primary_link", return_value=_link("a" * 64)):
            result = self.service.ingest_pdf(io.BytesIO(self.data), "report.pdf", force_update=True)
        self.assertFalse(result.success)
        self.assertEqual(result.report_id, report.id)
        self.assertIn("needs review", result.error_message)
        self.service.run_summary_extraction.assert_not_called()
        self.service.run_embedding_generation.assert_not_called()
        self.session.rollback.assert_called()
        self.assertEqual((report.status, report.hidden, report.lifecycle_status), ("completed", False, "active"))

    def test_reprocess_targets_the_report_even_when_asset_hash_differs_from_record(self):
        # Changed-source reports: the registered asset is not the file first ingested.
        report = _report(file_hash="b" * 64, content_sha256="d" * 64)
        self.session.get.return_value = report
        self.service.find_existing_report = MagicMock()
        self.service.get_or_create_report = MagicMock()
        register = MagicMock(return_value=(object(), None, canonical_storage_key(self.metadata.file_hash)))
        with patch(
            "services.pdf_assets.resolution.active_primary_link",
            return_value=_link(self.metadata.file_hash),
        ), patch("services.pdf_assets.registration.register_report_pdf", register):
            result = self.service.ingest_pdf(
                io.BytesIO(self.data), "report.pdf", force_update=True, target_report_id=report.id
            )
        self.assertTrue(result.success)
        self.assertEqual(result.report_id, report.id)
        self.service.find_existing_report.assert_not_called()
        self.service.get_or_create_report.assert_not_called()
        register.assert_called_once()
        self.service.run_summary_extraction.assert_called_once()

    def test_reprocess_of_missing_report_fails_cleanly(self):
        self.session.get.return_value = None
        result = self.service.ingest_pdf(io.BytesIO(self.data), "report.pdf", target_report_id=999)
        self.assertFalse(result.success)
        self.assertIn("999", result.error_message)
        self.service.run_summary_extraction.assert_not_called()

    def test_duplicate_with_other_bytes_is_skipped_with_a_warning(self):
        report = _report(file_hash="a" * 64)
        self.service.find_existing_report = MagicMock(return_value=report)
        with patch("services.pdf_assets.resolution.active_primary_link", return_value=_link("a" * 64)):
            result = self.service.ingest_pdf(io.BytesIO(self.data), "report.pdf")
        self.assertTrue(result.success)
        self.assertEqual(result.action_taken, IngestionAction.SKIP_DUPLICATE)
        self.assertIn("needs review", result.warning)
        self.service.run_summary_extraction.assert_not_called()

    def test_duplicate_without_asset_registers_matching_bytes(self):
        report = _report(file_hash=self.metadata.file_hash)
        self.service.find_existing_report = MagicMock(return_value=report)
        self.service._ensure_pdf_stored = MagicMock()
        result = self.service.ingest_pdf(io.BytesIO(self.data), "report.pdf")
        self.assertTrue(result.success)
        self.service._ensure_pdf_stored.assert_called_once_with(report, self.metadata)

    def test_complete_missing_pipelines_registers_through_the_same_guard(self):
        report = _report(file_hash="a" * 64, has_summary=False)
        self.session.query.return_value.get.return_value = report
        with patch("services.pdf_assets.resolution.active_primary_link", return_value=_link("a" * 64)):
            result = self.service.complete_missing_pipelines(report.id, self.data, raw_text="text")
        self.assertFalse(result.success)
        self.assertIn("needs review", result.error_message)
        self.service.run_summary_extraction.assert_not_called()


class ResolverTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.data = _pdf_bytes("Registered asset")
        self.sha = _sha(self.data)
        self.link = _link(self.sha)
        self.link.asset.byte_size = len(self.data)
        path = self.root / self.link.asset.storage_key
        path.parent.mkdir(parents=True)
        path.write_bytes(self.data)
        self.legacy = _pdf_bytes("Legacy copy")
        (self.root / "storage/pdfs").mkdir(parents=True)
        (self.root / "storage/pdfs" / ("c" * 64 + ".pdf")).write_bytes(self.legacy)

    def tearDown(self):
        self.temporary.cleanup()

    def _resolve(self, report, link):
        with patch("services.pdf_assets.resolution.active_primary_link", return_value=link):
            return resolve_report_pdf(report, project_root=self.root)

    def test_active_asset_wins_over_legacy_paths(self):
        resolved = self._resolve(_report(pdf_storage_path="storage/pdfs/" + "c" * 64 + ".pdf"), self.link)
        self.assertEqual(resolved.source, "asset")
        self.assertEqual(resolved.raw_bytes, self.data)
        self.assertEqual(resolved.asset_uid, "asset-1")

    def test_altered_or_missing_asset_is_an_error_not_a_fallback(self):
        path = self.root / self.link.asset.storage_key
        path.write_bytes(self.data + b"%tampered")
        with self.assertRaises(AssetIntegrityError):
            self._resolve(_report(), self.link)
        path.unlink()
        with self.assertRaises(AssetIntegrityError):
            self._resolve(_report(), self.link)

    def test_unlinked_report_reads_valid_legacy_file_read_only(self):
        resolved = self._resolve(_report(), None)
        self.assertEqual(resolved.source, "legacy")
        self.assertFalse(resolved.is_registered)
        self.assertEqual(resolved.raw_sha256, _sha(self.legacy))

    def test_invalid_or_escaping_legacy_paths_are_ignored(self):
        (self.root / "storage/pdfs/fake.pdf").write_text("<html>not a pdf</html>")
        report = _report(pdf_storage_path="storage/pdfs/fake.pdf", content_sha256=None)
        self.assertIsNone(self._resolve(report, None))
        report = _report(pdf_storage_path="../outside.pdf", content_sha256=None)
        self.assertIsNone(self._resolve(report, None))

    def test_legacy_helpers_delegate_to_the_resolver(self):
        from utils import pdf_storage

        resolved = SimpleNamespace(raw_bytes=b"%PDF")
        with patch("services.pdf_assets.resolution.resolve_report_pdf", return_value=resolved):
            self.assertEqual(pdf_storage.load_pdf_bytes(_report()), b"%PDF")
            self.assertTrue(pdf_storage.has_stored_pdf(_report()))
        with patch(
            "services.pdf_assets.resolution.resolve_report_pdf",
            side_effect=AssetIntegrityError("bad"),
        ):
            self.assertFalse(pdf_storage.has_stored_pdf(_report()))
            with self.assertRaises(AssetIntegrityError):
                pdf_storage.load_pdf_bytes(_report())


class StaticGuardTests(unittest.TestCase):
    """Only registration code may point a report at a stored PDF."""

    ALLOWED = {
        "services/pdf_assets/registration.py",
        "services/ingestion_service.py",
        "scripts/backfill_pdf_storage.py",
    }

    def test_pdf_storage_path_is_only_set_after_registration(self):
        pattern = re.compile(r"\.pdf_storage_path\s*=(?!=)")
        offenders = []
        for folder in ("app", "services", "scripts", "utils"):
            for path in (PROJECT_ROOT / folder).rglob("*.py"):
                relative = path.relative_to(PROJECT_ROOT).as_posix()
                text = path.read_text("utf-8")
                for match in pattern.finditer(text):
                    if relative not in self.ALLOWED:
                        offenders.append(relative)
                        continue
                    if relative == "services/pdf_assets/registration.py":
                        continue  # the registration function itself
                    preceding = text[max(0, match.start() - 1500):match.start()]
                    if "register_report_pdf(" not in preceding:
                        offenders.append(relative)
        self.assertEqual(offenders, [])

    def test_no_legacy_pdf_writer_remains(self):
        from utils import pdf_storage

        self.assertFalse(hasattr(pdf_storage, "save_pdf_bytes"))


if __name__ == "__main__":
    unittest.main()
