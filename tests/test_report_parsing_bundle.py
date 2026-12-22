from pathlib import Path
import tempfile
import unittest
import uuid

from services.report_parsing.bundle import (
    BundleError,
    BundlePaths,
    bundle_directories,
    check_members,
    finalize,
    pdf_files,
    sweep_staging,
    verify_bundle,
    write_manifest,
)
from tests.report_parsing_support import write_members


class BundleTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.parse_uid = str(uuid.uuid4())
        self.paths = BundlePaths(self.root, str(uuid.uuid4()))
        self.staging = self.paths.staging(self.parse_uid, 1)
        self.staging.mkdir(parents=True)
        write_members(self.staging, 2)

    def _finalize(self):
        digest = write_manifest(self.staging, check_members(self.staging, 2), {"parse_uid": self.parse_uid})
        finalize(self.staging, self.paths.final)
        return digest

    def test_finalized_bundle_verifies_and_staging_is_gone(self):
        digest = self._finalize()
        self.assertFalse(self.staging.exists())
        self.assertEqual(
            verify_bundle(self.paths.final, manifest_sha256=digest, identity={"parse_uid": self.parse_uid}), []
        )
        self.assertEqual(bundle_directories(self.root), [self.paths.storage_key])

    def test_changed_missing_and_extra_files_are_detected(self):
        self._finalize()
        (self.paths.final / "document.txt").write_text("[page 1]\n\nTotal $6\n")  # same size
        (self.paths.final / "pages/0002.md").unlink()
        (self.paths.final / "notes.txt").write_text("x")
        self.assertEqual(
            verify_bundle(self.paths.final),
            ["missing file: pages/0002.md", "unlisted file: notes.txt", "changed file: document.txt"],
        )

    def test_changed_manifest_and_wrong_identity_are_detected(self):
        digest = self._finalize()
        manifest = self.paths.final / "manifest.json"
        manifest.write_text(manifest.read_text() + "\n")
        self.assertIn("manifest hash differs from the recorded hash",
                      verify_bundle(self.paths.final, manifest_sha256=digest))
        self.assertIn("manifest parse_uid", verify_bundle(self.paths.final, identity={"parse_uid": "other"})[0])
        manifest.write_text("[]")
        self.assertIn("manifest cannot be read", verify_bundle(self.paths.final)[0])

    def test_existing_bundle_is_never_overwritten(self):
        self._finalize()
        again = self.paths.staging(self.parse_uid, 2)
        again.mkdir(parents=True)
        write_members(again, 2)
        write_manifest(again, check_members(again, 2), {})
        with self.assertRaises(BundleError) as caught:
            finalize(again, self.paths.final)
        self.assertEqual(caught.exception.error_class, "orphan_bundle")
        self.assertEqual(verify_bundle(self.paths.final), [])

    def test_incomplete_or_unexpected_output_is_rejected(self):
        cases = {
            "missing single file": lambda: (self.staging / "document.md").unlink(),
            "missing page": lambda: (self.staging / "pages/0002.md").unlink(),
            "missing crop": lambda: (self.staging / "tables/t0001-p0001.png").unlink(),
            "pdf": lambda: (self.staging / "tables/t0001.pdf").write_bytes(b"%PDF"),
            "symlink": lambda: (self.staging / "link").symlink_to("document.md"),
        }
        for name, damage in cases.items():
            with self.subTest(name):
                for path in sorted(self.staging.rglob("*"), reverse=True):
                    path.unlink() if path.is_symlink() or path.is_file() else path.rmdir()
                write_members(self.staging, 2)
                damage()
                with self.assertRaises(BundleError):
                    check_members(self.staging, 2)
                self.assertFalse(self.paths.final.exists())

    def test_sweep_keeps_live_attempts_and_ignores_other_directories(self):
        other = self.staging.parent / "keep-me"
        other.mkdir()
        self.assertEqual(sweep_staging(self.root, {self.parse_uid}), [])
        self.assertEqual(sweep_staging(self.root, set()), [f"{self.parse_uid}-a1"])
        self.assertTrue(other.is_dir())

    def test_pdf_files_and_unsafe_ids(self):
        (self.staging / "x.PDF").write_bytes(b"")
        self.assertEqual(len(pdf_files(self.root)), 1)
        with self.assertRaises(ValueError):
            BundlePaths(self.root, "../assets")


if __name__ == "__main__":
    unittest.main()
