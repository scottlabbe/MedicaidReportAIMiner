from hashlib import sha256
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from services.report_parsing import recipe


class RecipeTests(unittest.TestCase):
    def test_production_recipe_reproduces_the_approved_hash(self):
        self.assertEqual(recipe.PRODUCTION_RECIPE.name, "accurate-layout-text")
        self.assertEqual(
            recipe.PRODUCTION_RECIPE.payload("2.150.1")["configuration_sha256"],
            "259d8e04b83fa6e5279aa1a116b76cfabe69822d4a2fe5fb39c0f29281f10f59",
        )
        self.assertEqual(recipe.configuration_sha256(), recipe.APPROVED_CONFIGURATION_SHA256)

    def test_edited_recipe_is_refused(self):
        changed = recipe.Recipe("accurate-layout-text", False, "fast", True)
        with patch.object(recipe, "PRODUCTION_RECIPE", changed):
            with self.assertRaises(recipe.RecipePinError):
                recipe.configuration_sha256()


class EnvironmentTests(unittest.TestCase):
    def test_committed_lockfile_matches_its_pin_and_the_recipe(self):
        data = (recipe.PROJECT_ROOT / recipe.LOCKFILE).read_bytes()
        self.assertEqual(sha256(data).hexdigest(), recipe.ENVIRONMENT_LOCK_SHA256)
        pins = recipe.lockfile_pins(data.decode())
        self.assertEqual(pins["docling"], recipe.CONVERTER_VERSION)
        self.assertEqual(pins["docling-core"], recipe.CONVERTER_CORE_VERSION)

    def test_a_different_or_missing_package_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            lock = Path(directory) / "worker.lock"
            lock.write_text("Docling_Core==2.107.1 \\\n    --hash=sha256:aa\ntorch==2.15.0\n")
            digest = sha256(lock.read_bytes()).hexdigest()
            good = {"docling-core": "2.107.1", "torch": "2.15.0", "extra": "1"}
            self.assertEqual(len(recipe.check_environment(lock, good, digest)), 2)
            for installed in ({"docling-core": "2.107.1"}, {**good, "torch": "2.16.0"}):
                with self.assertRaisesRegex(recipe.RecipePinError, "torch"):
                    recipe.check_environment(lock, installed, digest)
            with self.assertRaisesRegex(recipe.RecipePinError, "lockfile"):
                recipe.check_environment(lock, good, "0" * 64)


class ModelTests(unittest.TestCase):
    def test_changed_added_or_missing_model_files_are_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "layout").mkdir()
            (root / "layout/model.bin").write_bytes(b"weights")
            pin = sha256(recipe.build_model_manifest(root)).hexdigest()
            # Download metadata and the manifest itself do not count.
            (root / "layout/.cache").mkdir()
            (root / "layout/.cache/x.lock").write_text("now")
            (root / recipe.MODEL_MANIFEST_NAME).write_text("{}")
            self.assertEqual(recipe.check_models(root, pin), root)
            (root / "layout/extra.bin").write_bytes(b"x")
            with self.assertRaises(recipe.RecipePinError):
                recipe.check_models(root, pin)
            (root / "layout/extra.bin").unlink()
            (root / "layout/model.bin").write_bytes(b"Weights")
            with self.assertRaises(recipe.RecipePinError):
                recipe.check_models(root, pin)
            with self.assertRaisesRegex(recipe.RecipePinError, "missing"):
                recipe.check_models(root / "absent", pin)


if __name__ == "__main__":
    unittest.main()
