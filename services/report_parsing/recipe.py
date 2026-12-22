"""Frozen parse recipe and the pins that make a conversion repeatable."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from typing import Any

from .files import _sha256_path


@dataclass(frozen=True)
class Recipe:
    name: str
    force_backend_text: bool
    table_mode: str
    heading_hierarchy: bool
    device: str = "cpu"

    def payload(self, converter_version: str) -> dict[str, Any]:
        value = {
            "name": self.name,
            "converter": "docling",
            "converter_version": converter_version,
            "do_ocr": False,
            "force_backend_text": self.force_backend_text,
            "do_table_structure": True,
            "table_mode": self.table_mode,
            "do_cell_matching": True,
            "heading_hierarchy": self.heading_hierarchy,
            "generate_picture_images": True,
            "generate_page_images": False,
            "images_scale": 2.0,
            "enable_remote_services": False,
            "device": self.device,
        }
        encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
        value["configuration_sha256"] = sha256(encoded).hexdigest()
        return value


BASELINE_RECIPE = Recipe(
    name="accurate-layout-text",
    force_backend_text=False,
    table_mode="accurate",
    heading_hierarchy=True,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

# The reviewer approved BASELINE_RECIPE on 2026-12-17. Any change to an option,
# the converter version, a locked package, or a model file is a new recipe
# version with its own bundle directory; never edit these pins in place.
PRODUCTION_RECIPE = BASELINE_RECIPE
RECIPE_VERSION = "docling-pdf-v1"
CONVERTER_VERSION = "2.150.1"
CONVERTER_CORE_VERSION = "2.107.1"
APPROVED_CONFIGURATION_SHA256 = (
    "259d8e04b83fa6e5279aa1a116b76cfabe69822d4a2fe5fb39c0f29281f10f59"
)
LOCKFILE = "requirements/docling-worker.lock"
ENVIRONMENT_LOCK_SHA256 = "38e40f1562334fb1fdcd64b24c370cc760b79cc50f9aac9313905a3aa99dc813"
MODELS_DIR = "var/docling-models/docling-2.150.1"
MODELS_DIR_VARIABLE = "REPORT_PARSING_MODELS_DIR"
MODEL_MANIFEST_NAME = "model-manifest.json"
MODEL_MANIFEST_SHA256 = "4215c1da65e05e72a8e3ffb02a50f3ec631dd1032915c3e66a71dd9b433c3d5c"

LOCK_PIN_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9_.-]*)==([^\s;\\]+)", re.MULTILINE)


class RecipePinError(RuntimeError):
    """The recipe, packages, or models differ from the approved pins."""


def models_dir() -> Path:
    configured = os.environ.get(MODELS_DIR_VARIABLE)
    path = Path(configured).expanduser() if configured else PROJECT_ROOT / MODELS_DIR
    return path.resolve()


def configuration_sha256() -> str:
    """Hash of the production recipe; refuses a recipe that was edited in place."""

    value = PRODUCTION_RECIPE.payload(CONVERTER_VERSION)["configuration_sha256"]
    if value != APPROVED_CONFIGURATION_SHA256:
        raise RecipePinError("production recipe differs from the approved configuration")
    return value


def _normalized_package(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def lockfile_pins(text: str) -> dict[str, str]:
    return {_normalized_package(name): version for name, version in LOCK_PIN_RE.findall(text)}


def check_environment(
    lockfile: Path | None = None,
    installed: dict[str, str] | None = None,
    expected_sha256: str = ENVIRONMENT_LOCK_SHA256,
) -> dict[str, str]:
    """Return the pinned versions after confirming every one is installed."""

    data = (lockfile or PROJECT_ROOT / LOCKFILE).read_bytes()
    if sha256(data).hexdigest() != expected_sha256:
        raise RecipePinError("the converter lockfile differs from the approved pin")
    pins = lockfile_pins(data.decode("utf-8"))
    if installed is None:
        from importlib.metadata import distributions

        installed = {}
        for distribution in distributions():
            # The first distribution found is the one Python imports.
            installed.setdefault(
                _normalized_package(distribution.metadata["Name"]), distribution.version
            )
    wrong = sorted(name for name, version in pins.items() if installed.get(name) != version)
    if wrong:
        raise RecipePinError(f"installed packages differ from the lockfile: {', '.join(wrong[:10])}")
    return pins


def build_model_manifest(root: Path) -> bytes:
    """Canonical list of model files; download metadata under .cache is ignored."""

    files = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if not path.is_file() or ".cache" in relative.parts or relative.name == MODEL_MANIFEST_NAME:
            continue
        files.append(
            {
                "path": relative.as_posix(),
                "sha256": _sha256_path(path),
                "byte_size": path.stat().st_size,
            }
        )
    payload = {"schema_version": "docling-model-manifest-v1", "files": files}
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


def check_models(root: Path | None = None, expected_sha256: str = MODEL_MANIFEST_SHA256) -> Path:
    """Rehash every model file and compare the result with the pinned manifest."""

    root = root or models_dir()
    if not root.is_dir():
        raise RecipePinError(f"pinned Docling models are missing: {root}")
    if sha256(build_model_manifest(root)).hexdigest() != expected_sha256:
        raise RecipePinError(f"Docling model files differ from the approved pin: {root}")
    return root
