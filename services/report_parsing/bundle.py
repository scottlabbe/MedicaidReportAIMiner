"""Immutable parse bundles: staging, manifest, atomic finalize, verification."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
from typing import Any

from .files import _sha256_path, atomic_write_text
from .recipe import RECIPE_VERSION


DERIVATIVES_ROOT = "storage/derivatives"
STAGING_NAME = ".staging"
MANIFEST_NAME = "manifest.json"
MANIFEST_SCHEMA = "report-parse-bundle-v1"
SINGLE_MEMBERS = (
    "conversion.json",
    "document.json",
    "document.md",
    "document.txt",
    "blocks.jsonl",
    "quality.json",
    "tables/index.jsonl",
    "figures/index.jsonl",
)
PAGE_RE = re.compile(r"^pages/\d{4,}\.md$")
TABLE_RE = re.compile(r"^tables/t\d{4,}(?:\.(?:csv|html)|-p\d{4,}\.png)$")
FIGURE_RE = re.compile(r"^figures/f\d{4,}-p\d{4,}\.png$")
UUID_RE = re.compile(r"^[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$")


class BundleError(RuntimeError):
    def __init__(self, error_class: str, message: str) -> None:
        super().__init__(message)
        self.error_class = error_class


@dataclass(frozen=True)
class BundlePaths:
    """Locations for one asset's bundle beneath a project root."""

    root: Path
    asset_uid: str

    def __post_init__(self) -> None:
        if not UUID_RE.match(self.asset_uid):
            raise ValueError(f"not an asset UID: {self.asset_uid!r}")

    @property
    def storage_key(self) -> str:
        return f"{DERIVATIVES_ROOT}/{self.asset_uid}/{RECIPE_VERSION}"

    @property
    def final(self) -> Path:
        return self.root / self.storage_key

    def staging(self, parse_uid: str, attempt: int) -> Path:
        if not UUID_RE.match(parse_uid):
            raise ValueError(f"not a parse UID: {parse_uid!r}")
        return self.root / DERIVATIVES_ROOT / STAGING_NAME / f"{parse_uid}-a{attempt}"


def list_members(directory: Path) -> list[str]:
    members = []
    for path in sorted(directory.rglob("*")):
        relative = path.relative_to(directory).as_posix()
        if path.is_symlink():
            raise BundleError("child_protocol", f"bundle contains a symlink: {relative}")
        if path.is_file():
            members.append(relative)
    return members


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text("utf-8").split("\n") if line]


def check_members(directory: Path, page_count: int) -> list[str]:
    """Confirm the converter wrote exactly the files a bundle may contain."""

    members = list_members(directory)
    present = set(members)
    missing = [name for name in SINGLE_MEMBERS if name not in present]
    if missing:
        raise BundleError("child_protocol", f"bundle is missing: {', '.join(missing)}")
    expected = set(SINGLE_MEMBERS)
    expected.update(f"pages/{number:04d}.md" for number in range(1, page_count + 1))
    for table in _jsonl(directory / "tables/index.jsonl"):
        names = [table.get("csv"), table.get("html"), *(crop["file"] for crop in table["crops"])]
        expected.update(f"tables/{name}" for name in names if name)
    for figure in _jsonl(directory / "figures/index.jsonl"):
        expected.update(f"figures/{name}" for name in figure["files"])
    if present != expected:
        extra, lost = sorted(present - expected), sorted(expected - present)
        raise BundleError("child_protocol", f"unexpected files {extra[:5]}, missing files {lost[:5]}")
    for name in members:
        if name not in SINGLE_MEMBERS and not any(
            rule.match(name) for rule in (PAGE_RE, TABLE_RE, FIGURE_RE)
        ):
            raise BundleError("child_protocol", f"file name is not allowed in a bundle: {name}")
    return members


def write_manifest(directory: Path, members: list[str], details: dict[str, Any]) -> str:
    payload = {
        **details,
        "schema_version": MANIFEST_SCHEMA,
        "members": [
            {
                "path": name,
                "sha256": _sha256_path(directory / name),
                "byte_size": (directory / name).stat().st_size,
            }
            for name in members
        ],
    }
    atomic_write_text(
        directory / MANIFEST_NAME, json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )
    return _sha256_path(directory / MANIFEST_NAME)


def _fsync(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def finalize(staging: Path, final: Path) -> None:
    """Flush the staged files and move them into place. Never overwrites."""

    if os.path.lexists(final):
        raise BundleError("orphan_bundle", f"a bundle already exists at {final}")
    for path in staging.rglob("*"):
        _fsync(path)
    _fsync(staging)
    final.parent.mkdir(parents=True, exist_ok=True)
    os.rename(staging, final)
    _fsync(final.parent)


def load_manifest(directory: Path) -> dict[str, Any]:
    return json.loads((directory / MANIFEST_NAME).read_text("utf-8"))


def verify_bundle(
    directory: Path,
    *,
    manifest_sha256: str | None = None,
    identity: dict[str, Any] | None = None,
) -> list[str]:
    """Return every problem found; an empty list means the bundle is intact."""

    if not directory.is_dir():
        return ["bundle directory is missing"]
    try:
        raw = (directory / MANIFEST_NAME).read_bytes()
        manifest = json.loads(raw)
        listed = {entry["path"]: entry for entry in manifest["members"]}
        present = set(list_members(directory)) - {MANIFEST_NAME}
    except (OSError, ValueError, KeyError, TypeError, BundleError) as error:
        return [f"manifest cannot be read: {type(error).__name__}: {error}"]
    problems = []
    if manifest_sha256 is not None and sha256(raw).hexdigest() != manifest_sha256:
        problems.append("manifest hash differs from the recorded hash")
    for key, expected in (identity or {}).items():
        if manifest.get(key) != expected:
            problems.append(f"manifest {key} is {manifest.get(key)!r}, expected {expected!r}")
    problems += [f"missing file: {name}" for name in sorted(set(listed) - present)]
    problems += [f"unlisted file: {name}" for name in sorted(present - set(listed))]
    for name in sorted(present & set(listed)):
        path, entry = directory / name, listed[name]
        if path.stat().st_size != entry["byte_size"] or _sha256_path(path) != entry["sha256"]:
            problems.append(f"changed file: {name}")
    return problems


def sweep_staging(root: Path, live_parse_uids: set[str]) -> list[str]:
    """Remove staging directories left by attempts that no longer hold a lease."""

    staging_root = root / DERIVATIVES_ROOT / STAGING_NAME
    removed = []
    for path in sorted(staging_root.glob("*-a*")) if staging_root.is_dir() else []:
        parse_uid = path.name.rsplit("-a", 1)[0]
        if path.is_dir() and not path.is_symlink() and UUID_RE.match(parse_uid) and parse_uid not in live_parse_uids:
            shutil.rmtree(path)
            removed.append(path.name)
    return removed


def pdf_files(root: Path) -> list[str]:
    base = root / DERIVATIVES_ROOT
    if not base.is_dir():
        return []
    return sorted(
        path.relative_to(root).as_posix() for path in base.rglob("*") if path.suffix.lower() == ".pdf"
    )


def bundle_directories(root: Path) -> list[str]:
    """Storage keys of every bundle directory on disk, for orphan checks."""

    base = root / DERIVATIVES_ROOT
    if not base.is_dir():
        return []
    return sorted(
        path.relative_to(root).as_posix()
        for path in base.glob("*/*")
        if path.is_dir() and path.parent.name != STAGING_NAME
    )
