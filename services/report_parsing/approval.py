"""Preserve and verify the reviewed parsing-pilot approval.

The pilot review site under ``tmp/`` is disposable. The reviewed decision, the
compact pilot and corpus-validation summaries, and a per-asset grade list are
copied once into the reconciliation run ledger with a manifest of SHA-256
digests. The preserved directory is immutable: a second preservation either
reproduces identical members or is refused.

This module does not import Docling and does not touch the database.
"""

from __future__ import annotations

from datetime import datetime, timezone
import getpass
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any
import uuid


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PILOT_ROOT = PROJECT_ROOT / "tmp/report_parsing/pilot"
RUNS_ROOT = PROJECT_ROOT / "storage/reconciliation/runs"
APPROVAL_SCHEMA = "report-parsing-approval-v1"
ACCEPTED_DECISIONS = {"approved", "approved_with_changes"}
PILOT_UID_RE = re.compile(r"^\d{8}T\d{6}Z-[0-9a-f]{8}$")
MANIFEST_NAME = "manifest.json"


class ApprovalError(ValueError):
    """The pilot records are incomplete or inconsistent with the approval."""


def _check_uid(value: str, label: str) -> str:
    if not PILOT_UID_RE.match(value or ""):
        raise ApprovalError(f"{label} is not a pilot UID: {value!r}")
    return value


def _digest(data: bytes) -> str:
    return sha256(data).hexdigest()


def _json_bytes(payload: Any) -> bytes:
    return (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _load_json(path: Path) -> Any:
    if not path.is_file():
        raise ApprovalError(f"missing pilot record: {path}")
    return json.loads(path.read_text("utf-8"))


def _code_revision() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def corpus_grade_rows(validation_dir: Path) -> list[dict[str, Any]]:
    """One compact row per asset in a corpus-validation run, sorted by asset UID."""

    rows = []
    for result_path in sorted((validation_dir / "reports").glob("*/result.json")):
        result = json.loads(result_path.read_text("utf-8"))
        asset = result.get("asset") or {}
        quality = result.get("quality") or {}
        recipe = result.get("recipe") or {}
        rows.append({
            "asset_uid": asset.get("asset_uid"),
            "raw_sha256": asset.get("raw_sha256"),
            "page_count": asset.get("page_count"),
            "report_source_uids": sorted(
                str(report.get("source_uid")) for report in asset.get("reports") or []
            ),
            "status": result.get("status"),
            "configuration_sha256": recipe.get("configuration_sha256"),
            "quality_recipe": result.get("quality_recipe") or quality.get("quality_recipe"),
            "grade": quality.get("grade"),
            "grade_reasons": quality.get("grade_reasons") or [],
            "table_grades": result.get("table_grades") or {},
            "number_support": (quality.get("number_support") or {}).get("support"),
            "number_recall": (quality.get("numbers") or {}).get("recall"),
            "text_recall": (quality.get("text") or {}).get("recall"),
        })
    return sorted(rows, key=lambda row: str(row["asset_uid"]))


def build_approval_members(
    pilot_uid: str,
    validation_uid: str,
    *,
    pilot_root: Path = PILOT_ROOT,
) -> tuple[dict[str, bytes], dict[str, Any]]:
    """Collect the files to preserve and check that they agree with the decision."""

    _check_uid(pilot_uid, "pilot UID")
    _check_uid(validation_uid, "validation UID")
    pilot_dir = pilot_root / pilot_uid
    validation_dir = pilot_root / validation_uid

    decision = _load_json(pilot_dir / "decision-template.json")
    if decision.get("decision") not in ACCEPTED_DECISIONS:
        raise ApprovalError(f"pilot decision is not approved: {decision.get('decision')!r}")
    if not decision.get("reviewed_by") or not decision.get("reviewed_at"):
        raise ApprovalError("decision record has no reviewer or review time")
    if decision.get("pilot_uid") != pilot_uid:
        raise ApprovalError("decision record names a different pilot UID")
    approved_hash = (decision.get("approved_recipe") or {}).get("configuration_sha256")
    if not approved_hash:
        raise ApprovalError("decision record has no approved recipe configuration hash")
    validation = decision.get("corpus_validation") or {}
    if validation.get("run_uid") != validation_uid:
        raise ApprovalError("decision record does not name this corpus-validation run")
    review = validation.get("review_grade_decision") or {}
    if review.get("decision") != "accepted":
        raise ApprovalError("review-graded parses in the validation run were not accepted")

    pilot_summary = _load_json(pilot_dir / "pilot-summary.json")
    validation_summary = _load_json(validation_dir / "pilot-summary.json")
    quality_recipe = decision.get("quality_recipe")
    for label, summary in (("pilot", pilot_summary), ("validation", validation_summary)):
        if summary.get("status") != "complete":
            raise ApprovalError(f"{label} run is not complete")
        if summary.get("quality_recipe") != quality_recipe:
            raise ApprovalError(
                f"{label} summary uses {summary.get('quality_recipe')!r}, "
                f"decision approves {quality_recipe!r}; rescore it first"
            )

    grades = corpus_grade_rows(validation_dir)
    if len(grades) != validation_summary.get("completed_assets"):
        raise ApprovalError("validation run has a different number of results than its summary")
    wrong_recipe = [row["asset_uid"] for row in grades if row["configuration_sha256"] != approved_hash]
    if wrong_recipe:
        raise ApprovalError(f"{len(wrong_recipe)} validation result(s) used a different recipe")
    incomplete = [row["asset_uid"] for row in grades if row["status"] != "completed"]
    if incomplete:
        raise ApprovalError(f"{len(incomplete)} validation result(s) did not complete")
    stale = [row["asset_uid"] for row in grades if row["quality_recipe"] != quality_recipe]
    if stale:
        raise ApprovalError(f"{len(stale)} validation result(s) were scored with another quality recipe")
    grade_counts: dict[str, int] = {}
    for row in grades:
        grade_counts[row["grade"]] = grade_counts.get(row["grade"], 0) + 1
    recorded = {key: value for key, value in (validation.get("grades") or {}).items() if value}
    if recorded and recorded != grade_counts:
        raise ApprovalError(
            f"validation grades {grade_counts} differ from the decision record {validation['grades']}"
        )

    members = {
        "decision.json": (pilot_dir / "decision-template.json").read_bytes(),
        "pilot.json": (pilot_dir / "pilot.json").read_bytes(),
        "pilot-summary.json": (pilot_dir / "pilot-summary.json").read_bytes(),
        "corpus-validation-pilot.json": (validation_dir / "pilot.json").read_bytes(),
        "corpus-validation-summary.json": (validation_dir / "pilot-summary.json").read_bytes(),
        "corpus-validation-grades.jsonl": "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in grades
        ).encode("utf-8"),
    }
    facts = {
        "pilot_uid": pilot_uid,
        "validation_uid": validation_uid,
        "decision": decision["decision"],
        "reviewed_by": decision["reviewed_by"],
        "reviewed_at": decision["reviewed_at"],
        "approved_recipe": decision["approved_recipe"],
        "approved_device": decision.get("approved_device"),
        "quality_recipe": quality_recipe,
        "validation_grade_counts": grade_counts,
        "validation_asset_count": len(grades),
    }
    return members, facts


def _member_index(members: dict[str, bytes]) -> dict[str, dict[str, Any]]:
    return {
        name: {"sha256": _digest(data), "bytes": len(data)}
        for name, data in sorted(members.items())
    }


def preserve_pilot_approval(
    pilot_uid: str,
    validation_uid: str,
    *,
    actor: str | None = None,
    pilot_root: Path = PILOT_ROOT,
    runs_root: Path = RUNS_ROOT,
) -> dict[str, Any]:
    """Copy the approval records into ``runs_root/<pilot_uid>/`` exactly once."""

    members, facts = build_approval_members(pilot_uid, validation_uid, pilot_root=pilot_root)
    index = _member_index(members)
    destination = runs_root / pilot_uid
    if destination.exists():
        existing = verify_preserved_approval(pilot_uid, runs_root=runs_root)
        if existing["members"] != index:
            raise FileExistsError(
                f"{destination} already holds different approval records; "
                "preserved approvals are immutable"
            )
        return {**existing, "outcome": "already_preserved"}

    manifest = {
        "schema": APPROVAL_SCHEMA,
        **facts,
        "preserved_at": datetime.now(timezone.utc).isoformat(),
        "preserved_by": actor or getpass.getuser(),
        "code_revision": _code_revision(),
        "source_directories": {
            "pilot": f"tmp/report_parsing/pilot/{pilot_uid}",
            "validation": f"tmp/report_parsing/pilot/{validation_uid}",
        },
        "members": index,
    }
    runs_root.mkdir(parents=True, exist_ok=True)
    staging = runs_root / f".{pilot_uid}.{uuid.uuid4().hex}.tmp"
    staging.mkdir()
    try:
        for name, data in members.items():
            path = staging / name
            with path.open("wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
        (staging / MANIFEST_NAME).write_bytes(_json_bytes(manifest))
        for name, entry in index.items():
            if _digest((staging / name).read_bytes()) != entry["sha256"]:
                raise OSError(f"staged approval member changed while writing: {name}")
        os.rename(staging, destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    manifest_sha = _digest((destination / MANIFEST_NAME).read_bytes())
    return {**manifest, "manifest_sha256": manifest_sha, "outcome": "preserved"}


def verify_preserved_approval(pilot_uid: str, *, runs_root: Path = RUNS_ROOT) -> dict[str, Any]:
    """Check every preserved member against the manifest; raise on any difference."""

    _check_uid(pilot_uid, "pilot UID")
    directory = runs_root / pilot_uid
    manifest_path = directory / MANIFEST_NAME
    if not manifest_path.is_file():
        raise ApprovalError(f"no preserved approval at {directory}")
    manifest = json.loads(manifest_path.read_text("utf-8"))
    if manifest.get("schema") != APPROVAL_SCHEMA or manifest.get("pilot_uid") != pilot_uid:
        raise ApprovalError("preserved manifest has an unexpected schema or pilot UID")
    expected = manifest.get("members") or {}
    present = {path.name for path in directory.iterdir() if path.is_file()} - {MANIFEST_NAME}
    problems = []
    for name in sorted(set(expected) - present):
        problems.append(f"missing {name}")
    for name in sorted(present - set(expected)):
        problems.append(f"unexpected {name}")
    for name in sorted(set(expected) & present):
        data = (directory / name).read_bytes()
        if _digest(data) != expected[name]["sha256"] or len(data) != expected[name]["bytes"]:
            problems.append(f"changed {name}")
    decision = json.loads((directory / "decision.json").read_text("utf-8")) if "decision.json" in present else {}
    if decision.get("decision") not in ACCEPTED_DECISIONS:
        problems.append("decision is not approved")
    if problems:
        raise ApprovalError("preserved approval failed verification: " + "; ".join(problems))
    return {
        **manifest,
        "manifest_sha256": _digest(manifest_path.read_bytes()),
        "verified": True,
    }
