"""Check completed parses against the database, their bundles, and their sources."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any
import uuid

from sqlalchemy import text

from services.pdf_assets.storage import resolve_project_path

from .bundle import (
    DERIVATIVES_ROOT,
    STAGING_NAME,
    bundle_directories,
    load_manifest,
    pdf_files,
    verify_bundle,
)
from .files import _sha256_path, atomic_write_json
from .jobs import running_parse_uids
from .service import derivative_rows


LATEST_NAME = "storage/reconciliation/report-parsing-verify-latest.json"
RECORDED = (
    "grade", "document_sha256", "converter_version", "environment_lock_sha256",
    "model_manifest_sha256", "quality_recipe", "block_schema_version",
)
COUNTS = ("page_count", "block_count", "table_count", "figure_count", "char_count")
DERIVATIVE_FIELDS = ("format", "storage_key", "raw_sha256", "byte_size", "file_count", "schema_version")


def _parse_problems(row: dict[str, Any], derivatives: dict[str, dict[str, Any]], root: Path) -> list[str]:
    problems = []
    expected_key = f"{DERIVATIVES_ROOT}/{row['asset_uid']}/{row['recipe_version']}"
    if row["bundle_storage_key"] != expected_key:
        return [f"bundle location is {row['bundle_storage_key']!r}, expected {expected_key!r}"]
    if row["validation_status"] != "verified_pdf" or row["raw_sha256"] != row["source_raw_sha256"]:
        problems.append("source asset is no longer verified or its hash differs")
    source = resolve_project_path(row["asset_storage_key"], root)
    if not source.is_file() or _sha256_path(source) != row["source_raw_sha256"]:
        problems.append("source PDF is missing or altered")
    path = root / expected_key
    bundle = verify_bundle(
        path,
        manifest_sha256=row["manifest_sha256"],
        identity={
            "parse_uid": row["parse_uid"],
            "asset_uid": row["asset_uid"],
            "source_raw_sha256": row["source_raw_sha256"],
            "recipe_version": row["recipe_version"],
            "configuration_sha256": row["configuration_sha256"],
        },
    )
    if bundle:
        return problems + bundle
    manifest = load_manifest(path)
    for name in RECORDED:
        if row[name] != manifest.get(name):
            problems.append(f"database {name} differs from the manifest")
    for name in COUNTS:
        if row[name] != manifest["counts"].get(name):
            problems.append(f"database {name} differs from the manifest")
    expected = {
        entry["kind"]: entry
        for entry in derivative_rows(manifest, row["manifest_sha256"], expected_key)
    }
    if set(expected) != set(derivatives):
        problems.append("derivative rows do not match the bundle")
    for kind in set(expected) & set(derivatives):
        if any(derivatives[kind][name] != expected[kind][name] for name in DERIVATIVE_FIELDS):
            problems.append(f"derivative row {kind} differs from the bundle")
    return problems


def verify_parses(
    session: Any,
    *,
    root: Path,
    asset_uid: str | None = None,
    report_id: int | None = None,
) -> dict[str, Any]:
    """Verify one asset's parse, one report's parse, or everything."""

    full = asset_uid is None and report_id is None
    where, params = "", {}
    if asset_uid is not None:
        where, params = "AND p.asset_id = :asset_id", {"asset_id": uuid.UUID(str(asset_uid))}
    elif report_id is not None:
        where = "AND p.asset_id = (SELECT asset_id FROM report_parse_inventory_v WHERE report_id = :report_id)"
        params = {"report_id": report_id}
    rows = [
        dict(row)
        for row in session.execute(
            text(
                f"""
                SELECT p.*, p.id::text AS parse_uid, p.asset_id::text AS asset_uid,
                       a.raw_sha256, a.validation_status, a.storage_key AS asset_storage_key
                FROM asset_parses p JOIN document_assets a ON a.id = p.asset_id
                WHERE p.bundle_storage_key IS NOT NULL {where}
                ORDER BY p.asset_id, p.recipe_version
                """
            ),
            params,
        ).mappings()
    ]
    derivatives: dict[str, dict[str, dict[str, Any]]] = {}
    for row in session.execute(
        text("SELECT * FROM asset_derivatives WHERE parse_id IS NOT NULL")
    ).mappings():
        derivatives.setdefault(str(row["parse_id"]), {})[row["kind"]] = dict(row)
    live = running_parse_uids(session)

    failures = {}
    for row in rows:
        problems = _parse_problems(row, derivatives.get(row["parse_uid"], {}), root)
        if problems:
            failures[row["parse_uid"]] = {"asset_uid": row["asset_uid"], "problems": problems}
    result: dict[str, Any] = {
        "verified_at": datetime.now(timezone.utc).isoformat(),
        "scope": "all" if full else {"asset_uid": asset_uid, "report_id": report_id},
        "checked": len(rows),
        "failures": failures,
        "pdf_files": pdf_files(root),
    }
    if full:
        known = {row["bundle_storage_key"] for row in rows}
        result["orphan_bundles"] = [key for key in bundle_directories(root) if key not in known]
        staging = root / DERIVATIVES_ROOT / STAGING_NAME
        result["staging_directories"] = sorted(
            entry.name
            for entry in (staging.iterdir() if staging.is_dir() else ())
            if entry.name.rsplit("-a", 1)[0] not in live
        )
    result["passed"] = bool(rows or full) and not (
        failures or result["pdf_files"] or result.get("orphan_bundles") or result.get("staging_directories")
    )
    if not rows and not full:
        result["message"] = "no completed parse matches"
    if full:
        atomic_write_json(root / LATEST_NAME, result)
    return result


def latest_verification(root: Path) -> dict[str, Any] | None:
    path = root / LATEST_NAME
    if not path.is_file():
        return None
    value = json.loads(path.read_text("utf-8"))
    return {name: value.get(name) for name in ("verified_at", "passed", "checked")}
