"""Run claimed parses end to end: resolve, convert, check, finalize, record."""

from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import os
from pathlib import Path
import platform
import shutil
import subprocess
from typing import Any, Callable
import uuid

from sqlalchemy import text

from services.pdf_assets.storage import resolve_project_path

from . import jobs
from .bundle import (
    MANIFEST_NAME,
    BundleError,
    BundlePaths,
    check_members,
    finalize,
    load_manifest,
    sweep_staging,
    verify_bundle,
    write_manifest,
)
from .converter import ConverterError, ConverterProcess, job_timeout
from .extract import BLOCK_SCHEMA_VERSION
from .quality import QUALITY_RECIPE
from .recipe import (
    CONVERTER_CORE_VERSION,
    CONVERTER_VERSION,
    ENVIRONMENT_LOCK_SHA256,
    MODEL_MANIFEST_SHA256,
    PRODUCTION_RECIPE,
    PROJECT_ROOT,
    RECIPE_VERSION,
    configuration_sha256,
)


class SourceError(RuntimeError):
    def __init__(self, error_class: str, message: str) -> None:
        super().__init__(message)
        self.error_class = error_class


def resolve_asset_source(session: Any, claim: jobs.Claim, root: Path) -> Path:
    """Path of the claimed asset, from the ledger only, after rehashing it."""

    row = session.execute(
        text(
            """
            SELECT a.raw_sha256, a.byte_size, a.storage_key
            FROM document_assets a
            WHERE a.id = :id AND a.validation_status = 'verified_pdf'
              AND EXISTS (
                SELECT 1 FROM report_asset_links l
                WHERE l.asset_id = a.id AND l.is_primary AND l.superseded_at IS NULL
                  AND l.review_status = 'verified')
            """
        ),
        {"id": uuid.UUID(claim.asset_uid)},
    ).mappings().first()
    session.rollback()
    if row is None:
        raise SourceError("asset_not_verified", "asset has no active verified primary link")
    path = resolve_project_path(row["storage_key"], root)
    data = path.read_bytes() if path.is_file() else None
    if (
        data is None
        or len(data) != row["byte_size"]
        or row["raw_sha256"] != claim.source_raw_sha256
        or sha256(data).hexdigest() != claim.source_raw_sha256
    ):
        raise SourceError("source_hash_mismatch", f"asset file is missing or altered: {row['storage_key']}")
    return path


def code_revision(root: Path) -> str | None:
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()
        changed = subprocess.check_output(
            ["git", "status", "--porcelain", "--", "services/report_parsing", "requirements"],
            cwd=root, text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return f"{revision}-modified" if changed else revision


def bundle_identity(claim: jobs.Claim) -> dict[str, Any]:
    return {
        "parse_uid": claim.parse_uid,
        "asset_uid": claim.asset_uid,
        "source_raw_sha256": claim.source_raw_sha256,
        "recipe_version": RECIPE_VERSION,
        "configuration_sha256": configuration_sha256(),
    }


def _manifest_details(claim: jobs.Claim, reply: dict[str, Any], source: Path, revision: str | None) -> dict[str, Any]:
    return {
        **bundle_identity(claim),
        "source_byte_size": source.stat().st_size,
        "recipe_name": PRODUCTION_RECIPE.name,
        "recipe": PRODUCTION_RECIPE.payload(CONVERTER_VERSION),
        "quality_recipe": QUALITY_RECIPE,
        "block_schema_version": BLOCK_SCHEMA_VERSION,
        "converter_version": CONVERTER_VERSION,
        "converter_core_version": CONVERTER_CORE_VERSION,
        "environment_lock_sha256": ENVIRONMENT_LOCK_SHA256,
        "model_manifest_sha256": MODEL_MANIFEST_SHA256,
        "device": PRODUCTION_RECIPE.device,
        "code_revision": revision,
        "converted_at": datetime.now(timezone.utc).isoformat(),
        "document_sha256": reply["document_sha256"],
        "grade": reply["grade"],
        "grade_reasons": reply["grade_reasons"],
        "table_grade_counts": reply["table_grade_counts"],
        "quality_summary": reply["quality_summary"],
        "image_only_pages": reply["image_only_pages"],
        "counts": reply["counts"],
        "duration_seconds": reply["duration_seconds"],
    }


def _record(manifest: dict[str, Any], manifest_sha256: str, storage_key: str) -> dict[str, Any]:
    names = (*jobs.COMPLETED_COLUMNS, *jobs.COMPLETED_JSON_COLUMNS)
    source = {**manifest, **manifest["counts"]}
    source.update(manifest_sha256=manifest_sha256, bundle_storage_key=storage_key)
    return {name: source[name] for name in names}


# kind -> (format, member or directory, prefix of the files it covers)
DERIVATIVES = {
    "manifest": ("json", MANIFEST_NAME, None),
    "structured_document": ("json", "document.json", None),
    "normalized_markdown": ("markdown", "document.md", None),
    "plain_text": ("text", "document.txt", None),
    "block_index": ("jsonl", "blocks.jsonl", None),
    "quality_report": ("json", "quality.json", None),
    "table_set": ("jsonl", "tables/index.jsonl", "tables/"),
    "figure_set": ("jsonl", "figures/index.jsonl", "figures/"),
    "page_markdown": ("markdown", "pages", "pages/"),
}


def derivative_rows(manifest: dict[str, Any], manifest_sha256: str, storage_key: str) -> list[dict[str, Any]]:
    """Ledger rows for a bundle. A file set points at its index or directory."""

    members = {entry["path"]: entry for entry in manifest["members"]}
    schema = {
        "manifest": manifest["schema_version"],
        "block_index": manifest["block_schema_version"],
    }
    rows = []
    for kind, (file_format, name, prefix) in DERIVATIVES.items():
        member = members.get(name, {})
        covered = [entry for path, entry in members.items() if prefix and path.startswith(prefix)]
        rows.append(
            {
                "kind": kind,
                "format": file_format,
                "storage_key": f"{storage_key}/{name}",
                "raw_sha256": manifest_sha256 if kind == "manifest" else member.get("sha256"),
                "byte_size": sum(entry["byte_size"] for entry in covered) if prefix else member.get("byte_size"),
                "file_count": len(covered) if prefix else 1,
                "schema_version": schema.get(kind),
            }
        )
    return rows


def _finish(session: Any, claim: jobs.Claim, paths: BundlePaths) -> dict[str, Any]:
    raw = (paths.final / MANIFEST_NAME).read_bytes()
    digest = sha256(raw).hexdigest()
    manifest = load_manifest(paths.final)
    jobs.complete(
        session,
        claim,
        _record(manifest, digest, paths.storage_key),
        derivative_rows(manifest, digest, paths.storage_key),
    )
    return {"status": "completed", "grade": manifest["grade"], "bundle": paths.storage_key}


def parse_claim(session: Any, claim: jobs.Claim, converter: Any, root: Path) -> dict[str, Any]:
    paths = BundlePaths(root, claim.asset_uid)
    source = resolve_asset_source(session, claim, root)
    if os.path.lexists(paths.final):
        # A worker stopped between moving the bundle and recording it.
        problems = verify_bundle(paths.final, identity=bundle_identity(claim))
        if problems:
            raise BundleError(
                "orphan_bundle", f"{paths.storage_key} exists but is not this parse: {problems[0]}"
            )
        jobs.confirm_lease(session, claim)
        return {**_finish(session, claim, paths), "adopted": True}

    staging = paths.staging(claim.parse_uid, claim.attempt)
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    try:
        reply = converter.convert(
            job=claim.parse_uid,
            pdf_path=source,
            raw_sha256=claim.source_raw_sha256,
            staging_dir=staging,
            timeout=job_timeout(claim.page_count),
        )
        members = check_members(staging, claim.page_count)
        write_manifest(staging, members, _manifest_details(claim, reply, source, code_revision(root)))
        jobs.confirm_lease(session, claim)
        finalize(staging, paths.final)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return _finish(session, claim, paths)


def drain(
    session: Any,
    *,
    root: Path = PROJECT_ROOT,
    converter: Any | None = None,
    max_jobs: int | None = None,
    emit: Callable[[dict[str, Any]], None] = lambda event: None,
) -> dict[str, Any]:
    """Parse pending work until none is left. Only one worker may run."""

    worker = f"{platform.node()[:60]}:{os.getpid()}:{uuid.uuid4().hex[:12]}"
    jobs.recover_expired(session)
    sweep_staging(root, jobs.running_parse_uids(session))
    totals = {"completed": 0, "failed": 0, "requeued": 0, "lease_lost": 0}
    if not jobs.has_pending(session):
        return {**totals, "jobs": 0}
    owned = converter is None
    converter = converter or ConverterProcess()
    done = 0
    try:
        # A pin mismatch stops here, before any parse is claimed or marked failed.
        converter.ensure_started()
        while max_jobs is None or done < max_jobs:
            claim = jobs.claim_next(session, worker)
            if claim is None:
                break
            done += 1
            try:
                event = parse_claim(session, claim, converter, root)
            except jobs.LeaseLost as error:
                event = {"status": "lease_lost", "message": str(error)}
            except (ConverterError, BundleError, SourceError) as error:
                event = _failed(session, claim, error.error_class, str(error))
            except BaseException as error:
                # Includes Ctrl-C: release the lease so the parse can be retried.
                session.rollback()
                _failed(session, claim, "worker_error", f"{type(error).__name__}: {error}")
                raise
            totals[event["status"]] += 1
            emit({"parse_uid": claim.parse_uid, "asset_uid": claim.asset_uid, "attempt": claim.attempt, **event})
            if event.get("error_class") == "version_pin_mismatch":
                # Every other parse would fail the same way.
                break
    finally:
        if owned:
            converter.close()
    return {**totals, "jobs": done}


def _failed(session: Any, claim: jobs.Claim, error_class: str, message: str) -> dict[str, Any]:
    try:
        status = jobs.fail(session, claim, error_class, message)
    except jobs.LeaseLost as error:
        return {"status": "lease_lost", "message": f"{error} ({error_class}: {message})"}
    return {
        "status": "failed" if status == "failed" else "requeued",
        "error_class": error_class,
        "message": message,
    }
