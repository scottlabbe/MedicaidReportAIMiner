"""Apply reviewed exact-hash reconciliation proposals."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import getpass
import hashlib
import json
import platform
from pathlib import Path
import subprocess
from typing import Any
import uuid

from .inventory import _atomic_json, _write_jsonl, load_jsonl
from .registration import asset_tables_available, register_report_pdf
from .storage import PROJECT_ROOT, resolve_project_path
from .validation import VALIDATOR_VERSION, validate_pdf_path


AUTO_APPLY_ACTIONS = {"register_and_link", "copy_and_link"}


def _code_revision(project_root: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=project_root, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def apply_reconciliation_run(
    session: Any,
    run_uid: str,
    *,
    actor: str | None = None,
    project_root: str | Path = PROJECT_ROOT,
) -> dict:
    from models import AssetReconciliationRun, Report

    root = Path(project_root).resolve()
    run_id = uuid.UUID(str(run_uid))
    run_dir = root / "storage/reconciliation/runs" / str(run_id)
    summary_path = run_dir / "summary.json"
    proposals_path = run_dir / "proposals.jsonl"
    if not summary_path.is_file() or not proposals_path.is_file():
        raise FileNotFoundError(f"reconciliation run is incomplete: {run_dir}")
    summary = json.loads(summary_path.read_text("utf-8"))
    expected_digest = summary.get("proposals_sha256")
    actual_digest = hashlib.sha256(proposals_path.read_bytes()).hexdigest()
    if not expected_digest or actual_digest != expected_digest:
        raise ValueError("proposal manifest digest does not match the reviewed dry run")
    if not asset_tables_available(session):
        raise RuntimeError("PDF asset tables are missing; run migrations/add_pdf_asset_model.py")

    actor = actor or getpass.getuser()
    existing_run = session.get(AssetReconciliationRun, run_id)
    if existing_run is None:
        existing_run = AssetReconciliationRun(
            id=run_id,
            mode="apply",
            status="running",
            actor=actor,
            host=platform.node(),
            code_revision=_code_revision(root),
            validator_version=VALIDATOR_VERSION,
            selection_scope={"all_reports": True},
            inventory_path=summary.get("inventory_path"),
            proposals_path=summary.get("proposals_path"),
            manifest_sha256=actual_digest,
        )
        session.add(existing_run)
        session.commit()
    elif existing_run.status == "completed":
        return existing_run.summary

    results: list[dict] = []
    for proposal in load_jsonl(proposals_path):
        if proposal.get("proposed_action") not in AUTO_APPLY_ACTIONS:
            results.append({
                "report_id": proposal.get("report_id"),
                "outcome": "skipped_review_required",
                "reason": proposal.get("status"),
            })
            continue
        report_id = int(proposal["report_id"])
        source_path = proposal.get("selected_path")
        try:
            if not source_path:
                raise ValueError("proposal has no selected source path")
            absolute_path = resolve_project_path(source_path, root)
            validation = validate_pdf_path(absolute_path)
            if not validation.is_valid_pdf:
                raise ValueError(f"source is no longer a valid PDF: {validation.validation_status}")
            if validation.raw_sha256 != proposal.get("selected_raw_sha256"):
                raise ValueError("source raw SHA-256 changed after dry run")
            report = session.get(Report, report_id)
            if report is None:
                raise ValueError("report no longer exists")
            if proposal.get("database_raw_sha256") and report.file_hash != proposal["database_raw_sha256"]:
                raise ValueError("report raw hash changed after dry run")
            asset, _, storage_key = register_report_pdf(
                session,
                report,
                absolute_path.read_bytes(),
                actor=actor,
                source_path=source_path,
                link_basis=proposal.get("link_basis") or "raw_sha256",
                run_id=run_id,
                project_root=root,
            )
            session.commit()
            results.append({
                "report_id": report_id,
                "outcome": "linked",
                "asset_uid": str(asset.id) if asset is not None else None,
                "raw_sha256": validation.raw_sha256,
                "storage_key": storage_key,
            })
        except Exception as exc:
            session.rollback()
            results.append({
                "report_id": report_id,
                "outcome": "failed",
                "error": f"{type(exc).__name__}: {str(exc)[:1000]}",
            })

    result_counts = Counter(row["outcome"] for row in results)
    results_path = run_dir / "results.jsonl"
    _write_jsonl(results_path, results)
    final_summary = {
        **summary,
        "apply_counts": dict(sorted(result_counts.items())),
        "results_path": str(results_path.relative_to(root)),
        "applied_at": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_json(run_dir / "apply-summary.json", final_summary)
    existing_run = session.get(AssetReconciliationRun, run_id)
    existing_run.summary = final_summary
    existing_run.results_path = str(results_path.relative_to(root))
    existing_run.completed_at = datetime.now(timezone.utc)
    existing_run.status = "partial" if result_counts.get("failed") else "completed"
    session.commit()
    return final_summary
