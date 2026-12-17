"""Propose and apply reviewed official-source PDF replacements.

This workflow is for recovery rows whose official source returns a valid PDF but
whose bytes differ from the historical database hash. It never treats a filename
as identity and never rewrites an original asset.

Create an inspectable proposal first::

    python -m scripts.review_pdf_sources propose --recovery-run-uid <uuid>

After reviewing its manifest and rendered title pages::

    python -m scripts.review_pdf_sources apply --run-uid <uuid>
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import getpass
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import sys
import tempfile
from urllib.parse import unquote, urlparse
import uuid

import fitz


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.recover_pdf_assets import _download_pdf  # noqa: E402
from services.pdf_assets.inventory import _atomic_json, _write_jsonl, load_jsonl  # noqa: E402
from services.pdf_assets.validation import VALIDATOR_VERSION, validate_pdf_bytes  # noqa: E402


REVIEWABLE_OUTCOMES = {"source_changed", "review_text_match"}
STOP_WORDS = {
    "a", "an", "and", "as", "at", "be", "by", "did", "for", "from", "has",
    "in", "is", "its", "made", "may", "of", "on", "or", "report", "state",
    "states", "that", "the", "their", "this", "to", "was", "were", "with",
}


def _normalized(value: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", (value or "").casefold()))


def _tokens(value: str) -> list[str]:
    return [
        token for token in _normalized(value).split()
        if token not in STOP_WORDS and len(token) > 2
    ]


def _url_label(url: str) -> str:
    path = unquote(urlparse(url or "").path).strip("/")
    label = path.rsplit("/", 1)[-1] if path else ""
    return re.sub(r"\.pdf$", "", label, flags=re.IGNORECASE).replace("-", "_")


def _report_numbers(*values: str) -> list[str]:
    combined = " ".join(values)
    patterns = (
        r"\b[A-Z]{1,5}(?:[-_ ][A-Z]{1,5})?(?:[-_ ]\d{2,6}){2,4}\b",
        r"\b[A-Z]{1,5}[-_ ]\d{2}[-_ ]\d{2}[-_ ]\d{3,6}\b",
        r"\b\d{4}[-_ ]\d{2,6}\b",
        r"\b\d{2}[-_ ]\d{3}\b",
    )
    found: list[str] = []
    for pattern in patterns:
        for match in re.findall(pattern, combined, flags=re.IGNORECASE):
            normalized = re.sub(r"[-_ ]+", "-", match).casefold()
            if normalized not in found:
                found.append(normalized)
    return found


def identity_evidence(row: dict, raw_bytes: bytes) -> dict:
    """Confirm report identity from PDF title-page text and official URL evidence."""
    document = fitz.open(stream=raw_bytes, filetype="pdf")
    first_pages_text = "\n".join(
        document[index].get_text() for index in range(min(5, len(document)))
    )
    document.close()
    normalized_text = _normalized(first_pages_text)

    title = row.get("report_title") or ""
    placeholder_title = bool(re.fullmatch(r"report [0-9a-f]{8}", title.casefold()))
    title_tokens = [] if placeholder_title else _tokens(title)
    source_label = _url_label(row.get("source_url") or "")
    resolved_label = _url_label(row.get("resolved_url") or "")
    slug_tokens = list(dict.fromkeys(
        _tokens(source_label.replace("_", " "))
        + _tokens(resolved_label.replace("_", " "))
    ))
    matched_title_tokens = sorted({token for token in title_tokens if token in normalized_text})
    matched_slug_tokens = sorted({token for token in slug_tokens if token in normalized_text})
    title_coverage = len(matched_title_tokens) / len(set(title_tokens)) if title_tokens else 0.0
    slug_coverage = len(matched_slug_tokens) / len(set(slug_tokens)) if slug_tokens else 0.0
    normalized_title = _normalized(title)
    exact_title = bool(normalized_title and not placeholder_title and normalized_title in normalized_text)

    expected_numbers = _report_numbers(
        row.get("source_url") or "",
        row.get("resolved_url") or "",
        source_label,
        resolved_label,
    )
    text_numbers = _report_numbers(first_pages_text)
    matched_numbers = sorted(set(expected_numbers) & set(text_numbers))
    identity_confirmed = bool(
        exact_title
        or matched_numbers
        or (len(matched_title_tokens) >= 3 and title_coverage >= 0.60)
        or (len(matched_slug_tokens) >= 4 and slug_coverage >= 0.65)
    )
    return {
        "identity_confirmed": identity_confirmed,
        "exact_title_match": exact_title,
        "title_token_coverage": round(title_coverage, 4),
        "slug_token_coverage": round(slug_coverage, 4),
        "matched_title_tokens": matched_title_tokens,
        "matched_slug_tokens": matched_slug_tokens,
        "matched_report_numbers": matched_numbers,
        "expected_report_numbers": expected_numbers,
        "title_page_excerpt": " ".join(first_pages_text.split())[:1200],
    }


def _load_recovery_run(run_uid: str) -> tuple[dict, list[dict]]:
    run_id = uuid.UUID(run_uid)
    run_dir = PROJECT_ROOT / "storage/reconciliation/runs" / str(run_id)
    summary_path = run_dir / "recovery-summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"recovery summary not found: {summary_path}")
    summary = json.loads(summary_path.read_text("utf-8"))
    results_path = PROJECT_ROOT / summary["results_path"]
    digest = hashlib.sha256(results_path.read_bytes()).hexdigest()
    if digest != summary.get("results_sha256"):
        raise ValueError("recovery results digest does not match its summary")
    return summary, load_jsonl(results_path)


def _stage_pdf(raw_bytes: bytes, raw_sha256: str, run_uid: str) -> str:
    validation = validate_pdf_bytes(raw_bytes)
    if not validation.is_valid_pdf or validation.raw_sha256 != raw_sha256:
        raise ValueError("staged source bytes do not match the reviewed PDF identity")
    relative = Path("storage/staging/recovery") / run_uid / f"{raw_sha256}.pdf"
    destination = PROJECT_ROOT / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        existing = validate_pdf_bytes(destination.read_bytes())
        if existing.is_valid_pdf and existing.raw_sha256 == raw_sha256:
            return relative.as_posix()
        raise ValueError(f"staging destination contains unexpected bytes: {relative}")
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{raw_sha256}.", suffix=".tmp", dir=destination.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(raw_bytes)
            stream.flush()
            os.fsync(stream.fileno())
        written = validate_pdf_bytes(temporary.read_bytes())
        if not written.is_valid_pdf or written.raw_sha256 != raw_sha256:
            raise ValueError("staging write verification failed")
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return relative.as_posix()


def _review_bytes(row: dict, review_run_uid: str) -> tuple[bytes, str]:
    expected_raw = row["resolved_raw_sha256"]
    for candidate in row.get("local_candidate_paths", []):
        path = (PROJECT_ROOT / candidate).resolve()
        if PROJECT_ROOT not in path.parents:
            continue
        try:
            raw_bytes = path.read_bytes()
        except OSError:
            continue
        validation = validate_pdf_bytes(raw_bytes)
        if validation.is_valid_pdf and validation.raw_sha256 == expected_raw:
            return raw_bytes, candidate

    raw_bytes, _ = _download_pdf(row["source_url"])
    validation = validate_pdf_bytes(raw_bytes)
    if not validation.is_valid_pdf or validation.raw_sha256 != expected_raw:
        raise ValueError("official source changed after the recovery probe")
    return raw_bytes, _stage_pdf(raw_bytes, expected_raw, review_run_uid)


def _render_first_page(raw_bytes: bytes, raw_sha256: str, run_dir: Path) -> str:
    relative = run_dir / "title-pages" / f"{raw_sha256}.png"
    relative.parent.mkdir(parents=True, exist_ok=True)
    if not relative.exists():
        document = fitz.open(stream=raw_bytes, filetype="pdf")
        pixmap = document[0].get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False)
        pixmap.save(relative)
        document.close()
    return relative.relative_to(PROJECT_ROOT).as_posix()


def propose(recovery_run_uid: str, review_run_uid: str | None = None) -> dict:
    recovery_summary, rows = _load_recovery_run(recovery_run_uid)
    run_id = uuid.UUID(review_run_uid) if review_run_uid else uuid.uuid4()
    run_dir = PROJECT_ROOT / "storage/reconciliation/runs" / str(run_id)
    if run_dir.exists():
        raise FileExistsError(f"source review run is immutable and already exists: {run_dir}")
    run_dir.mkdir(parents=True)

    proposals: list[dict] = []
    byte_cache: dict[str, tuple[bytes, str]] = {}
    for row in rows:
        if row["outcome"] not in REVIEWABLE_OUTCOMES:
            continue
        raw_sha256 = row["resolved_raw_sha256"]
        try:
            if raw_sha256 not in byte_cache:
                byte_cache[raw_sha256] = _review_bytes(row, str(run_id))
            raw_bytes, source_path = byte_cache[raw_sha256]
            evidence = identity_evidence(row, raw_bytes)
            rendered_path = _render_first_page(raw_bytes, raw_sha256, run_dir)
            proposed_action = (
                "register_official_source"
                if evidence["identity_confirmed"]
                else "manual_review"
            )
            proposals.append({
                **row,
                **evidence,
                "source_path": source_path,
                "rendered_title_page": rendered_path,
                "proposed_action": proposed_action,
                "proposal_error": None,
            })
        except Exception as exc:
            proposals.append({
                **row,
                "identity_confirmed": False,
                "source_path": None,
                "rendered_title_page": None,
                "proposed_action": "manual_review",
                "proposal_error": f"{type(exc).__name__}: {str(exc)[:1000]}",
            })

    proposals.sort(key=lambda row: row["report_id"])
    proposal_path = run_dir / "source-review-proposals.jsonl"
    _write_jsonl(proposal_path, proposals)
    proposal_digest = hashlib.sha256(proposal_path.read_bytes()).hexdigest()
    action_counts = dict(sorted(Counter(row["proposed_action"] for row in proposals).items()))
    summary = {
        "run_uid": str(run_id),
        "mode": "source_review_proposal",
        "recovery_run_uid": recovery_summary["run_uid"],
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "proposal_count": len(proposals),
        "action_counts": action_counts,
        "proposals_path": str(proposal_path.relative_to(PROJECT_ROOT)),
        "proposals_sha256": proposal_digest,
        "validator_version": VALIDATOR_VERSION,
    }
    _atomic_json(run_dir / "source-review-summary.json", summary)
    return summary


def propose_local(
    report_id: int,
    candidate_path: str,
    *,
    source_url: str | None = None,
    confirm_identity: bool = False,
    reviewed_by: str | None = None,
    review_run_uid: str | None = None,
) -> dict:
    """Create an immutable review proposal for a manually obtained PDF."""
    from app import app, db
    from models import Report

    if confirm_identity and not reviewed_by:
        raise ValueError("--reviewed-by is required with --confirm-identity")
    source_path = (PROJECT_ROOT / candidate_path).resolve()
    if source_path != PROJECT_ROOT and PROJECT_ROOT not in source_path.parents:
        raise ValueError("candidate path must stay inside the project root")
    raw_bytes = source_path.read_bytes()
    validation = validate_pdf_bytes(raw_bytes)
    if not validation.is_valid_pdf:
        raise ValueError(f"candidate is not a valid PDF: {validation.error}")

    with app.app_context():
        report = db.session.get(Report, report_id)
        if report is None:
            raise ValueError(f"report not found: {report_id}")
        previous_source_url = report.original_report_source_url
        resolved_source_url = (source_url or previous_source_url or "").strip()
        if source_url:
            parsed = urlparse(resolved_source_url)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                raise ValueError("--source-url must be an absolute HTTP(S) URL")
            if len(resolved_source_url) > 255:
                raise ValueError("--source-url exceeds the report URL field limit")
        row = {
            "report_id": report.id,
            "report_source_uid": str(report.source_uid),
            "report_title": report.report_title,
            "source_url": previous_source_url,
            "resolved_url": resolved_source_url,
            "update_report_source_url": bool(
                source_url and resolved_source_url != (previous_source_url or "")
            ),
            "database_raw_sha256": report.file_hash,
            "database_text_sha256": report.content_sha256,
            "database_file_size": report.file_size_bytes,
            "resolved_raw_sha256": validation.raw_sha256,
            "resolved_text_sha256": validation.text_sha256,
            "resolved_byte_size": validation.byte_size,
            "resolved_page_count": validation.page_count,
            "outcome": "manual_candidate",
            "checked_at": datetime.now(timezone.utc).isoformat(),
        }

    run_id = uuid.UUID(review_run_uid) if review_run_uid else uuid.uuid4()
    run_dir = PROJECT_ROOT / "storage/reconciliation/runs" / str(run_id)
    if run_dir.exists():
        raise FileExistsError(f"source review run is immutable and already exists: {run_dir}")
    run_dir.mkdir(parents=True)
    evidence = identity_evidence(row, raw_bytes)
    rendered_path = _render_first_page(raw_bytes, validation.raw_sha256, run_dir)
    relative_source = source_path.relative_to(PROJECT_ROOT).as_posix()
    identity_confirmed = evidence["identity_confirmed"] or confirm_identity
    proposal = {
        **row,
        **evidence,
        "identity_confirmed": identity_confirmed,
        "automated_identity_confirmed": evidence["identity_confirmed"],
        "manual_identity_confirmed": confirm_identity,
        "identity_reviewed_by": reviewed_by,
        "source_path": relative_source,
        "rendered_title_page": rendered_path,
        "link_basis": "manual",
        "proposed_action": (
            "register_official_source" if identity_confirmed else "manual_review"
        ),
        "proposal_error": None,
    }
    proposals_path = run_dir / "source-review-proposals.jsonl"
    _write_jsonl(proposals_path, [proposal])
    digest = hashlib.sha256(proposals_path.read_bytes()).hexdigest()
    summary = {
        "run_uid": str(run_id),
        "mode": "local_source_review_proposal",
        "recovery_run_uid": None,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "proposal_count": 1,
        "action_counts": {proposal["proposed_action"]: 1},
        "proposals_path": proposals_path.relative_to(PROJECT_ROOT).as_posix(),
        "proposals_sha256": digest,
        "validator_version": VALIDATOR_VERSION,
    }
    _atomic_json(run_dir / "source-review-summary.json", summary)
    return summary


def apply(run_uid: str, actor: str | None = None) -> dict:
    from app import app, db
    from models import AssetReconciliationRun, Report, ReportAssetLink
    from services.pdf_assets.registration import register_report_pdf

    run_id = uuid.UUID(run_uid)
    run_dir = PROJECT_ROOT / "storage/reconciliation/runs" / str(run_id)
    summary_path = run_dir / "source-review-summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"source review summary not found: {summary_path}")
    summary = json.loads(summary_path.read_text("utf-8"))
    proposals_path = PROJECT_ROOT / summary["proposals_path"]
    digest = hashlib.sha256(proposals_path.read_bytes()).hexdigest()
    if digest != summary.get("proposals_sha256"):
        raise ValueError("source review proposal digest does not match reviewed run")
    proposals = load_jsonl(proposals_path)
    actor = actor or getpass.getuser()

    results: list[dict] = []
    with app.app_context():
        audit_run = db.session.get(AssetReconciliationRun, run_id)
        if audit_run is not None and audit_run.status == "completed":
            return audit_run.summary
        if audit_run is None:
            audit_run = AssetReconciliationRun(
                id=run_id,
                mode="apply",
                status="running",
                actor=actor,
                host=platform.node(),
                validator_version=VALIDATOR_VERSION,
                selection_scope={
                    "official_source_review": True,
                    "recovery_run_uid": summary["recovery_run_uid"],
                },
                summary=summary,
                proposals_path=summary["proposals_path"],
                manifest_sha256=digest,
            )
            db.session.add(audit_run)
            db.session.commit()

        for proposal in proposals:
            report_id = proposal["report_id"]
            if proposal["proposed_action"] != "register_official_source":
                results.append({
                    "report_id": report_id,
                    "outcome": "skipped_manual_review",
                    "reason": proposal.get("proposal_error") or "identity not confirmed",
                })
                continue
            try:
                source_path = (PROJECT_ROOT / proposal["source_path"]).resolve()
                if PROJECT_ROOT not in source_path.parents:
                    raise ValueError("review source path escapes the project root")
                raw_bytes = source_path.read_bytes()
                validation = validate_pdf_bytes(raw_bytes)
                if not validation.is_valid_pdf:
                    raise ValueError("reviewed source is no longer a valid PDF")
                if validation.raw_sha256 != proposal["resolved_raw_sha256"]:
                    raise ValueError("reviewed source bytes changed after proposal")
                report = db.session.get(Report, report_id)
                if report is None:
                    raise ValueError("report no longer exists")
                if report.file_hash != proposal.get("database_raw_sha256"):
                    raise ValueError("historical report hash changed after proposal")
                if (
                    proposal.get("update_report_source_url")
                    and report.original_report_source_url != proposal.get("source_url")
                ):
                    raise ValueError("report source URL changed after proposal")

                active_link = ReportAssetLink.query.filter(
                    ReportAssetLink.report_id == report_id,
                    ReportAssetLink.is_primary.is_(True),
                    ReportAssetLink.review_status == "verified",
                    ReportAssetLink.superseded_at.is_(None),
                ).one_or_none()
                if active_link is not None and active_link.asset.raw_sha256 != validation.raw_sha256:
                    active_link.is_primary = False
                    active_link.review_status = "superseded"
                    active_link.superseded_at = datetime.now(timezone.utc)
                    active_link.superseded_by_run_id = run_id
                    db.session.flush()

                previous_source_url = report.original_report_source_url
                if proposal.get("update_report_source_url"):
                    report.original_report_source_url = proposal["resolved_url"]
                    if active_link is not None:
                        active_link.source_url = proposal["resolved_url"]

                asset, _, storage_key = register_report_pdf(
                    db.session,
                    report,
                    raw_bytes,
                    actor=actor,
                    source_path=proposal["source_path"],
                    link_basis=proposal.get("link_basis", "source_url"),
                    run_id=run_id,
                    project_root=PROJECT_ROOT,
                )
                if active_link is not None and active_link.asset_id != asset.id:
                    active_link.superseded_by_asset_id = asset.id
                db.session.commit()
                results.append({
                    "report_id": report_id,
                    "outcome": "linked_official_source",
                    "asset_uid": str(asset.id),
                    "raw_sha256": asset.raw_sha256,
                    "storage_key": storage_key,
                    "previous_source_url": previous_source_url,
                    "source_url": report.original_report_source_url,
                })
            except Exception as exc:
                db.session.rollback()
                results.append({
                    "report_id": report_id,
                    "outcome": "failed",
                    "error": f"{type(exc).__name__}: {str(exc)[:1000]}",
                })

        results_path = run_dir / "source-review-results.jsonl"
        _write_jsonl(results_path, results)
        counts = dict(sorted(Counter(row["outcome"] for row in results).items()))
        final_summary = {
            **summary,
            "apply_counts": counts,
            "results_path": str(results_path.relative_to(PROJECT_ROOT)),
            "applied_at": datetime.now(timezone.utc).isoformat(),
        }
        _atomic_json(run_dir / "source-review-apply-summary.json", final_summary)
        audit_run = db.session.get(AssetReconciliationRun, run_id)
        audit_run.summary = final_summary
        audit_run.results_path = str(results_path.relative_to(PROJECT_ROOT))
        audit_run.completed_at = datetime.now(timezone.utc)
        audit_run.status = "partial" if counts.get("failed") else "completed"
        db.session.commit()
    return final_summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    propose_parser = subparsers.add_parser("propose")
    propose_parser.add_argument("--recovery-run-uid", required=True)
    local_parser = subparsers.add_parser("propose-local")
    local_parser.add_argument("--report-id", required=True, type=int)
    local_parser.add_argument("--path", required=True)
    local_parser.add_argument(
        "--source-url",
        help="Reviewed official URL used to obtain the candidate; updates the report on apply",
    )
    local_parser.add_argument("--confirm-identity", action="store_true")
    local_parser.add_argument("--reviewed-by")
    apply_parser = subparsers.add_parser("apply")
    apply_parser.add_argument("--run-uid", required=True)
    apply_parser.add_argument("--actor")
    args = parser.parse_args()

    if args.command == "propose":
        result = propose(args.recovery_run_uid)
    elif args.command == "propose-local":
        result = propose_local(
            args.report_id,
            args.path,
            source_url=args.source_url,
            confirm_identity=args.confirm_identity,
            reviewed_by=args.reviewed_by,
        )
    else:
        result = apply(args.run_uid, actor=args.actor)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
