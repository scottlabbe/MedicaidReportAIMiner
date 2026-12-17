"""Probe and recover unresolved report PDFs with immutable evidence manifests.

Probe first; it performs no database or canonical-storage writes::

    python -m scripts.recover_pdf_assets --probe --workers 6

After reviewing the generated run, apply only exact historical raw-hash matches::

    python -m scripts.recover_pdf_assets --apply --run-uid <uuid>

Text-only matches and changed source files are deliberately held for review.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import getpass
import hashlib
import json
import platform
from pathlib import Path
import subprocess
import sys
from typing import Any
import uuid

import requests


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from services.pdf_assets.inventory import (  # noqa: E402
    _atomic_json,
    _write_jsonl,
    load_jsonl,
    scan_pdf_candidates,
)
from services.pdf_assets.validation import VALIDATOR_VERSION, validate_pdf_bytes  # noqa: E402
from utils.download_policy import (  # noqa: E402
    NonPdfDownloadError,
    extract_pdf_candidate_urls,
    is_pdf_content,
    require_pdf_content,
)


REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
    )
}
REQUEST_TIMEOUT = (10, 45)


def _fetch_url(url: str) -> tuple[bytes, str]:
    """Fetch with requests, then securely fall back to the system curl stack."""
    try:
        response = requests.get(url, headers=REQUEST_HEADERS, timeout=REQUEST_TIMEOUT)
        response.raise_for_status()
        return response.content, response.url
    except requests.RequestException as requests_error:
        marker = b"\n__MEDICAID_REPORT_EFFECTIVE_URL__="
        try:
            completed = subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--location",
                    "--silent",
                    "--show-error",
                    "--connect-timeout",
                    str(REQUEST_TIMEOUT[0]),
                    "--max-time",
                    str(REQUEST_TIMEOUT[1] + REQUEST_TIMEOUT[0]),
                    "--user-agent",
                    REQUEST_HEADERS["User-Agent"],
                    "--write-out",
                    marker.decode("ascii") + "%{url_effective}",
                    url,
                ],
                check=True,
                capture_output=True,
                timeout=sum(REQUEST_TIMEOUT) + 5,
            )
            content, separator, effective_url = completed.stdout.rpartition(marker)
            if not separator:
                raise ValueError("curl response did not include its effective URL")
            return content, effective_url.decode("utf-8", errors="replace").strip()
        except (OSError, subprocess.SubprocessError, ValueError) as curl_error:
            raise requests_error from curl_error


def _download_pdf(url: str) -> tuple[bytes, str]:
    """Download a direct PDF or resolve an explicit PDF from a landing page."""
    content, resolved_url = _fetch_url(url)
    if is_pdf_content(content):
        return content, resolved_url
    html = content.decode("utf-8", errors="replace")
    for candidate_url in extract_pdf_candidate_urls(html, resolved_url):
        try:
            candidate_content, candidate_resolved_url = _fetch_url(candidate_url)
        except requests.RequestException:
            continue
        if is_pdf_content(candidate_content):
            return candidate_content, candidate_resolved_url
    require_pdf_content(content, resolved_url)
    raise AssertionError("require_pdf_content should have raised")


def _unresolved_report_snapshots(limit: int | None = None) -> list[dict]:
    from app import app, db
    from models import Report, ReportAssetLink

    with app.app_context():
        linked_ids = db.session.query(ReportAssetLink.report_id).filter(
            ReportAssetLink.is_primary.is_(True),
            ReportAssetLink.review_status == "verified",
            ReportAssetLink.superseded_at.is_(None),
        )
        query = Report.query.filter(~Report.id.in_(linked_ids)).order_by(Report.id)
        if limit is not None:
            query = query.limit(limit)
        rows = [
            {
                "report_id": report.id,
                "report_source_uid": str(report.source_uid),
                "report_title": report.report_title,
                "source_url": report.original_report_source_url or "",
                "database_raw_sha256": report.file_hash,
                "database_text_sha256": report.content_sha256,
                "database_file_size": report.file_size_bytes,
            }
            for report in query.all()
        ]
        db.session.rollback()
        return rows


def _local_paths_by_raw_hash() -> dict[str, list[str]]:
    paths: dict[str, list[str]] = defaultdict(list)
    for row in scan_pdf_candidates(project_root=PROJECT_ROOT):
        if row["validation_status"] == "verified_pdf":
            paths[row["raw_sha256"]].append(row["path"])
    return {raw_hash: sorted(values) for raw_hash, values in paths.items()}


def evaluate_source(report: dict, local_paths: dict[str, list[str]]) -> dict:
    """Return one inspectable recovery classification without persisting bytes."""
    result = {**report, "checked_at": datetime.now(timezone.utc).isoformat()}
    url = (report.get("source_url") or "").strip()
    if not url.lower().startswith(("http://", "https://")):
        return {**result, "outcome": "no_source_url", "error": None}

    try:
        raw_bytes, resolved_url = _download_pdf(url)
    except NonPdfDownloadError as exc:
        return {
            **result,
            "outcome": "non_pdf_response",
            "error": str(exc)[:1000],
        }
    except Exception as exc:
        return {
            **result,
            "outcome": "download_failed",
            "error": f"{type(exc).__name__}: {str(exc)[:1000]}",
        }

    validation = validate_pdf_bytes(raw_bytes)
    resolved = {
        **result,
        "resolved_url": resolved_url,
        "resolved_raw_sha256": validation.raw_sha256,
        "resolved_text_sha256": validation.text_sha256,
        "resolved_byte_size": validation.byte_size,
        "resolved_page_count": validation.page_count,
        "local_candidate_paths": local_paths.get(validation.raw_sha256, []),
    }
    if not validation.is_valid_pdf:
        return {
            **resolved,
            "outcome": "invalid_pdf",
            "error": validation.error,
        }
    if validation.raw_sha256 == report.get("database_raw_sha256"):
        return {**resolved, "outcome": "recoverable_raw", "error": None}
    if (
        validation.text_sha256
        and validation.text_sha256 == report.get("database_text_sha256")
    ):
        return {**resolved, "outcome": "review_text_match", "error": None}
    return {**resolved, "outcome": "source_changed", "error": None}


def probe(*, workers: int = 6, limit: int | None = None, run_uid: str | None = None) -> dict:
    run_id = uuid.UUID(run_uid) if run_uid else uuid.uuid4()
    run_dir = PROJECT_ROOT / "storage/reconciliation/runs" / str(run_id)
    if run_dir.exists():
        raise FileExistsError(f"recovery run is immutable and already exists: {run_dir}")
    run_dir.mkdir(parents=True)

    reports = _unresolved_report_snapshots(limit)
    local_paths = _local_paths_by_raw_hash()
    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = {
            executor.submit(evaluate_source, report, local_paths): report["report_id"]
            for report in reports
        }
        for future in as_completed(futures):
            row = future.result()
            results.append(row)
            print(
                f"[{len(results)}/{len(reports)}] report {row['report_id']}: "
                f"{row['outcome']}",
                flush=True,
            )

    results.sort(key=lambda row: row["report_id"])
    results_path = run_dir / "recovery-results.jsonl"
    _write_jsonl(results_path, results)
    results_sha256 = hashlib.sha256(results_path.read_bytes()).hexdigest()
    counts = dict(sorted(Counter(row["outcome"] for row in results).items()))
    summary = {
        "run_uid": str(run_id),
        "mode": "recovery_probe",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "report_count": len(reports),
        "outcome_counts": counts,
        "results_path": str(results_path.relative_to(PROJECT_ROOT)),
        "results_sha256": results_sha256,
        "workers": max(1, workers),
        "validator_version": VALIDATOR_VERSION,
    }
    _atomic_json(run_dir / "recovery-summary.json", summary)
    return summary


def apply(run_uid: str, *, actor: str | None = None) -> dict:
    from app import app, db
    from models import AssetReconciliationRun, Report
    from services.pdf_assets.registration import register_report_pdf

    run_id = uuid.UUID(run_uid)
    run_dir = PROJECT_ROOT / "storage/reconciliation/runs" / str(run_id)
    summary_path = run_dir / "recovery-summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"recovery probe summary not found: {summary_path}")
    summary = json.loads(summary_path.read_text("utf-8"))
    results_path = PROJECT_ROOT / summary["results_path"]
    digest = hashlib.sha256(results_path.read_bytes()).hexdigest()
    if digest != summary.get("results_sha256"):
        raise ValueError("recovery results digest does not match reviewed probe")

    actor = actor or getpass.getuser()
    probe_rows = load_jsonl(results_path)
    apply_rows: list[dict] = []
    with app.app_context():
        run = db.session.get(AssetReconciliationRun, run_id)
        if run is not None and run.status == "completed":
            return run.summary
        if run is None:
            run = AssetReconciliationRun(
                id=run_id,
                mode="apply",
                status="running",
                actor=actor,
                host=platform.node(),
                validator_version=VALIDATOR_VERSION,
                selection_scope={"source_recovery": True},
                summary=summary,
                results_path=summary["results_path"],
                manifest_sha256=digest,
            )
            db.session.add(run)
            db.session.commit()

        for probe_row in probe_rows:
            report_id = probe_row["report_id"]
            if probe_row["outcome"] != "recoverable_raw":
                apply_rows.append({
                    "report_id": report_id,
                    "outcome": "skipped_review_required",
                    "reason": probe_row["outcome"],
                })
                continue
            try:
                raw_bytes, resolved_url = _download_pdf(probe_row["source_url"])
                validation = validate_pdf_bytes(raw_bytes)
                if not validation.is_valid_pdf:
                    raise ValueError("source no longer returns a valid PDF")
                if validation.raw_sha256 != probe_row["resolved_raw_sha256"]:
                    raise ValueError("source PDF changed after the reviewed probe")
                report = db.session.get(Report, report_id)
                if report is None:
                    raise ValueError("report no longer exists")
                if report.file_hash != probe_row["database_raw_sha256"]:
                    raise ValueError("database raw hash changed after the reviewed probe")
                asset, _, storage_key = register_report_pdf(
                    db.session,
                    report,
                    raw_bytes,
                    actor=actor,
                    source_path=resolved_url,
                    link_basis="raw_sha256",
                    run_id=run_id,
                    project_root=PROJECT_ROOT,
                )
                db.session.commit()
                apply_rows.append({
                    "report_id": report_id,
                    "outcome": "linked",
                    "asset_uid": str(asset.id),
                    "storage_key": storage_key,
                })
            except Exception as exc:
                db.session.rollback()
                apply_rows.append({
                    "report_id": report_id,
                    "outcome": "failed",
                    "error": f"{type(exc).__name__}: {str(exc)[:1000]}",
                })

        apply_path = run_dir / "recovery-apply-results.jsonl"
        _write_jsonl(apply_path, apply_rows)
        apply_counts = dict(sorted(Counter(row["outcome"] for row in apply_rows).items()))
        final_summary = {
            **summary,
            "apply_counts": apply_counts,
            "apply_results_path": str(apply_path.relative_to(PROJECT_ROOT)),
            "applied_at": datetime.now(timezone.utc).isoformat(),
        }
        _atomic_json(run_dir / "recovery-apply-summary.json", final_summary)
        run = db.session.get(AssetReconciliationRun, run_id)
        run.summary = final_summary
        run.results_path = str(apply_path.relative_to(PROJECT_ROOT))
        run.completed_at = datetime.now(timezone.utc)
        run.status = "partial" if apply_counts.get("failed") else "completed"
        db.session.commit()
    return final_summary


def export_review(run_uid: str) -> dict:
    """Create a human-readable CSV view without modifying the immutable run."""
    run_id = uuid.UUID(run_uid)
    run_dir = PROJECT_ROOT / "storage/reconciliation/runs" / str(run_id)
    summary_path = run_dir / "recovery-summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"recovery probe summary not found: {summary_path}")
    summary = json.loads(summary_path.read_text("utf-8"))
    results_path = PROJECT_ROOT / summary["results_path"]
    digest = hashlib.sha256(results_path.read_bytes()).hexdigest()
    if digest != summary.get("results_sha256"):
        raise ValueError("recovery results digest does not match the probe summary")

    review_rows = [
        row for row in load_jsonl(results_path)
        if row["outcome"] != "recoverable_raw"
    ]
    export_path = PROJECT_ROOT / "exports" / f"pdf-recovery-review-{run_id}.csv"
    export_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "report_id",
        "report_source_uid",
        "report_title",
        "outcome",
        "source_url",
        "resolved_url",
        "resolved_raw_sha256",
        "resolved_text_sha256",
        "resolved_page_count",
        "resolved_byte_size",
        "local_candidate_paths",
        "error",
    ]
    with export_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in review_rows:
            writer.writerow({
                **row,
                "local_candidate_paths": "; ".join(row.get("local_candidate_paths", [])),
            })
    return {
        "run_uid": str(run_id),
        "review_count": len(review_rows),
        "review_csv_path": str(export_path.relative_to(PROJECT_ROOT)),
        "review_csv_sha256": hashlib.sha256(export_path.read_bytes()).hexdigest(),
        "source_results_sha256": digest,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--probe", action="store_true", help="Download and classify only")
    mode.add_argument("--apply", action="store_true", help="Apply reviewed exact matches")
    mode.add_argument(
        "--export-review",
        action="store_true",
        help="Export a human-readable CSV from an immutable probe",
    )
    parser.add_argument("--run-uid", help="Probe run UUID; required with --apply")
    parser.add_argument("--workers", type=int, default=6, help="Concurrent probe downloads")
    parser.add_argument("--limit", type=int, help="Limit unresolved reports for testing")
    parser.add_argument("--actor", help="Identity recorded on applied links")
    args = parser.parse_args()
    if (args.apply or args.export_review) and not args.run_uid:
        parser.error("--apply and --export-review require --run-uid from a probe")

    if args.probe:
        summary = probe(workers=args.workers, limit=args.limit)
    elif args.apply:
        summary = apply(args.run_uid, actor=args.actor)
    else:
        summary = export_review(args.run_uid)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
