"""
Backfill immutable PDF assets for existing reports by re-downloading source URLs.

For each report without an active asset link, downloads
original_report_source_url and registers the bytes only when their raw SHA-256
exactly matches the report's recorded file_hash. A download that matches only by
extracted text is a possible new version and is held for review. Reports whose
only copy is an unregistered legacy file are left for reconciliation
(``python -m scripts.pdf_assets reconcile --dry-run``) rather than linked here.
Mismatched, non-PDF, or failed downloads are reported and skipped; the script is
idempotent and safe to re-run.

Usage:
    python -m scripts.backfill_pdf_storage
    python -m scripts.backfill_pdf_storage --limit 10
    python -m scripts.backfill_pdf_storage --dry-run
"""
from __future__ import annotations

import argparse
import hashlib
import io
from pathlib import Path
import sys

import fitz
import requests
from sqlalchemy.exc import OperationalError

from app import app, db
from models import Report
from utils.download_policy import (
    NonPdfDownloadError,
    extract_pdf_candidate_urls,
    is_pdf_content,
    require_pdf_content,
)
from services.pdf_assets.resolution import active_primary_link, legacy_candidates

PROJECT_ROOT = Path(__file__).resolve().parents[1]

REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
    )
}
REQUEST_TIMEOUT = 45


def content_hash_of(pdf_bytes: bytes) -> str | None:
    try:
        doc = fitz.open(stream=io.BytesIO(pdf_bytes), filetype="pdf")
        text = ""
        for page in doc:
            text += page.get_text()
        doc.close()
        return hashlib.sha256(text.encode("utf-8")).hexdigest()
    except Exception:
        return None


def _register_pdf_with_retry(
    report_id: int,
    pdf_bytes: bytes,
    source_path: str,
    attempts: int = 3,
) -> bool:
    """
    Set pdf_storage_path on a report, reconnecting if the DB connection died.

    Serverless Postgres (Neon) closes idle connections; downloads between
    commits can outlast that idle window, so retry on OperationalError.
    """
    for attempt in range(attempts):
        try:
            from services.pdf_assets.registration import register_report_pdf

            report = db.session.get(Report, report_id)
            if report is not None:
                _, _, storage_key = register_report_pdf(
                    db.session,
                    report,
                    pdf_bytes,
                    actor="pdf-storage-backfill",
                    source_path=source_path,
                )
                report.pdf_storage_path = storage_key
            db.session.commit()
            return True
        except OperationalError as e:
            db.session.rollback()
            if attempt == attempts - 1:
                print(f"  DB error persisting report {report_id}: {e}", flush=True)
    return False


def _download_pdf(url: str) -> tuple[bytes, str]:
    """Download a PDF or resolve an explicit PDF link from a landing page."""
    response = requests.get(url, headers=REQUEST_HEADERS, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    if is_pdf_content(response.content):
        return response.content, response.url
    for candidate_url in extract_pdf_candidate_urls(response.text, response.url):
        try:
            candidate = requests.get(
                candidate_url,
                headers=REQUEST_HEADERS,
                timeout=REQUEST_TIMEOUT,
            )
            candidate.raise_for_status()
        except requests.RequestException:
            continue
        if is_pdf_content(candidate.content):
            return candidate.content, candidate.url
    require_pdf_content(response.content, response.url)
    raise AssertionError("require_pdf_content should have raised")


def backfill(limit: int | None = None, dry_run: bool = False) -> dict:
    stats = {
        "already_stored": [],
        "saved": [],
        "no_url": [],
        "download_failed": [],
        "invalid_download": [],
        "hash_mismatch": [],
        "text_match_review": [],
        "legacy_unregistered": [],
        "db_error": [],
    }

    with app.app_context():
        reports = db.session.query(Report).order_by(Report.id).all()
        candidates = []
        for report in reports:
            if active_primary_link(report, db.session) is not None:
                stats["already_stored"].append(report.id)
                continue
            existing_legacy = [
                path for path in legacy_candidates(report)
                if (PROJECT_ROOT / path).is_file()
            ]
            if existing_legacy:
                # Local files are linked only through reviewed reconciliation.
                stats["legacy_unregistered"].append((report.id, existing_legacy[0]))
                continue
            # Copy plain values so we can release the DB connection while
            # downloading (downloads can outlast the server's idle timeout).
            candidates.append({
                "id": report.id,
                "url": report.original_report_source_url or "",
                "file_hash": report.file_hash,
                "content_sha256": report.content_sha256,
            })

        db.session.rollback()  # close the read transaction before downloading

        if limit is not None:
            candidates = candidates[:limit]

        for report in candidates:
            url = report["url"]
            if not url.lower().startswith(("http://", "https://")):
                stats["no_url"].append((report["id"], url or "(empty)"))
                continue

            try:
                pdf_bytes, resolved_url = _download_pdf(url)
            except NonPdfDownloadError as e:
                stats["invalid_download"].append((report["id"], url, str(e)[:120]))
                continue
            except Exception as e:
                stats["download_failed"].append((report["id"], url, str(e)[:120]))
                continue

            from services.pdf_assets.validation import validate_pdf_bytes
            validation = validate_pdf_bytes(pdf_bytes)
            if not validation.is_valid_pdf:
                stats["invalid_download"].append((
                    report["id"],
                    resolved_url,
                    f"{validation.validation_status}: {validation.error or 'validation failed'}",
                ))
                continue

            file_hash = hashlib.sha256(pdf_bytes).hexdigest()
            if file_hash != report["file_hash"]:
                content_hash = content_hash_of(pdf_bytes)
                if content_hash is not None and content_hash == report["content_sha256"]:
                    # Same text, different bytes: a possible new version.
                    stats["text_match_review"].append((report["id"], resolved_url))
                else:
                    stats["hash_mismatch"].append((report["id"], url))
                continue

            if dry_run:
                stats["saved"].append(report["id"])
                continue

            if _register_pdf_with_retry(report["id"], pdf_bytes, resolved_url):
                stats["saved"].append(report["id"])
                print(f"  saved report {report['id']} from {resolved_url}", flush=True)
            else:
                stats["db_error"].append((report["id"], resolved_url))

    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None, help="Max reports to process")
    parser.add_argument("--dry-run", action="store_true", help="Verify only, save nothing")
    args = parser.parse_args()

    stats = backfill(limit=args.limit, dry_run=args.dry_run)

    print("\n=== Backfill summary ===")
    print(f"Already stored:   {len(stats['already_stored'])}")
    print(f"Saved{' (dry run)' if args.dry_run else ''}:            {len(stats['saved'])}")
    print(f"No usable URL:    {len(stats['no_url'])}")
    print(f"Download failed:  {len(stats['download_failed'])}")
    print(f"Non-PDF response: {len(stats['invalid_download'])}")
    print(f"Hash mismatch:    {len(stats['hash_mismatch'])}")
    print(f"Text-only match:  {len(stats['text_match_review'])}")
    print(f"Legacy file only: {len(stats['legacy_unregistered'])}")
    print(f"DB errors:        {len(stats['db_error'])}")

    if stats["no_url"]:
        print("\nNo usable URL (need one-time manual re-upload):")
        for rid, url in stats["no_url"]:
            print(f"  report {rid}: {url}")
    if stats["download_failed"]:
        print("\nDownload failures:")
        for rid, url, err in stats["download_failed"]:
            print(f"  report {rid}: {err} <- {url}")
    if stats["invalid_download"]:
        print("\nNon-PDF responses:")
        for rid, url, err in stats["invalid_download"]:
            print(f"  report {rid}: {err} <- {url}")
    if stats["hash_mismatch"]:
        print("\nHash mismatches (source file changed since ingestion; not saved):")
        for rid, url in stats["hash_mismatch"]:
            print(f"  report {rid}: {url}")
    if stats["text_match_review"]:
        print("\nSame text, different bytes (possible new version; review before linking):")
        for rid, url in stats["text_match_review"]:
            print(f"  report {rid}: {url}")
    if stats["legacy_unregistered"]:
        print("\nUnregistered legacy files (run `python -m scripts.pdf_assets reconcile --dry-run`):")
        for rid, path in stats["legacy_unregistered"]:
            print(f"  report {rid}: {path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
