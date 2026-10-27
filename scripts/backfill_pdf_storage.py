"""
Backfill storage/pdfs/ for existing reports by re-downloading source URLs.

For each report without a stored PDF, downloads original_report_source_url,
verifies the bytes against the report's file_hash or content_sha256, and on a
match saves the file and sets pdf_storage_path. Mismatched or failed downloads
are reported and skipped; the script is idempotent and safe to re-run.

Usage:
    python -m scripts.backfill_pdf_storage
    python -m scripts.backfill_pdf_storage --limit 10
    python -m scripts.backfill_pdf_storage --dry-run
"""
from __future__ import annotations

import argparse
import hashlib
import io
import sys

import fitz
import requests
from sqlalchemy.exc import OperationalError

from app import app, db
from models import Report
from utils.pdf_storage import has_stored_pdf, save_pdf_bytes, pdf_relative_path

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


def _record_path_with_retry(report_id: int, relative_path: str, attempts: int = 3) -> bool:
    """
    Set pdf_storage_path on a report, reconnecting if the DB connection died.

    Serverless Postgres (Neon) closes idle connections; downloads between
    commits can outlast that idle window, so retry on OperationalError.
    """
    for attempt in range(attempts):
        try:
            report = db.session.get(Report, report_id)
            if report is not None:
                report.pdf_storage_path = relative_path
            db.session.commit()
            return True
        except OperationalError as e:
            db.session.rollback()
            if attempt == attempts - 1:
                print(f"  DB error persisting report {report_id}: {e}", flush=True)
    return False


def backfill(limit: int | None = None, dry_run: bool = False) -> dict:
    stats = {
        "already_stored": [],
        "saved": [],
        "no_url": [],
        "download_failed": [],
        "hash_mismatch": [],
        "db_error": [],
    }

    with app.app_context():
        reports = db.session.query(Report).order_by(Report.id).all()
        candidates = []
        for report in reports:
            if has_stored_pdf(report):
                # Record the path if the file exists but the column is empty.
                if not report.pdf_storage_path and report.content_sha256 and not dry_run:
                    report.pdf_storage_path = pdf_relative_path(report.content_sha256)
                    db.session.commit()
                stats["already_stored"].append(report.id)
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
                resp = requests.get(url, headers=REQUEST_HEADERS, timeout=REQUEST_TIMEOUT)
                resp.raise_for_status()
                pdf_bytes = resp.content
            except Exception as e:
                stats["download_failed"].append((report["id"], url, str(e)[:120]))
                continue

            file_hash = hashlib.sha256(pdf_bytes).hexdigest()
            matches = file_hash == report["file_hash"]
            content_hash = None
            if not matches:
                content_hash = content_hash_of(pdf_bytes)
                matches = content_hash is not None and content_hash == report["content_sha256"]

            if not matches:
                stats["hash_mismatch"].append((report["id"], url))
                continue

            if dry_run:
                stats["saved"].append(report["id"])
                continue

            storage_hash = report["content_sha256"] or content_hash or content_hash_of(pdf_bytes)
            if storage_hash is None:
                stats["hash_mismatch"].append((report["id"], url))
                continue

            relative_path = save_pdf_bytes(storage_hash, pdf_bytes)
            if _record_path_with_retry(report["id"], relative_path):
                stats["saved"].append(report["id"])
                print(f"  saved report {report['id']}: {relative_path}", flush=True)
            else:
                stats["db_error"].append((report["id"], relative_path))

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
    print(f"Hash mismatch:    {len(stats['hash_mismatch'])}")
    print(f"DB errors:        {len(stats['db_error'])}")

    if stats["no_url"]:
        print("\nNo usable URL (need one-time manual re-upload):")
        for rid, url in stats["no_url"]:
            print(f"  report {rid}: {url}")
    if stats["download_failed"]:
        print("\nDownload failures:")
        for rid, url, err in stats["download_failed"]:
            print(f"  report {rid}: {err} <- {url}")
    if stats["hash_mismatch"]:
        print("\nHash mismatches (source file changed since ingestion; not saved):")
        for rid, url in stats["hash_mismatch"]:
            print(f"  report {rid}: {url}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
