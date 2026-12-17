"""Validate and queue discovery candidates without approving or processing them."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import psycopg2
from dotenv import load_dotenv
from psycopg2.extras import Json, RealDictCursor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DISCOVERY_PENDING_ROOT = (PROJECT_ROOT / "storage" / "discovery" / "pending").resolve()
TRACKING_PARAMETER = re.compile(r"^(utm_|fbclid$|gclid$)", re.IGNORECASE)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def row_value(row: Any, name: str, default: Any = None) -> Any:
    if isinstance(row, dict):
        return row.get(name, default)
    return getattr(row, name, default)


def normalize_identity(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def normalize_title(value: str) -> str:
    return normalize_identity(value)


def normalize_url(value: str) -> str:
    parts = urlsplit(value.strip())
    if parts.scheme not in {"http", "https"} or not parts.netloc:
        raise ValueError(f"invalid public URL: {value!r}")
    hostname = (parts.hostname or "").lower()
    port = f":{parts.port}" if parts.port else ""
    netloc = f"{hostname}{port}"
    query = urlencode(sorted(
        (key, item) for key, item in parse_qsl(parts.query, keep_blank_values=True)
        if not TRACKING_PARAMETER.match(key)
    ))
    path = parts.path if parts.path == "/" else parts.path.rstrip("/")
    return urlunsplit((parts.scheme.lower(), netloc, path, query, ""))


def date_parts(value: str | None) -> tuple[int | None, int | None, int | None]:
    if not value:
        return None, None, None
    match = re.fullmatch(r"(\d{4})(?:-(\d{2}))?(?:-(\d{2}))?", value)
    if not match:
        raise ValueError(f"invalid publication_date: {value!r}")
    return tuple(int(item) if item else None for item in match.groups())  # type: ignore[return-value]


def stable_candidate_key(candidate: "Candidate") -> str:
    if candidate.candidate_key:
        return candidate.candidate_key
    if candidate.file_sha256:
        identity = f"file:{candidate.file_sha256}"
    elif candidate.publisher and candidate.report_number:
        identity = (
            f"publisher-number:{normalize_identity(candidate.publisher)}:"
            f"{normalize_identity(candidate.report_number)}"
        )
    elif candidate.pdf_url:
        identity = f"pdf:{normalize_url(candidate.pdf_url)}"
    else:
        identity = (
            f"title-date:{normalize_title(candidate.title)}:"
            f"{candidate.publication_date or ''}"
        )
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


@dataclass
class Candidate:
    title: str
    landing_url: str
    publisher: str
    relevance_reason: str
    publication_date: str | None = None
    report_number: str | None = None
    pdf_url: str | None = None
    jurisdiction: str | None = None
    candidate_key: str | None = None
    file_sha256: str | None = None
    text_sha256: str | None = None
    staged_path: str | None = None
    source_ids: list[str] = field(default_factory=list)
    possible_duplicate_ids: list[int] = field(default_factory=list)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Candidate":
        title = str(value.get("title") or "").strip()
        landing_url = str(value.get("landing_url") or "").strip()
        publisher = str(value.get("publisher") or "").strip()
        relevance_reason = str(
            value.get("relevance_reason") or value.get("medicaid_relevance") or ""
        ).strip()
        if not all([title, landing_url, publisher, relevance_reason]):
            raise ValueError(
                "candidate requires title, landing_url, publisher, and relevance_reason"
            )
        normalize_url(landing_url)
        pdf_url = str(value.get("pdf_url") or "").strip() or None
        if pdf_url:
            normalize_url(pdf_url)
        publication_date = str(value.get("publication_date") or "").strip() or None
        date_parts(publication_date)
        possible_ids = sorted({int(item) for item in value.get("possible_duplicate_ids", [])})
        if any(item < 1 for item in possible_ids):
            raise ValueError("possible_duplicate_ids must contain positive integers")
        return cls(
            title=title,
            landing_url=landing_url,
            publisher=publisher,
            relevance_reason=relevance_reason,
            publication_date=publication_date,
            report_number=str(value.get("report_number") or "").strip() or None,
            pdf_url=pdf_url,
            jurisdiction=str(value.get("jurisdiction") or "").strip() or None,
            candidate_key=str(value.get("candidate_key") or "").strip() or None,
            file_sha256=str(value.get("file_sha256") or "").strip() or None,
            text_sha256=str(value.get("text_sha256") or "").strip() or None,
            staged_path=str(value.get("staged_path") or "").strip() or None,
            source_ids=sorted({str(item).strip() for item in value.get("source_ids", []) if str(item).strip()}),
            possible_duplicate_ids=possible_ids,
        )


def load_payload(path: str | None, ledger_path: str | None) -> dict[str, Any]:
    if ledger_path:
        rows = []
        with open(ledger_path, "r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"invalid ledger JSON on line {line_number}: {error}") from error
                if row.get("status") == "pending_review":
                    rows.append(row)
        return {"schema_version": 1, "candidates": rows, "source_failures": []}
    raw = Path(path).read_text("utf-8") if path else sys.stdin.read()
    if not raw.strip():
        raise ValueError("expected a discovery payload on stdin or via --input")
    parsed = json.loads(raw)
    if isinstance(parsed, list):
        return {"schema_version": 1, "candidates": parsed, "source_failures": []}
    if not isinstance(parsed, dict):
        raise ValueError("discovery payload must be an object or candidate array")
    return parsed


def resolve_staged_path(value: str | None) -> str | None:
    if not value:
        return None
    candidate = (PROJECT_ROOT / value).resolve() if not os.path.isabs(value) else Path(value).resolve()
    if DISCOVERY_PENDING_ROOT not in candidate.parents:
        raise ValueError("staged_path must be under storage/discovery/pending")
    if not candidate.is_file():
        raise ValueError(f"staged PDF is missing: {value}")
    return str(candidate.relative_to(PROJECT_ROOT))


def report_possible_duplicates(candidate: Candidate, report_rows: list[Any]) -> list[int]:
    year, month, day = date_parts(candidate.publication_date)
    duplicate_ids = set(candidate.possible_duplicate_ids)
    for report in report_rows:
        title_match = normalize_title(row_value(report, "report_title")) == normalize_title(candidate.title)
        date_match = (
            year is not None
            and row_value(report, "publication_year") == year
            and (month is None or row_value(report, "publication_month") == month)
            and (day is None or row_value(report, "publication_day") == day)
        )
        if title_match and date_match:
            duplicate_ids.add(row_value(report, "id"))
    return sorted(duplicate_ids)


def exact_report_match(candidate: Candidate, report_rows: list[Any]) -> Any | None:
    candidate_urls = {
        normalize_url(url) for url in [candidate.landing_url, candidate.pdf_url] if url
    }
    for report in report_rows:
        if candidate.file_sha256 and row_value(report, "file_hash") == candidate.file_sha256:
            return report
        if candidate.text_sha256 and row_value(report, "content_sha256") == candidate.text_sha256:
            return report
        source_url = row_value(report, "original_report_source_url")
        if source_url:
            try:
                if normalize_url(source_url) in candidate_urls:
                    return report
            except ValueError:
                pass
    return None


def queue_match(candidate: Candidate, queue_rows: list[Any]) -> Any | None:
    key = stable_candidate_key(candidate)
    candidate_urls = {
        normalize_url(url) for url in [candidate.landing_url, candidate.pdf_url] if url
    }
    publisher_number = (
        f"{normalize_identity(candidate.publisher)}:{normalize_identity(candidate.report_number)}"
        if candidate.report_number else None
    )
    for row in queue_rows:
        try:
            if normalize_url(row_value(row, "url")) in candidate_urls:
                return row
        except ValueError:
            pass
        metadata = (row_value(row, "document_metadata") or {}).get("discovery", {})
        if metadata.get("candidate_key") == key:
            return row
        if publisher_number and metadata.get("publisher") and metadata.get("report_number"):
            existing_identity = (
                f"{normalize_identity(metadata['publisher'])}:"
                f"{normalize_identity(metadata['report_number'])}"
            )
            if existing_identity == publisher_number:
                return row
        for url_key in ("landing_url", "pdf_url"):
            value = metadata.get(url_key)
            if not value:
                continue
            try:
                if normalize_url(value) in candidate_urls:
                    return row
            except ValueError:
                pass
    return None


def candidate_metadata(candidate: Candidate, possible_duplicate_ids: list[int]) -> dict[str, Any]:
    staged_path = resolve_staged_path(candidate.staged_path) if candidate.staged_path else None
    return {
        "candidate_key": stable_candidate_key(candidate),
        "publisher": candidate.publisher,
        "report_number": candidate.report_number,
        "publication_date": candidate.publication_date,
        "landing_url": normalize_url(candidate.landing_url),
        "pdf_url": normalize_url(candidate.pdf_url) if candidate.pdf_url else None,
        "jurisdiction": candidate.jurisdiction,
        "relevance_reason": candidate.relevance_reason,
        "source_ids": candidate.source_ids,
        "file_sha256": candidate.file_sha256,
        "text_sha256": candidate.text_sha256,
        "possible_duplicate_ids": possible_duplicate_ids,
        "staged_path": staged_path,
    }


def queue_candidates(
    payload: dict[str, Any],
    apply: bool,
    connection: Any,
) -> list[dict[str, Any]]:
    candidates = [Candidate.from_dict(value) for value in payload.get("candidates", [])]
    with connection.cursor(cursor_factory=RealDictCursor) as cursor:
        cursor.execute(
            """
            SELECT id, report_title, publication_year, publication_month,
                   publication_day, original_report_source_url, file_hash,
                   content_sha256
            FROM reports
            """
        )
        report_rows = cursor.fetchall()
        cursor.execute(
            """
            SELECT id, url, status, report_id, document_metadata
            FROM scraping_queue
            """
        )
        queue_rows = cursor.fetchall()
    results: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    for candidate in candidates:
        key = stable_candidate_key(candidate)
        if key in seen_keys:
            raise ValueError(f"duplicate candidate_key in payload: {key}")
        seen_keys.add(key)
        existing_report = exact_report_match(candidate, report_rows)
        if existing_report:
            results.append({
                "candidate_key": key,
                "title": candidate.title,
                "outcome": "already-in-corpus",
                "report_id": row_value(existing_report, "id"),
                "possible_duplicate_ids": [],
            })
            continue
        existing_queue = queue_match(candidate, queue_rows)
        if existing_queue:
            results.append({
                "candidate_key": key,
                "title": candidate.title,
                "outcome": "already-in-queue",
                "queue_id": row_value(existing_queue, "id"),
                "queue_status": row_value(existing_queue, "status"),
                "possible_duplicate_ids": [],
            })
            continue
        possible_ids = report_possible_duplicates(candidate, report_rows)
        metadata = candidate_metadata(candidate, possible_ids)
        queue_id = None
        if apply:
            document_metadata = {"discovery": metadata}
            if metadata["staged_path"]:
                document_metadata.update({
                    "file_path": metadata["staged_path"],
                    "original_filename": Path(metadata["staged_path"]).name,
                    "source_url": metadata["landing_url"],
                })
            url = metadata["landing_url"]
            classification = {
                    "is_medicaid_audit": True,
                    "confidence": 1.0,
                    "source": "medicaid-report-discovery",
                    "reasoning": candidate.relevance_reason,
                }
            with connection.cursor(cursor_factory=RealDictCursor) as cursor:
                cursor.execute(
                    """
                    INSERT INTO scraping_queue (
                        url, title, source_domain, document_metadata,
                        ai_classification, status, retry_count, created_at,
                        user_override
                    ) VALUES (
                        %s, %s, %s, %s, %s, 'pending_review', 0, NOW(), FALSE
                    )
                    ON CONFLICT (url) DO NOTHING
                    RETURNING id
                    """,
                    (
                        url,
                        candidate.title,
                        urlsplit(url).hostname,
                        Json(document_metadata),
                        Json(classification),
                    ),
                )
                inserted = cursor.fetchone()
                if inserted:
                    queue_id = inserted["id"]
                else:
                    cursor.execute("SELECT id FROM scraping_queue WHERE url = %s", (url,))
                    queue_id = cursor.fetchone()["id"]
            queue_rows.append({
                "id": queue_id,
                "url": url,
                "status": "pending_review",
                "report_id": None,
                "document_metadata": document_metadata,
            })
        results.append({
            "candidate_key": key,
            "title": candidate.title,
            "outcome": "queued-possible-duplicate" if possible_ids else "queued",
            "queue_id": queue_id,
            "queue_status": "pending_review",
            "possible_duplicate_ids": possible_ids,
        })
    if apply:
        connection.commit()
    else:
        connection.rollback()
    return results


def render_digest(results: list[dict[str, Any]], failures: list[dict[str, Any]]) -> str:
    new_items = [item for item in results if item["outcome"] == "queued"]
    duplicates = [item for item in results if item["outcome"] == "queued-possible-duplicate"]
    lines = [
        f"New reports: {len(new_items)}",
        f"Possible duplicates: {len(duplicates)}",
        f"Sources failed: {len(failures)}",
    ]
    for item in new_items:
        lines.append(f"- {item['title']} (queue {item.get('queue_id') or 'dry-run'})")
    for item in duplicates:
        ids = ", ".join(str(value) for value in item["possible_duplicate_ids"])
        lines.append(f"- Possible duplicate: {item['title']} (reports {ids})")
    for failure in failures:
        source = failure.get("source_id") or failure.get("publisher") or "unknown source"
        detail = failure.get("detail") or failure.get("error") or "failed"
        lines.append(f"- Source failed: {source}: {detail}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", help="JSON discovery payload")
    parser.add_argument("--ledger", help="legacy JSONL ledger to reconcile")
    parser.add_argument("--apply", action="store_true", help="queue new candidates")
    parser.add_argument("--json", action="store_true", help="emit machine-readable results")
    args = parser.parse_args()
    if args.input and args.ledger:
        parser.error("use only one of --input or --ledger")
    payload = load_payload(args.input, args.ledger)
    load_dotenv(PROJECT_ROOT / ".env")
    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        raise ValueError("DATABASE_URL is not configured")
    connection = psycopg2.connect(database_url, connect_timeout=10)
    try:
        connection.set_session(readonly=not args.apply)
        results = queue_candidates(payload, args.apply, connection)
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()
    failures = payload.get("source_failures", [])
    if args.json:
        print(json.dumps({
            "mode": "apply" if args.apply else "dry-run",
            "results": results,
            "source_failures": failures,
        }, indent=2))
    else:
        print(render_digest(results, failures))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Discovery intake failed: {error}", file=sys.stderr)
        raise SystemExit(1)
