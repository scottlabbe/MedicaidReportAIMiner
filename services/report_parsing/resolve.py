"""Resolve a report to its parsed content through the ledger, never by filename."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from sqlalchemy import text

from .bundle import DERIVATIVES_ROOT, MANIFEST_NAME, verify_bundle
from .recipe import RECIPE_VERSION


class ParseNotAvailable(LookupError):
    """The report has no completed parse of its current source PDF."""

    def __init__(self, status: str, message: str) -> None:
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class ResolvedParse:
    report_id: int
    report_source_uid: str
    asset_uid: str
    source_raw_sha256: str
    parse_uid: str
    recipe_version: str
    document_sha256: str
    grade: str
    status: str
    image_only_pages: list[dict[str, Any]]
    storage_key: str
    path: Path


def resolve_report_parse(session: Any, report_id: int, *, root: Path) -> ResolvedParse:
    row = session.execute(
        text("SELECT * FROM report_parse_inventory_v WHERE report_id = :id"), {"id": report_id}
    ).mappings().first()
    session.rollback()
    if row is None:
        raise ParseNotAvailable("no_report", f"report {report_id} does not exist")
    status = row["parse_inventory_status"]
    if row["parse_status"] != "completed":
        detail = f": {row['error_message']}" if row["error_message"] else ""
        raise ParseNotAvailable(status, f"report {report_id} has no completed parse ({status}){detail}")
    storage_key = row["bundle_storage_key"]
    if storage_key != f"{DERIVATIVES_ROOT}/{row['asset_id']}/{row['recipe_version']}":
        raise ParseNotAvailable("bundle_invalid", f"unexpected bundle location: {storage_key}")
    path = root / storage_key
    problems = verify_bundle(
        path,
        manifest_sha256=row["manifest_sha256"],
        identity={
            "parse_uid": str(row["parse_id"]),
            "asset_uid": str(row["asset_id"]),
            "source_raw_sha256": row["raw_sha256"],
        },
    )
    if problems:
        raise ParseNotAvailable("bundle_invalid", f"bundle failed verification: {problems[0]}")
    return ResolvedParse(
        report_id=row["report_id"],
        report_source_uid=str(row["report_source_uid"]),
        asset_uid=str(row["asset_id"]),
        source_raw_sha256=row["raw_sha256"],
        parse_uid=str(row["parse_id"]),
        recipe_version=row["recipe_version"],
        document_sha256=row["document_sha256"],
        grade=row["grade"],
        status=status,
        image_only_pages=row["image_only_pages"] or [],
        storage_key=storage_key,
        path=path,
    )


def _rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text("utf-8").split("\n") if line]


def show_report(
    session: Any,
    report_id: int,
    *,
    root: Path,
    page: int | None = None,
    block_ref: str | None = None,
) -> dict[str, Any]:
    parse = resolve_report_parse(session, report_id, root=root)
    counts = json.loads((parse.path / MANIFEST_NAME).read_text("utf-8"))["counts"]
    payload: dict[str, Any] = {
        "report_id": parse.report_id,
        "report_source_uid": parse.report_source_uid,
        "asset_uid": parse.asset_uid,
        "source_raw_sha256": parse.source_raw_sha256,
        "parse_uid": parse.parse_uid,
        "recipe_version": parse.recipe_version,
        "document_sha256": parse.document_sha256,
        "grade": parse.grade,
        "status": parse.status,
        "bundle": parse.storage_key,
        "counts": counts,
        "image_only_pages": [entry["page"] for entry in parse.image_only_pages],
    }
    if page is None and block_ref is None:
        return payload
    blocks = _rows(parse.path / "blocks.jsonl")
    if block_ref is not None:
        blocks = [block for block in blocks if block["block_ref"] == block_ref]
        if not blocks:
            raise LookupError(f"no block {block_ref} in parse {parse.parse_uid}")
    if page is not None:
        if not 1 <= page <= counts["page_count"]:
            raise LookupError(f"page {page} is outside 1-{counts['page_count']}")
        blocks = [block for block in blocks if page in block["pages"]]
        payload["page"] = page
        payload["page_markdown"] = f"{parse.storage_key}/pages/{page:04d}.md"
        # A reader must not take an unread scan for an empty page.
        payload["page_is_scanned_image"] = page in payload["image_only_pages"]
    tables = {table["table_id"]: table for table in _rows(parse.path / "tables/index.jsonl")}
    for block in blocks:
        table = tables.get(block.get("table_id"))
        if table:
            block["table_grade"] = table["grade"]
            block["table_flags"] = table["flags"]
    payload["blocks"] = blocks
    return payload


def parsing_status(session: Any) -> dict[str, Any]:
    def counts(sql: str) -> dict[str, int]:
        return {str(key): int(count) for key, count in session.execute(text(sql))}

    result = {
        "recipe_version": RECIPE_VERSION,
        "reports": counts("SELECT parse_inventory_status, COUNT(*) FROM report_parse_inventory_v GROUP BY 1 ORDER BY 1"),
        "visible_reports": counts(
            "SELECT parse_inventory_status, COUNT(*) FROM report_parse_inventory_v "
            "WHERE NOT hidden GROUP BY 1 ORDER BY 1"
        ),
        "parses": counts("SELECT status, COUNT(*) FROM asset_parses GROUP BY 1 ORDER BY 1"),
        "grades": counts("SELECT grade, COUNT(*) FROM asset_parses WHERE status = 'completed' GROUP BY 1 ORDER BY 1"),
        "table_grades": counts(
            "SELECT g.key, SUM(g.value::int) FROM asset_parses p, "
            "jsonb_each_text(p.table_grade_counts) g WHERE p.status = 'completed' GROUP BY 1 ORDER BY 1"
        ),
        "errors": counts(
            "SELECT error_class, COUNT(*) FROM asset_parses WHERE error_class IS NOT NULL "
            "GROUP BY 1 ORDER BY 1"
        ),
        "parses_with_scanned_pages": session.execute(
            text(
                "SELECT COUNT(*) FROM asset_parses WHERE status = 'completed' "
                "AND jsonb_array_length(image_only_pages) > 0"
            )
        ).scalar_one(),
    }
    session.rollback()
    return result
