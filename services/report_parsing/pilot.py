"""Read-only Docling pilot with a static HTML review site.

The pilot reads source identity and paths from the PDF asset ledger in a
read-only database transaction. It writes only beneath ``tmp/report_parsing``.
It does not import the Flask app, mutate the database, or write to ``storage``.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from hashlib import sha256
from html import escape
import gc
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import time
from typing import Any, Iterable
import uuid

from .extract import (
    PAGE_SCALE,
    PeakMemorySampler,
    _build_converter,
    _convert_with_warnings,
    _package_version,
    export_tables,
    extract_blocks,
)
from .files import _sha256_path, _write_jsonl, atomic_write_json, atomic_write_text
from .quality import (
    QUALITY_RECIPE,
    QUALITY_THRESHOLDS,
    _block_pages,
    _block_regions,
    _counter_metrics,
    _qtext,
    _quality_text,
    calculate_quality,
    grade_asset,
    normalize_tokens,
)
from .recipe import BASELINE_RECIPE, Recipe


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PILOT_ROOT = PROJECT_ROOT / "tmp/report_parsing/pilot"
PILOT_SCHEMA_VERSION = "report-parsing-pilot-v2"
MAX_REVIEW_PAGES = 12
REVIEW_UNFLAGGED_TABLES_PER_REPORT = 2

TABLE_LINE_RE = re.compile(r"(?:\$?\d[\d,.]*\s+){2,}\$?\d[\d,.]*")


@dataclass
class ReportRecord:
    report_id: int
    source_uid: str
    title: str
    organization: str
    state: str | None
    hidden: bool
    lifecycle_status: str
    legacy_raw_sha256: str | None


@dataclass
class AssetRecord:
    asset_uid: str
    raw_sha256: str
    text_sha256: str | None
    byte_size: int
    page_count: int
    storage_key: str
    reports: list[ReportRecord] = field(default_factory=list)
    table_score: float = 0.0
    multicolumn_score: float = 0.0
    selection_reasons: list[str] = field(default_factory=list)
    _resolved_path: Path | None = field(default=None, repr=False, compare=False)

    @property
    def path(self) -> Path:
        if self._resolved_path is None:
            raise RuntimeError(
                f"asset {self.asset_uid} has not been resolved through pdf_assets locate"
            )
        return self._resolved_path

    @property
    def changed_source(self) -> bool:
        return any(
            report.legacy_raw_sha256
            and report.legacy_raw_sha256 != self.raw_sha256
            for report in self.reports
        )

    @property
    def primary_title(self) -> str:
        return self.reports[0].title if self.reports else self.asset_uid

    @property
    def organizations(self) -> str:
        return ", ".join(sorted({r.organization for r in self.reports if r.organization}))


VARIANT_RECIPES = (
    Recipe(
        name="accurate-forced-native-text",
        force_backend_text=True,
        table_mode="accurate",
        heading_hierarchy=True,
    ),
    Recipe(
        name="fast-table-mode",
        force_backend_text=False,
        table_mode="fast",
        heading_hierarchy=True,
    ),
    Recipe(
        name="flat-heading-levels",
        force_backend_text=False,
        table_mode="accurate",
        heading_hierarchy=False,
    ),
)
MPS_RECIPE = Recipe(
    name="accurate-layout-text-mps",
    force_backend_text=False,
    table_mode="accurate",
    heading_hierarchy=True,
    device="mps",
)


def _safe_pilot_base(output: str | Path) -> Path:
    candidate = Path(output)
    candidate = candidate if candidate.is_absolute() else PROJECT_ROOT / candidate
    candidate = candidate.resolve()
    allowed = (PROJECT_ROOT / "tmp/report_parsing").resolve()
    if candidate != allowed and allowed not in candidate.parents:
        raise ValueError("pilot output must stay beneath tmp/report_parsing")
    return candidate


def _connect_read_only():
    from dotenv import load_dotenv
    import psycopg2

    load_dotenv(PROJECT_ROOT / ".env")
    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        raise RuntimeError("DATABASE_URL is required for ledger-based pilot selection")
    connection = psycopg2.connect(database_url, connect_timeout=15)
    connection.set_session(readonly=True, autocommit=False)
    return connection


def load_verified_assets() -> list[AssetRecord]:
    """Read verified active-primary assets without importing the Flask app."""
    sql = """
        SELECT
            a.id::text,
            a.raw_sha256,
            a.text_sha256,
            a.byte_size,
            a.page_count,
            a.storage_key,
            r.id,
            r.source_uid::text,
            r.report_title,
            r.audit_organization,
            r.state,
            r.hidden,
            r.lifecycle_status,
            r.file_hash
        FROM document_assets a
        JOIN report_asset_links l ON l.asset_id = a.id
        JOIN reports r ON r.id = l.report_id
        WHERE a.validation_status = 'verified_pdf'
          AND l.is_primary = TRUE
          AND l.review_status = 'verified'
          AND l.superseded_at IS NULL
        ORDER BY a.id, r.id
    """
    connection = _connect_read_only()
    try:
        cursor = connection.cursor()
        cursor.execute(sql)
        grouped: dict[str, AssetRecord] = {}
        for row in cursor.fetchall():
            asset_uid = row[0]
            asset = grouped.get(asset_uid)
            if asset is None:
                asset = AssetRecord(
                    asset_uid=asset_uid,
                    raw_sha256=row[1],
                    text_sha256=row[2],
                    byte_size=int(row[3]),
                    page_count=int(row[4] or 0),
                    storage_key=row[5],
                )
                grouped[asset_uid] = asset
            asset.reports.append(
                ReportRecord(
                    report_id=int(row[6]),
                    source_uid=row[7],
                    title=row[8],
                    organization=row[9],
                    state=row[10],
                    hidden=bool(row[11]),
                    lifecycle_status=row[12],
                    legacy_raw_sha256=row[13],
                )
            )
        connection.rollback()
    finally:
        connection.close()

    return list(grouped.values())


def _locate_asset(asset: AssetRecord) -> AssetRecord:
    """Resolve one source through the repository's authoritative locator CLI."""

    if not asset.reports:
        raise ValueError(f"asset {asset.asset_uid} has no linked report identity")
    locator_python = os.environ.get("PDF_ASSET_LOCATOR_PYTHON") or shutil.which("python")
    if not locator_python:
        raise RuntimeError("python is required to run scripts.pdf_assets locate")
    completed = subprocess.run(
        [
            locator_python,
            "-m",
            "scripts.pdf_assets",
            "locate",
            "--source-uid",
            asset.reports[0].source_uid,
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode:
        detail = (completed.stderr or completed.stdout).strip()
        raise RuntimeError(f"pdf_assets locate failed for {asset.asset_uid}: {detail}")
    payload = json.loads(completed.stdout)
    located = payload.get("asset")
    if not located:
        raise FileNotFoundError(f"locator found no active asset for {asset.asset_uid}")
    if located.get("asset_uid") != asset.asset_uid:
        raise ValueError(f"locator asset UID mismatch for {asset.asset_uid}")
    if located.get("raw_sha256") != asset.raw_sha256:
        raise ValueError(f"locator raw SHA-256 mismatch for {asset.asset_uid}")
    if located.get("validation_status") != "verified_pdf":
        raise ValueError(f"locator returned an unverified PDF for {asset.asset_uid}")
    if located.get("review_status") != "verified":
        raise ValueError(f"locator returned an unverified link for {asset.asset_uid}")

    candidate = Path(located["absolute_path"]).resolve()
    if candidate != PROJECT_ROOT and PROJECT_ROOT not in candidate.parents:
        raise ValueError(f"located asset escapes project root: {candidate}")
    if not candidate.is_file():
        raise FileNotFoundError(f"located asset is missing: {candidate}")
    asset.storage_key = located["storage_key"]
    asset._resolved_path = candidate
    return asset


def resolve_assets(assets: list[AssetRecord], workers: int = 6) -> None:
    """Resolve assets in parallel while keeping the locator as the authority."""

    with ThreadPoolExecutor(max_workers=min(workers, max(1, len(assets)))) as executor:
        futures = {executor.submit(_locate_asset, asset): asset for asset in assets}
        for index, future in enumerate(as_completed(futures), start=1):
            future.result()
            if index % 20 == 0 or index == len(assets):
                print(f"Resolved assets through locator: {index}/{len(assets)}", flush=True)


def _horizontal_overlap(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
    return min(a[3], b[3]) - max(a[1], b[1]) > 12


def score_layout(asset: AssetRecord, max_pages: int = 24) -> tuple[float, float]:
    """Cheap PyMuPDF heuristics used only to create a diverse pilot sample."""
    import fitz

    table_hits = 0.0
    column_pages = 0
    pages_seen = 0
    with fitz.open(asset.path) as document:
        for page in list(document)[:max_pages]:
            pages_seen += 1
            text = page.get_text("text") or ""
            table_hits += len(re.findall(r"\btable\b", text, flags=re.I)) * 2
            table_hits += len(TABLE_LINE_RE.findall(text))

            blocks = [
                tuple(block[:4])
                for block in page.get_text("blocks")
                if len(block) >= 5 and str(block[4]).strip()
            ]
            midpoint = page.rect.width / 2
            left = [b for b in blocks if b[2] <= midpoint * 1.12]
            right = [b for b in blocks if b[0] >= midpoint * 0.88]
            overlap_pairs = sum(
                1 for left_block in left for right_block in right
                if _horizontal_overlap(left_block, right_block)
            )
            if len(left) >= 2 and len(right) >= 2 and overlap_pairs >= 2:
                column_pages += 1
    divisor = max(1, pages_seen)
    return table_hits / divisor, column_pages / divisor


def select_sample(assets: list[AssetRecord], sample_size: int) -> list[AssetRecord]:
    if sample_size < 1:
        raise ValueError("sample_size must be positive")

    for index, asset in enumerate(assets, start=1):
        asset.table_score, asset.multicolumn_score = score_layout(asset)
        if index % 20 == 0 or index == len(assets):
            print(f"Scored layouts for {index}/{len(assets)} assets", flush=True)

    selected: dict[str, AssetRecord] = {}

    def add(items: Iterable[AssetRecord], reason: str, limit: int) -> None:
        added = 0
        for asset in items:
            if added >= limit:
                break
            if reason not in asset.selection_reasons:
                asset.selection_reasons.append(reason)
            if asset.asset_uid not in selected:
                selected[asset.asset_uid] = asset
                added += 1

    add(sorted(assets, key=lambda a: (-a.page_count, a.asset_uid)), "longest", 2)
    add(
        sorted((a for a in assets if a.page_count <= 2), key=lambda a: (a.page_count, a.asset_uid)),
        "short-report",
        1,
    )
    add(
        sorted((a for a in assets if a.changed_source), key=lambda a: (-a.page_count, a.asset_uid)),
        "changed-source",
        3,
    )
    add(
        sorted(
            (
                a for a in assets
                if re.search(r"\bGAO\b|Government Accountability Office", a.organizations, re.I)
            ),
            key=lambda a: (-a.page_count, a.asset_uid),
        ),
        "federal-gao",
        2,
    )
    add(
        sorted(
            (
                a for a in assets
                if re.search(r"Inspector General|\bOIG\b", a.organizations, re.I)
            ),
            key=lambda a: (-a.page_count, a.asset_uid),
        ),
        "federal-oig",
        2,
    )
    add(
        sorted(assets, key=lambda a: (-a.table_score, -a.page_count, a.asset_uid)),
        "table-heavy",
        3,
    )
    add(
        sorted(assets, key=lambda a: (-a.multicolumn_score, -a.page_count, a.asset_uid)),
        "multi-column",
        2,
    )

    if len(selected) < sample_size:
        remaining = [a for a in assets if a.asset_uid not in selected]
        remaining.sort(
            key=lambda a: (
                sum(r.hidden for r in a.reports),
                -a.table_score,
                -a.page_count,
                a.asset_uid,
            )
        )
        add(remaining, "diversity-fill", sample_size - len(selected))

    result = list(selected.values())[:sample_size]
    result.sort(key=lambda a: (-a.page_count, a.asset_uid))
    return result


def choose_review_pages(
    quality: dict[str, Any],
    table_pages: set[int],
    priority_pages: set[int] | None = None,
) -> list[int]:
    """Pick at most MAX_REVIEW_PAGES pages to render with overlays.

    Every table already has its own crop, so table pages are only a filler.
    Pages of flagged tables (``priority_pages``) and the worst pages by number
    and text recall are kept first; the first, last, and quartile pages and
    other table pages fill the remaining slots.
    """

    pages = quality["pages"]
    page_numbers = [page["page"] for page in pages]
    if not page_numbers:
        return []
    worst = sorted(
        pages,
        key=lambda page: (
            page["numbers"]["recall"],
            page["numbers"]["precision"],
            page["text"]["recall"],
            page["page"],
        ),
    )
    ordered: list[int] = []

    def add(values: Iterable[int]) -> None:
        for value in values:
            if value in page_numbers and value not in ordered and len(ordered) < MAX_REVIEW_PAGES:
                ordered.append(value)

    add(page["page"] for page in worst[:3])
    add(sorted(priority_pages or ()))
    add([page_numbers[0], page_numbers[-1]])
    add(page_numbers[min(len(page_numbers) - 1, int(len(page_numbers) * f))] for f in (0.25, 0.5, 0.75))
    add(page["page"] for page in worst[3:5])
    add(sorted(table_pages))
    return sorted(ordered)


def render_review_pages(pdf_path: Path, page_numbers: list[int], output_dir: Path) -> None:
    import fitz

    output_dir.mkdir(parents=True, exist_ok=True)
    with fitz.open(pdf_path) as document:
        for page_no in page_numbers:
            destination = output_dir / f"page-{page_no:04d}.png"
            if destination.exists():
                continue
            page = document[page_no - 1]
            pixmap = page.get_pixmap(matrix=fitz.Matrix(PAGE_SCALE, PAGE_SCALE), alpha=False)
            pixmap.save(destination)


def select_tables_for_review(
    tables: list[dict[str, Any]],
    unflagged_per_report: int = REVIEW_UNFLAGGED_TABLES_PER_REPORT,
) -> None:
    """Mark the tables a reviewer must inspect.

    Policy: every flagged (review/fail) table, plus up to
    ``unflagged_per_report`` passing tables per report as a spot check. Spot
    checks are the largest passing tables, ties broken by table ID.
    """

    for table in tables:
        table["review_required"] = table["grade"] != "pass"
        table["review_reason"] = "flagged" if table["review_required"] else None
    passing = sorted(
        (table for table in tables if table["grade"] == "pass"),
        key=lambda table: (-(table["rows"] * table["columns"]), table["table_id"]),
    )
    for table in passing[:unflagged_per_report]:
        table["review_required"] = True
        table["review_reason"] = "spot check"


def fingerprints(blocks: list[dict[str, Any]], tables: list[dict[str, Any]]) -> dict[str, str]:
    """Stable hashes used for determinism and recipe comparisons."""

    def digest(value: Any) -> str:
        return sha256(
            json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
        ).hexdigest()

    return {
        "text_sha256": digest([block["text"] for block in blocks]),
        "structure_sha256": digest(
            [
                [
                    block["label"],
                    block.get("content_layer"),
                    block.get("level"),
                    [[r["page"], [round(v, 1) for v in r["bbox"]]] for r in _block_regions(block)],
                    block["text"],
                ]
                for block in blocks
            ]
        ),
        "tables_sha256": digest(
            [[table["pages"], table["rows"], table["columns"], table["cell_text_sha256"]] for table in tables]
        ),
    }


def analyze_document(
    asset: AssetRecord,
    document: Any,
    converter_warnings: list[str],
    asset_dir: Path,
) -> dict[str, Any]:
    """Extract blocks, run quality and table checks, and render review pages.

    Shared by conversion and ``rescore`` so a change to the checks never
    requires reconverting a PDF.
    """

    blocks, table_pairs = extract_blocks(document)
    _write_jsonl(asset_dir / "blocks.jsonl", blocks)
    quality = calculate_quality(asset.path, blocks, len(document.pages))
    tables = export_tables(
        document,
        table_pairs,
        asset.path,
        asset_dir / "tables",
        converter_warnings,
    )
    select_tables_for_review(tables)
    atomic_write_json(asset_dir / "tables/index.json", tables)
    grade, grade_reasons = grade_asset(quality, tables)
    quality["grade"] = grade
    quality["grade_reasons"] = grade_reasons
    atomic_write_json(asset_dir / "quality.json", quality)

    table_pages = {page for table in tables for page in table["pages"]}
    flagged_pages = {page for table in tables if table["grade"] != "pass" for page in table["pages"]}
    review_pages = choose_review_pages(quality, table_pages, flagged_pages)
    render_review_pages(asset.path, review_pages, asset_dir / "pages")
    return {
        "quality_recipe": QUALITY_RECIPE,
        "block_count": len(blocks),
        "table_count": len(tables),
        "table_grades": dict(Counter(table["grade"] for table in tables)),
        "tables_requiring_review": sum(1 for table in tables if table["review_required"]),
        "picture_count": sum(1 for block in blocks if block["label"] == "picture"),
        "heading_count": sum(
            1 for block in blocks
            if block["label"] == "section_header" and block.get("content_layer") == "body"
        ),
        "furniture_block_count": quality["furniture_block_count"],
        "review_pages": review_pages,
        "fingerprints": fingerprints(blocks, tables),
        "quality": quality,
    }


def convert_asset(
    asset: AssetRecord,
    converter: Any,
    recipe: Recipe,
    pilot_dir: Path,
) -> dict[str, Any]:
    from docling_core.types.doc import ImageRefMode

    asset_dir = pilot_dir / "reports" / asset.asset_uid
    asset_dir.mkdir(parents=True, exist_ok=True)
    source_hash = _sha256_path(asset.path)
    if source_hash != asset.raw_sha256:
        raise ValueError(
            f"ledger hash mismatch for {asset.asset_uid}: {source_hash} != {asset.raw_sha256}"
        )

    started = time.perf_counter()
    with PeakMemorySampler() as memory:
        conversion, converter_warnings = _convert_with_warnings(converter, asset.path)
    duration = time.perf_counter() - started
    document = conversion.document
    document.save_as_json(
        asset_dir / "document.json",
        image_mode=ImageRefMode.PLACEHOLDER,
        ensure_ascii=False,
        sort_keys=True,
        coord_precision=4,
        confid_precision=6,
    )
    document.save_as_markdown(
        asset_dir / "document.md",
        image_mode=ImageRefMode.PLACEHOLDER,
        page_break_placeholder="\n\n<!-- page break -->\n\n",
    )

    analysis = analyze_document(asset, document, converter_warnings, asset_dir)
    recipe_payload = recipe.payload(_package_version("docling"))
    result = {
        "status": "completed",
        "asset": asset_to_dict(asset),
        "recipe": recipe_payload,
        "duration_seconds": round(duration, 3),
        "seconds_per_page": round(duration / max(1, asset.page_count), 3),
        "memory": memory.payload(asset.page_count),
        "converter_warnings": converter_warnings,
        **analysis,
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
    atomic_write_json(asset_dir / "result.json", result)
    del conversion
    del document
    gc.collect()
    return result


def best_table_window(result: dict[str, Any], tables: list[dict[str, Any]], width: int) -> tuple[int, int]:
    """The contiguous page window of ``width`` pages holding the most tables."""

    page_count = int(result["asset"]["page_count"])
    width = max(1, min(width, page_count))
    table_pages = Counter(table["page"] for table in tables)
    best_start, best_count = 1, -1
    for start in range(1, page_count - width + 2):
        count = sum(table_pages[page] for page in range(start, start + width))
        if count > best_count:
            best_start, best_count = start, count
    return best_start, best_start + width - 1


def run_window(
    asset: AssetRecord,
    converter: Any,
    recipe: Recipe,
    window: tuple[int, int],
    run_name: str,
) -> dict[str, Any]:
    """Convert a page window and measure it exactly as the baseline is measured."""

    started = time.perf_counter()
    pages = window[1] - window[0] + 1
    with PeakMemorySampler() as memory:
        conversion, converter_warnings = _convert_with_warnings(
            converter, asset.path, page_range=window
        )
    duration = time.perf_counter() - started
    document = conversion.document
    blocks, table_pairs = extract_blocks(document)
    tables = export_tables(
        document,
        table_pairs,
        asset.path,
        Path("unused"),
        converter_warnings,
        write_files=False,
    )
    quality = calculate_quality(
        asset.path, blocks, len(document.pages), page_numbers=range(window[0], window[1] + 1)
    )
    quality.pop("pages", None)
    del conversion, document
    gc.collect()
    return {
        "status": "completed",
        "run": run_name,
        "asset_uid": asset.asset_uid,
        "recipe": recipe.payload(_package_version("docling")),
        "window": list(window),
        "pages": pages,
        "duration_seconds": round(duration, 3),
        "seconds_per_page": round(duration / max(1, pages), 3),
        "memory": memory.payload(pages),
        "block_count": len(blocks),
        "table_count": len(tables),
        "heading_levels": dict(
            Counter(
                str(block["level"]) for block in blocks
                if block["label"] == "section_header" and block.get("content_layer") == "body"
            )
        ),
        "converter_warnings": converter_warnings,
        "quality": quality,
        "tables": [
            {
                key: table[key]
                for key in (
                    "table_id", "page", "pages", "bbox", "rows", "columns", "empty_cell_share",
                    "cell_text_sha256", "grade", "flags", "source_check",
                )
            }
            for table in tables
        ],
        "tokens": normalize_tokens("\n".join(_qtext(block) for block in blocks if _quality_text(block))),
        "fingerprints": fingerprints(blocks, tables),
    }


def _bbox_iou(a: list[float] | None, b: list[float] | None) -> float:
    if not a or not b:
        return 0.0
    ax0, ax1 = sorted((a[0], a[2]))
    ay0, ay1 = sorted((a[1], a[3]))
    bx0, bx1 = sorted((b[0], b[2]))
    by0, by1 = sorted((b[1], b[3]))
    iw = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    union = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / union if union > 0 else 0.0


def diff_runs(baseline: dict[str, Any], other: dict[str, Any]) -> dict[str, Any]:
    """Explain how a run differs from the baseline window run."""

    token_diff = _counter_metrics(baseline.get("tokens", []), other.get("tokens", []))
    unmatched = list(other["tables"])
    table_rows = []
    for table in baseline["tables"]:
        candidates = [
            candidate for candidate in unmatched
            if candidate["page"] == table["page"] and _bbox_iou(candidate["bbox"], table["bbox"]) >= 0.5
        ]
        match = max(candidates, key=lambda c: _bbox_iou(c["bbox"], table["bbox"]), default=None)
        if match is None:
            table_rows.append({"baseline_table": table["table_id"], "page": table["page"], "status": "missing"})
            continue
        unmatched.remove(match)
        same_cells = match["cell_text_sha256"] == table["cell_text_sha256"]
        same_shape = (match["rows"], match["columns"]) == (table["rows"], table["columns"])
        table_rows.append(
            {
                "baseline_table": table["table_id"],
                "other_table": match["table_id"],
                "page": table["page"],
                "status": "identical" if same_cells and same_shape else "changed",
                "baseline_shape": [table["rows"], table["columns"]],
                "other_shape": [match["rows"], match["columns"]],
                "baseline_number_recall": table["source_check"]["numbers"]["recall"],
                "other_number_recall": match["source_check"]["numbers"]["recall"],
                "baseline_number_support": table["source_check"]["numbers"]["precision"],
                "other_number_support": match["source_check"]["numbers"]["precision"],
                "baseline_grade": table["grade"],
                "other_grade": match["grade"],
            }
        )
    for table in unmatched:
        table_rows.append({"other_table": table["table_id"], "page": table["page"], "status": "added"})
    statuses = Counter(row["status"] for row in table_rows)
    bq, oq = baseline["quality"], other["quality"]
    return {
        "identical_text": baseline["fingerprints"]["text_sha256"] == other["fingerprints"]["text_sha256"],
        "identical_structure": baseline["fingerprints"]["structure_sha256"] == other["fingerprints"]["structure_sha256"],
        "identical_tables": baseline["fingerprints"]["tables_sha256"] == other["fingerprints"]["tables_sha256"],
        "tokens_only_in_baseline": token_diff["missing_count"],
        "tokens_only_in_other": token_diff["added_count"],
        "sample_only_in_baseline": token_diff["missing"][:25],
        "sample_only_in_other": token_diff["added"][:25],
        "text_recall_delta": oq["text"]["recall"] - bq["text"]["recall"],
        "number_recall_delta": oq["numbers"]["recall"] - bq["numbers"]["recall"],
        "number_precision_delta": oq["numbers"]["precision"] - bq["numbers"]["precision"],
        "table_status_counts": dict(statuses),
        "tables_better": sum(
            1 for row in table_rows if row["status"] == "changed"
            and (row["other_number_recall"], row["other_number_support"])
            > (row["baseline_number_recall"], row["baseline_number_support"])
        ),
        "tables_worse": sum(
            1 for row in table_rows if row["status"] == "changed"
            and (row["other_number_recall"], row["other_number_support"])
            < (row["baseline_number_recall"], row["baseline_number_support"])
        ),
        "tables": table_rows,
        "heading_levels": {"baseline": baseline["heading_levels"], "other": other["heading_levels"]},
        "speed_ratio": (other["duration_seconds"] / baseline["duration_seconds"]) if baseline["duration_seconds"] else None,
    }


def _mps_available() -> bool:
    try:
        import torch

        return bool(torch.backends.mps.is_available())
    except Exception:
        return False


def comparison_runs(include_mps: bool) -> list[tuple[str, Recipe]]:
    """(run name, recipe) pairs; the first two are the determinism pair."""

    runs: list[tuple[str, Recipe]] = [
        ("baseline-window", BASELINE_RECIPE),
        ("baseline-repeat", BASELINE_RECIPE),
        *((recipe.name, recipe) for recipe in VARIANT_RECIPES),
    ]
    if include_mps:
        runs.append(("baseline-mps", MPS_RECIPE))
    return runs


def choose_comparison_assets(
    assets: list[AssetRecord],
    results: dict[str, dict[str, Any]],
    count: int,
) -> list[AssetRecord]:
    """Table-heavy assets first, then the most tables, so table modes are tested."""

    completed = [asset for asset in assets if results.get(asset.asset_uid, {}).get("status") == "completed"]
    completed.sort(
        key=lambda asset: (
            "table-heavy" not in asset.selection_reasons,
            -int(results[asset.asset_uid]["table_count"]),
            asset.asset_uid,
        )
    )
    return completed[:count]


def run_comparisons(
    assets: list[AssetRecord],
    results: dict[str, dict[str, Any]],
    pilot_dir: Path,
    models: Path,
    variant_assets: int,
    variant_pages: int,
    include_mps: bool,
) -> dict[str, Any]:
    chosen = choose_comparison_assets(assets, results, variant_assets)
    windows: dict[str, tuple[int, int]] = {}
    for asset in chosen:
        tables = _load_result(pilot_dir / "reports" / asset.asset_uid / "tables/index.json") or []
        windows[asset.asset_uid] = best_table_window(results[asset.asset_uid], tables, variant_pages)

    mps = include_mps and _mps_available()
    runs = comparison_runs(mps)
    for run_name, recipe in runs:
        pending = []
        for asset in chosen:
            destination = pilot_dir / "reports" / asset.asset_uid / "variants" / f"{run_name}.json"
            existing = _load_result(destination)
            if existing and existing.get("status") == "completed":
                continue
            pending.append((asset, destination))
        if not pending:
            continue
        print(f"Comparison run: {run_name} on {len(pending)} asset(s)", flush=True)
        converter = _build_converter(recipe, models)
        for asset, destination in pending:
            try:
                payload = run_window(asset, converter, recipe, windows[asset.asset_uid], run_name)
            except Exception as error:
                payload = {
                    "status": "failed",
                    "run": run_name,
                    "asset_uid": asset.asset_uid,
                    "recipe": recipe.payload(_package_version("docling")),
                    "window": list(windows[asset.asset_uid]),
                    "error": f"{type(error).__name__}: {error}",
                }
            atomic_write_json(destination, payload)
        del converter
        gc.collect()

    summary_assets = []
    for asset in chosen:
        variant_dir = pilot_dir / "reports" / asset.asset_uid / "variants"
        loaded = {name: _load_result(variant_dir / f"{name}.json") for name, _ in runs}
        baseline = loaded.get("baseline-window")
        entry: dict[str, Any] = {
            "asset_uid": asset.asset_uid,
            "title": asset.primary_title,
            "window": list(windows[asset.asset_uid]),
            "runs": {},
        }
        for name, payload in loaded.items():
            if not payload:
                continue
            row: dict[str, Any] = {"status": payload.get("status")}
            if payload.get("status") == "completed":
                row.update(
                    {
                        "duration_seconds": payload["duration_seconds"],
                        "seconds_per_page": payload["seconds_per_page"],
                        "peak_rss_mib": payload["memory"]["peak_rss_mib"],
                        "growth_mib_per_page": payload["memory"]["growth_mib_per_page"],
                        "table_count": payload["table_count"],
                        "text_recall": payload["quality"]["text"]["recall"],
                        "number_recall": payload["quality"]["numbers"]["recall"],
                        "number_precision": payload["quality"]["numbers"]["precision"],
                        "tables_pass": sum(1 for t in payload["tables"] if t["grade"] == "pass"),
                        "heading_levels": payload.get("heading_levels"),
                        "fingerprints": payload["fingerprints"],
                    }
                )
                if baseline and baseline.get("status") == "completed" and name != "baseline-window":
                    diff = diff_runs(baseline, payload)
                    row["diff"] = diff
                    atomic_write_json(variant_dir / f"diff-{name}.json", diff)
            else:
                row["error"] = payload.get("error")
            entry["runs"][name] = row
        summary_assets.append(entry)

    def all_identical(run_name: str, key: str) -> bool | None:
        values = [
            entry["runs"].get(run_name, {}).get("diff", {}).get(key)
            for entry in summary_assets
        ]
        values = [value for value in values if value is not None]
        return all(values) if values else None

    summary = {
        "variant_pages": variant_pages,
        "mps_requested": include_mps,
        "mps_available": _mps_available() if include_mps else None,
        "runs": [name for name, _ in runs],
        "determinism": {
            "pair": ["baseline-window", "baseline-repeat"],
            "identical_text": all_identical("baseline-repeat", "identical_text"),
            "identical_structure": all_identical("baseline-repeat", "identical_structure"),
            "identical_tables": all_identical("baseline-repeat", "identical_tables"),
        },
        "device": {
            "pair": ["baseline-window", "baseline-mps"],
            "identical_text": all_identical("baseline-mps", "identical_text"),
            "identical_structure": all_identical("baseline-mps", "identical_structure"),
            "identical_tables": all_identical("baseline-mps", "identical_tables"),
        } if mps else None,
        "assets": summary_assets,
    }
    atomic_write_json(pilot_dir / "comparisons.json", summary)
    return summary


def asset_to_dict(asset: AssetRecord) -> dict[str, Any]:
    payload = asdict(asset)
    payload.pop("_resolved_path", None)
    payload["changed_source"] = asset.changed_source
    payload["primary_title"] = asset.primary_title
    payload["organizations"] = asset.organizations
    payload["storage_key"] = asset.storage_key
    return payload


def _load_result(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def _metric(value: float | None) -> str:
    return "-" if value is None else f"{value * 100:.1f}%"


def _count_label(value: int, singular: str) -> str:
    return f"{value} {singular if value == 1 else singular + 's'}"


def _review_warnings(result: dict[str, Any]) -> list[str]:
    """Return warnings that can affect extracted evidence, not library notices."""

    return [
        message
        for message in result.get("converter_warnings", [])
        if not message.startswith("DeprecationWarning:")
    ]


def _grade_badge(grade: str) -> str:
    return f'<span class="badge badge-{escape(grade)}">{escape(grade.upper())}</span>'


def _table_preview(table: dict[str, Any]) -> str:
    headers = "".join(f"<th>{escape(header)}</th>" for header in table["headers"])
    rows = []
    for row in table["preview"]:
        rows.append("<tr>" + "".join(f"<td>{escape(cell)}</td>" for cell in row) + "</tr>")
    return f'<div class="table-scroll"><table><thead><tr>{headers}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def _bbox_style(block: dict[str, Any], page_size: tuple[float, float]) -> str | None:
    bbox = block.get("bbox")
    if not bbox:
        return None
    width, height = page_size
    left, top, right, bottom = bbox
    if "bottom" in (block.get("bbox_origin") or "").lower():
        y0 = height - max(top, bottom)
        y1 = height - min(top, bottom)
    else:
        y0, y1 = min(top, bottom), max(top, bottom)
    x0, x1 = min(left, right), max(left, right)
    return (
        f"left:{max(0, x0 / width * 100):.3f}%;"
        f"top:{max(0, y0 / height * 100):.3f}%;"
        f"width:{max(0, (x1 - x0) / width * 100):.3f}%;"
        f"height:{max(0, (y1 - y0) / height * 100):.3f}%"
    )


def _pct_delta(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value * 100:+.1f} pts"


def _yes_no(value: Any) -> str:
    if value is None:
        return "not run"
    return "yes" if value else "<strong class='bad'>no</strong>"


def _table_card(table: dict[str, Any]) -> str:
    crops = "".join(
        f'<figure><img class="table-crop" src="tables/{escape(crop["file"])}" alt="Table crop page {crop["page"]}">'
        f'<figcaption>Source page {crop["page"]}</figcaption></figure>'
        for crop in table.get("crops") or []
    ) or '<p class="muted">No crop available.</p>'
    numbers = table["source_check"]["numbers"]
    support = table["source_check"].get("number_support") or {
        "support": numbers["precision"], "parsed_count": numbers["parsed_count"],
        "unsupported_count": numbers["added_count"], "unsupported": numbers["added"],
    }
    text = table["source_check"]["text"]
    flags = "".join(f"<li>{escape(flag)}</li>" for flag in table.get("flags", []))
    warnings_html = "".join(
        f"<li>{escape(w['message'])}{'' if w['exact_match'] else ' <em>(possible match by grid size)</em>'}</li>"
        for w in table.get("warnings", [])
    )
    must = (
        f"<span class='pill pill-required'>Must review · {escape(table['review_reason'])}</span>"
        if table.get("review_required")
        else ""
    )
    pages = ", ".join(str(page) for page in table["pages"])
    csv_link = f'<a href="tables/{escape(table["csv"])}">Download CSV</a>' if table.get("csv") else ""
    return f"""
    <article class="card table-card" id="{escape(table['table_id'])}">
      <div class="card-heading"><h3>{escape(table['table_id'])} {_grade_badge(table['grade'])} {must}</h3><span>Page {pages} · {table['rows']} × {table['columns']} · {table['empty_cell_share'] * 100:.0f}% empty cells</span></div>
      <div class="table-check">
        <div class="metric-pair"><span>Source numbers in table</span><strong>{_metric(numbers['recall'])} ({numbers['shared_count']}/{numbers['source_count']})</strong></div>
        <div class="metric-pair"><span>Table values found in source region</span><strong>{_metric(support['support'])} ({support['parsed_count'] - support['unsupported_count']}/{support['parsed_count']})</strong></div>
        <div class="metric-pair"><span>Source words in table</span><strong>{_metric(text['recall'])}</strong></div>
        <p class="token-diff"><strong>Missing from table:</strong> {escape(', '.join(numbers['missing'][:40]) or 'none')}</p>
        <p class="token-diff"><strong>Not found in source region:</strong> {escape(', '.join(support['unsupported'][:40]) or 'none')}</p>
        {f'<ul class="flags">{flags}</ul>' if flags else ''}
        {f'<p class="eyebrow">Converter warnings</p><ul class="flags">{warnings_html}</ul>' if warnings_html else ''}
      </div>
      <div class="table-pair">{crops}<div>{_table_preview(table)}</div></div>
      <p>{csv_link}</p>
    </article>
    """


def _levels(levels: dict[str, int] | None) -> str:
    if not levels:
        return "-"
    return ", ".join(f"H{level}×{count}" for level, count in sorted(levels.items()))


def _comparison_section(entry: dict[str, Any] | None) -> str:
    if not entry:
        return ""
    rows = []
    for name, run in entry["runs"].items():
        if run.get("status") != "completed":
            rows.append(
                f"<tr><td>{escape(name)}</td><td colspan='10' class='bad'>Failed: {escape(str(run.get('error')))}</td></tr>"
            )
            continue
        diff = run.get("diff") or {}
        statuses = diff.get("table_status_counts") or {}
        rows.append(
            "<tr>"
            f"<td>{escape(name)}</td>"
            f"<td>{run['duration_seconds']:.1f}s</td>"
            f"<td>{run['peak_rss_mib']:.0f} MiB</td>"
            f"<td>{_metric(run['text_recall'])}</td>"
            f"<td>{_metric(run['number_recall'])}</td>"
            f"<td>{run['tables_pass']}/{run['table_count']}</td>"
            f"<td>{'baseline' if not diff else _yes_no(diff.get('identical_text'))}</td>"
            f"<td>{'' if not diff else escape(', '.join(f'{k} {v}' for k, v in sorted(statuses.items())))}</td>"
            f"<td>{'' if not diff else str(diff.get('tables_better', 0)) + ' / ' + str(diff.get('tables_worse', 0))}</td>"
            f"<td>{'' if not diff else str(diff.get('tokens_only_in_baseline', 0)) + ' / ' + str(diff.get('tokens_only_in_other', 0))}</td>"
            f"<td>{escape(_levels(run.get('heading_levels')))}</td>"
            "</tr>"
        )
    window = entry["window"]
    return f"""
    <section class="card"><p class="eyebrow">RECIPE COMPARISON</p><h2>Pages {window[0]}–{window[1]}</h2>
    <p class="muted">Each recipe converted the same page window (the window with the most tables). Differences are measured against <code>baseline-window</code>. <code>baseline-repeat</code> tests determinism; <code>baseline-mps</code> tests the Apple GPU.</p>
    <div class="table-scroll"><table><thead><tr><th>Run</th><th>Time</th><th>Peak memory</th><th>Text recall</th><th>Number recall</th><th>Tables passing</th><th>Same text as baseline</th><th>Tables vs baseline</th><th>Changed tables better / worse</th><th>Tokens only in baseline / only here</th><th>Heading levels</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
    </section>
    """


def render_asset_page(
    pilot_dir: Path,
    result: dict[str, Any],
    comparison: dict[str, Any] | None = None,
) -> None:
    asset = result["asset"]
    asset_uid = asset["asset_uid"]
    asset_dir = pilot_dir / "reports" / asset_uid
    blocks = [
        json.loads(line)
        for line in (asset_dir / "blocks.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    tables = _load_result(asset_dir / "tables/index.json") or []
    quality = result["quality"]
    pages_by_no = {page["page"]: page for page in quality["pages"]}
    regions_by_page: dict[int, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for block in blocks:
        for region in _block_regions(block):
            regions_by_page[int(region["page"])].append((block, region))

    report_items = "".join(
        f"<li><strong>R{report['report_id']}</strong> {escape(report['title'])}"
        f"<br><span class='muted'>{escape(report['organization'])} · {escape(report['source_uid'])}</span></li>"
        for report in asset["reports"]
    )

    required = [table for table in tables if table.get("review_required")]
    optional = [table for table in tables if not table.get("review_required")]
    table_html = "".join(_table_card(table) for table in required)
    if optional:
        table_html += (
            f"<details class='card'><summary>{len(optional)} passing table(s) not in the review sample</summary>"
            + "".join(_table_card(table) for table in optional)
            + "</details>"
        )

    page_sections = []
    for page_no in result["review_pages"]:
        page_quality = pages_by_no[page_no]
        overlays = []
        block_rows = []
        for block, region in regions_by_page.get(page_no, []):
            style = _bbox_style(region, tuple(page_quality["size"]))
            layer = block.get("content_layer", "body")
            if style:
                overlays.append(
                    f'<button class="overlay overlay-{escape(block["label"])} layer-{escape(layer)}" style="{style}" title="{escape(block["label"])} {escape(block["block_ref"])}"></button>'
                )
            tag = "" if layer == "body" else f" <em>{escape(layer)}</em>"
            if block.get("in_picture"):
                tag += " <em>in picture</em>"
            span = "" if len(_block_pages(block)) == 1 else f" <em>pages {block['page']}–{block['page_end']}</em>"
            block_rows.append(
                f"<details class='block'><summary><span>{escape(block['label'])}</span> {escape(block['block_ref'])}{tag}{span}</summary>"
                f"<pre>{escape(block['text'])}</pre></details>"
            )
        page_sections.append(
            f"""
            <article class="review-page card" id="page-{page_no}">
              <div class="card-heading">
                <h3>Page {page_no}</h3>
                <span>Text recall {_metric(page_quality['text']['recall'])} · Number recall {_metric(page_quality['numbers']['recall'])}</span>
              </div>
              <div class="page-grid">
                <div class="page-canvas">
                  <img src="pages/page-{page_no:04d}.png" alt="Rendered source page {page_no}">
                  <div class="overlay-layer">{''.join(overlays)}</div>
                </div>
                <div class="page-detail">
                  <div class="metric-pair"><span>Text precision</span><strong>{_metric(page_quality['text']['precision'])}</strong></div>
                  <div class="metric-pair"><span>Number precision</span><strong>{_metric(page_quality['numbers']['precision'])}</strong></div>
                  <p class="token-diff"><strong>Missing numbers:</strong> {escape(', '.join(page_quality['numbers']['missing']) or 'none')}</p>
                  <p class="token-diff"><strong>Added numbers:</strong> {escape(', '.join(page_quality['numbers']['added']) or 'none')}</p>
                  <div class="blocks">{''.join(block_rows)}</div>
                </div>
              </div>
            </article>
            """
        )

    warning_items = "".join(f"<li>{escape(message)}</li>" for message in _review_warnings(result))
    warning_section = ""
    if warning_items:
        warning_section = f"""
        <section class="card warning-card"><p class="eyebrow">CONVERTER WARNINGS</p><h2>Items needing review</h2>
        <p>Messages emitted by the parser. Warnings are also attached to the affected tables below; per-table source checks are the authoritative signal.</p><ul>{warning_items}</ul></section>
        """
    reasons = quality.get("grade_reasons") or []
    reason_html = (
        "<section class='card'><p class='eyebrow'>WHY THIS GRADE</p><ul>"
        + "".join(f"<li>{escape(reason)}</li>" for reason in reasons)
        + "</ul></section>"
        if reasons
        else ""
    )
    memory = result.get("memory") or {}
    body_numbers = quality.get("numbers_body_only") or {}

    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(asset['primary_title'])} · Parsing pilot</title>
<link rel="stylesheet" href="../../assets/app.css"></head>
<body><header class="topbar"><a href="../../index.html">← Pilot overview</a><span>Asset {escape(asset_uid)}</span></header>
<main class="container">
  <section class="hero compact"><div><p class="eyebrow">PILOT ASSET</p><h1>{escape(asset['primary_title'])}</h1><p>{escape(asset['organizations'])}</p></div>{_grade_badge(quality['grade'])}</section>
  <section class="metric-grid">
    <div class="metric"><span>Pages</span><strong>{asset['page_count']}</strong></div>
    <div class="metric"><span>Runtime</span><strong>{result['duration_seconds']:.1f}s</strong></div>
    <div class="metric"><span>Text recall</span><strong>{_metric(quality['text']['recall'])}</strong></div>
    <div class="metric"><span>Number recall</span><strong>{_metric(quality['numbers']['recall'])}</strong></div>
    <div class="metric"><span>Number recall, body only</span><strong>{_metric(body_numbers.get('recall'))}</strong></div>
    <div class="metric"><span>Numbers found on their page</span><strong>{_metric((quality.get('number_support') or {}).get('support'))}</strong></div>
    <div class="metric"><span>Tables (must review)</span><strong>{result['table_count']} ({result.get('tables_requiring_review', 0)})</strong></div>
    <div class="metric"><span>Table grades P/R/F</span><strong>{(result.get('table_grades') or {}).get('pass', 0)} / {(result.get('table_grades') or {}).get('review', 0)} / {(result.get('table_grades') or {}).get('fail', 0)}</strong></div>
    <div class="metric"><span>Header/footer blocks</span><strong>{quality.get('furniture_block_count', 0)}</strong></div>
    <div class="metric"><span>Peak memory</span><strong>{memory.get('peak_rss_mib', 0):.0f} MiB</strong></div>
    <div class="metric"><span>Memory growth / page</span><strong>{memory.get('growth_mib_per_page', 0):.1f} MiB</strong></div>
    <div class="metric"><span>Blocks</span><strong>{result['block_count']}</strong></div>
  </section>
  {reason_html}
  <section class="card identity"><h2>Source identity</h2><dl><dt>Asset UID</dt><dd><code>{escape(asset_uid)}</code></dd><dt>Raw SHA-256</dt><dd><code>{escape(asset['raw_sha256'])}</code></dd><dt>Selection</dt><dd>{escape(', '.join(asset['selection_reasons']))}</dd></dl><ul>{report_items}</ul></section>
  {warning_section}
  {_comparison_section(comparison)}
  <section><p class="eyebrow">TABLE REVIEW</p><h2>Extracted tables</h2><p class="muted">Each table is checked against the PDF words inside its own box. Tables marked “Must review” are in the decision template.</p>{table_html or '<p class="empty">No tables detected.</p>'}</section>
  <section><div class="section-heading"><div><p class="eyebrow">SOURCE REVIEW</p><h2>Selected pages and parsed blocks</h2></div><label class="toggle"><input id="overlayToggle" type="checkbox" checked> Show block bounds</label></div>{''.join(page_sections)}</section>
  <section class="card"><h2>Raw outputs</h2><p><a href="document.md">Markdown</a> · <a href="document.json">Docling JSON</a> · <a href="blocks.jsonl">Blocks JSONL</a> · <a href="quality.json">Quality JSON</a> · <a href="tables/index.json">Tables JSON</a></p></section>
</main><script src="../../assets/app.js"></script></body></html>"""
    atomic_write_text(asset_dir / "index.html", html)


def _aggregate_runs(comparisons: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not comparisons:
        return []
    totals: dict[str, dict[str, Any]] = {}
    for entry in comparisons["assets"]:
        for name, run in entry["runs"].items():
            row = totals.setdefault(
                name,
                {"run": name, "assets": 0, "failed": 0, "seconds": 0.0, "pages": 0, "peak": 0.0,
                 "number_recall": [], "tables": 0, "tables_pass": 0, "identical_text": [],
                 "identical_tables": [], "identical_structure": [], "better": 0, "worse": 0},
            )
            if run.get("status") != "completed":
                row["failed"] += 1
                continue
            row["assets"] += 1
            row["seconds"] += run["duration_seconds"]
            row["pages"] += entry["window"][1] - entry["window"][0] + 1
            row["peak"] = max(row["peak"], run["peak_rss_mib"])
            row["number_recall"].append(run["number_recall"])
            row["tables"] += run["table_count"]
            row["tables_pass"] += run["tables_pass"]
            diff = run.get("diff")
            if diff:
                row["identical_text"].append(diff["identical_text"])
                row["identical_tables"].append(diff["identical_tables"])
                row["identical_structure"].append(diff["identical_structure"])
                row["better"] += diff["tables_better"]
                row["worse"] += diff["tables_worse"]
    return list(totals.values())


def render_index(
    pilot_dir: Path,
    pilot: dict[str, Any],
    results: list[dict[str, Any]],
    comparisons: dict[str, Any] | None = None,
) -> None:
    completed = [result for result in results if result.get("status") == "completed"]
    grades = Counter(result["quality"]["grade"] for result in completed)
    total_pages = sum(result["asset"]["page_count"] for result in completed)
    durations = [float(result["duration_seconds"]) for result in completed]
    text_recalls = [result["quality"]["text"]["recall"] for result in completed]
    number_recalls = [result["quality"]["numbers"]["recall"] for result in completed]
    body_recalls = [
        result["quality"].get("numbers_body_only", {}).get("recall")
        for result in completed
        if result["quality"].get("numbers_body_only")
    ]
    table_grades: Counter[str] = Counter()
    for result in completed:
        table_grades.update(result.get("table_grades") or {})
    must_review = sum(result.get("tables_requiring_review", 0) for result in completed)
    peak = max((result.get("memory", {}).get("peak_rss_mib", 0) for result in completed), default=0)

    cards = []
    for result in results:
        asset = result["asset"]
        if result.get("status") != "completed":
            cards.append(
                f"<article class='report-card' data-grade='fail'><div>{_grade_badge('fail')}<h3>{escape(asset['primary_title'])}</h3><p>{escape(result.get('error', 'Conversion failed'))}</p></div></article>"
            )
            continue
        quality = result["quality"]
        warning_count = len(_review_warnings(result))
        tg = result.get("table_grades") or {}
        cards.append(
            f"""
            <article class="report-card" data-grade="{escape(quality['grade'])}" data-search="{escape((asset['primary_title'] + ' ' + asset['organizations'] + ' ' + ' '.join(asset['selection_reasons'])).casefold())}">
              <div class="report-card-top">{_grade_badge(quality['grade'])}<span>{_count_label(asset['page_count'], 'page')} · {_count_label(result['table_count'], 'table')} · {_count_label(warning_count, 'warning')}</span></div>
              <h3><a href="reports/{escape(asset['asset_uid'])}/index.html">{escape(asset['primary_title'])}</a></h3>
              <p>{escape(asset['organizations'])}</p>
              <p class="muted small">{escape('; '.join(quality.get('grade_reasons') or []))}</p>
              <div class="mini-metrics"><span>Text {_metric(quality['text']['recall'])}</span><span>Numbers {_metric(quality['numbers']['recall'])}</span><span>Tables P/R/F {tg.get('pass', 0)}/{tg.get('review', 0)}/{tg.get('fail', 0)}</span><span>{result['seconds_per_page']:.2f}s/page</span></div>
              <p class="tags">{''.join(f'<span>{escape(reason)}</span>' for reason in asset['selection_reasons'])}</p>
            </article>
            """
        )

    comparison_html = ""
    aggregate = _aggregate_runs(comparisons)
    if aggregate:
        rows = []
        for row in aggregate:
            sec_per_page = row["seconds"] / row["pages"] if row["pages"] else None
            median_recall = statistics.median(row["number_recall"]) if row["number_recall"] else None
            same_text = (
                "baseline" if row["run"] == "baseline-window"
                else (f"{sum(row['identical_text'])}/{len(row['identical_text'])}" if row["identical_text"] else "-")
            )
            same_tables = (
                "baseline" if row["run"] == "baseline-window"
                else (f"{sum(row['identical_tables'])}/{len(row['identical_tables'])}" if row["identical_tables"] else "-")
            )
            same_structure = (
                "baseline" if row["run"] == "baseline-window"
                else (f"{sum(row['identical_structure'])}/{len(row['identical_structure'])}" if row["identical_structure"] else "-")
            )
            rows.append(
                f"<tr><td>{escape(row['run'])}</td><td>{row['assets']}{' (' + str(row['failed']) + ' failed)' if row['failed'] else ''}</td>"
                f"<td>{'-' if sec_per_page is None else f'{sec_per_page:.2f}s'}</td><td>{row['peak']:.0f} MiB</td>"
                f"<td>{_metric(median_recall)}</td><td>{row['tables_pass']}/{row['tables']}</td>"
                f"<td>{same_text}</td><td>{same_structure}</td><td>{same_tables}</td><td>{row['better']} / {row['worse']}</td></tr>"
            )
        det = comparisons.get("determinism") or {}
        dev = comparisons.get("device")
        device_line = (
            f"Apple GPU (MPS) vs CPU: same text {_yes_no(dev.get('identical_text'))}, same structure {_yes_no(dev.get('identical_structure'))}, same tables {_yes_no(dev.get('identical_tables'))}."
            if dev
            else "Apple GPU (MPS) comparison was not run (unavailable or disabled)."
        )
        comparison_html = f"""
  <section class="card"><p class="eyebrow">RECIPE, DETERMINISM, AND DEVICE</p><h2>Recipe comparison</h2>
  <p>Each run converted the same table-dense page window of {len(comparisons['assets'])} report(s); see each report page for detail.</p>
  <p><strong>Determinism</strong> (baseline run twice): same text {_yes_no(det.get('identical_text'))}, same structure {_yes_no(det.get('identical_structure'))}, same tables {_yes_no(det.get('identical_tables'))}. {device_line}</p>
  <div class="table-scroll"><table><thead><tr><th>Run</th><th>Assets</th><th>Time / page</th><th>Peak memory</th><th>Median number recall</th><th>Tables passing</th><th>Same text as baseline</th><th>Same structure (incl. heading levels)</th><th>Same tables as baseline</th><th>Changed tables better / worse</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
  </section>"""

    status = "complete" if len(results) == pilot["sample_size"] else "in progress"
    thresholds = "".join(
        f"<tr><td><code>{escape(key)}</code></td><td>{value}</td></tr>" for key, value in QUALITY_THRESHOLDS.items()
    )
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Report parsing pilot</title><link rel="stylesheet" href="assets/app.css"></head>
<body><header class="topbar"><strong>Medicaid Report AI Miner</strong><span>Parsing pilot · {escape(pilot['pilot_uid'])}</span></header>
<main class="container">
  <section class="hero"><div><p class="eyebrow">DOCLING RECIPE REVIEW</p><h1>Source parsing pilot</h1><p>Visual and quantitative review of immutable PDF assets. This run is <strong>{status}</strong>; no database or production storage was changed.</p></div><div class="hero-mark">{len(completed)}/{pilot['sample_size']}</div></section>
  <section class="metric-grid">
    <div class="metric"><span>Completed assets</span><strong>{len(completed)}</strong></div>
    <div class="metric"><span>Pages represented</span><strong>{total_pages}</strong></div>
    <div class="metric"><span>Pass / review / fail</span><strong>{grades['pass']} / {grades['review']} / {grades['fail']}</strong></div>
    <div class="metric"><span>Median text recall</span><strong>{_metric(statistics.median(text_recalls) if text_recalls else None)}</strong></div>
    <div class="metric"><span>Median number recall</span><strong>{_metric(statistics.median(number_recalls) if number_recalls else None)}</strong></div>
    <div class="metric"><span>Median number recall, body only</span><strong>{_metric(statistics.median(body_recalls) if body_recalls else None)}</strong></div>
    <div class="metric"><span>Tables P / R / F</span><strong>{table_grades['pass']} / {table_grades['review']} / {table_grades['fail']}</strong></div>
    <div class="metric"><span>Tables to review</span><strong>{must_review}</strong></div>
    <div class="metric"><span>Total runtime</span><strong>{sum(durations) / 60:.1f} min</strong></div>
    <div class="metric"><span>Peak memory</span><strong>{peak:.0f} MiB</strong></div>
  </section>
  {comparison_html}
  <section class="review-controls card"><input id="reportSearch" type="search" placeholder="Filter by title, publisher, or selection reason"><select id="gradeFilter"><option value="all">All grades</option><option value="pass">Pass</option><option value="review">Review</option><option value="fail">Fail</option></select></section>
  <section><div class="section-heading"><div><p class="eyebrow">REPRESENTATIVE SAMPLE</p><h2>Reports</h2></div><a class="button" href="decision-template.json">Decision template</a></div><div id="reportGrid" class="report-grid">{''.join(cards)}</div></section>
  <section class="card approval"><p class="eyebrow">APPROVAL CHECKLIST</p><h2>What to decide</h2><ol><li>Reading order and headings are usable.</li><li>Material numbers match the rendered pages.</li><li>Every “Must review” table: record <code>correct</code>, <code>minor_issues</code>, or <code>wrong</code> in the decision template.</li><li>Pick the recipe and device from the comparison above.</li><li>Confirm or change the quality thresholds below.</li><li>Runtime, memory, and storage cost are acceptable for the full corpus.</li></ol><p>Record <code>approved</code>, <code>approved_with_changes</code>, or <code>rejected</code> in the decision template after review.</p>
  <h3>Provisional thresholds ({escape(QUALITY_RECIPE)})</h3><div class="table-scroll"><table><tbody>{thresholds}</tbody></table></div></section>
</main><script src="assets/app.js"></script></body></html>"""
    atomic_write_text(pilot_dir / "index.html", html)

    summary = {
        "pilot_uid": pilot["pilot_uid"],
        "status": status.replace(" ", "_"),
        "quality_recipe": QUALITY_RECIPE,
        "completed_assets": len(completed),
        "sample_size": pilot["sample_size"],
        "pages_represented": total_pages,
        "grade_counts": dict(grades),
        "table_grade_counts": dict(table_grades),
        "tables_requiring_review": must_review,
        "median_text_recall": statistics.median(text_recalls) if text_recalls else None,
        "median_number_recall": statistics.median(number_recalls) if number_recalls else None,
        "median_number_recall_body_only": statistics.median(body_recalls) if body_recalls else None,
        "total_runtime_seconds": sum(durations),
        "peak_rss_mib": peak,
        "determinism": (comparisons or {}).get("determinism"),
        "device": (comparisons or {}).get("device"),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    atomic_write_json(pilot_dir / "pilot-summary.json", summary)


CSS = """
:root{--ink:#19211d;--muted:#657069;--paper:#f5f2e9;--card:#fffdf7;--line:#d9d4c6;--green:#255c45;--amber:#9a6216;--red:#9b3d35;--blue:#315a73;--shadow:0 12px 36px rgba(35,42,37,.08)}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.55 Inter,ui-sans-serif,system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}.topbar{position:sticky;top:0;z-index:20;display:flex;justify-content:space-between;gap:20px;padding:14px 4vw;background:rgba(25,33,29,.96);color:#fff}.topbar a{color:#fff}.container{width:min(1480px,92vw);margin:0 auto;padding:42px 0 90px}.hero{display:flex;align-items:flex-end;justify-content:space-between;gap:40px;padding:52px;border-radius:24px;background:linear-gradient(135deg,#244838,#18231e);color:#fff;box-shadow:var(--shadow)}.hero.compact{padding:36px}.hero h1{max-width:900px;margin:.15em 0;font:700 clamp(34px,5vw,68px)/1.03 Georgia,serif}.hero.compact h1{font-size:clamp(30px,4vw,50px)}.hero p{max-width:780px;color:#dce8df}.hero-mark{font:700 54px/1 Georgia,serif;color:#d8b96a}.eyebrow{margin:0;color:#9a8b5a;font-size:12px;font-weight:800;letter-spacing:.15em}.metric-grid{display:grid;grid-template-columns:repeat(6,minmax(130px,1fr));gap:12px;margin:18px 0 36px}.metric{padding:18px;border:1px solid var(--line);border-radius:14px;background:var(--card)}.metric span{display:block;color:var(--muted);font-size:12px}.metric strong{display:block;margin-top:5px;font:700 24px/1.1 Georgia,serif}.card{margin:18px 0;padding:24px;border:1px solid var(--line);border-radius:18px;background:var(--card);box-shadow:0 5px 20px rgba(35,42,37,.04)}.warning-card{border-left:5px solid var(--amber)}.warning-card li{margin:.55em 0;overflow-wrap:anywhere}.card-heading,.section-heading{display:flex;align-items:center;justify-content:space-between;gap:20px}.section-heading{margin:50px 0 16px}.section-heading h2,.card h2{margin:.1em 0;font:700 30px/1.15 Georgia,serif}.badge{display:inline-block;padding:5px 9px;border-radius:999px;color:#fff;font-size:11px;font-weight:900;letter-spacing:.08em}.badge-pass{background:var(--green)}.badge-review{background:var(--amber)}.badge-fail{background:var(--red)}.report-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}.report-card{display:flex;min-height:240px;flex-direction:column;padding:22px;border:1px solid var(--line);border-radius:16px;background:var(--card)}.report-card h3{margin:18px 0 5px;font:700 23px/1.2 Georgia,serif}.report-card h3 a{color:var(--ink)}.report-card-top,.mini-metrics{display:flex;flex-wrap:wrap;justify-content:space-between;gap:8px;color:var(--muted);font-size:12px}.mini-metrics{margin-top:auto;padding-top:18px}.tags span{display:inline-block;margin:3px 5px 0 0;padding:3px 7px;border-radius:7px;background:#ece7d8;color:#655d44;font-size:11px}.review-controls{display:flex;gap:10px}.review-controls input{flex:1}.review-controls input,.review-controls select{padding:12px;border:1px solid var(--line);border-radius:9px;background:#fff;font:inherit}.button{padding:10px 14px;border-radius:9px;background:var(--green);color:#fff;text-decoration:none}.page-grid{display:grid;grid-template-columns:minmax(360px,1.05fr) minmax(340px,.95fr);gap:24px}.page-canvas{position:relative;align-self:start}.page-canvas>img{display:block;width:100%;height:auto;border:1px solid #bbb;background:#fff}.overlay-layer{position:absolute;inset:0}.overlay{position:absolute;border:1.5px solid rgba(37,92,69,.8);background:rgba(37,92,69,.08);cursor:help}.overlay-table{border-color:#c87613;background:rgba(200,118,19,.13)}.overlay-picture{border-color:#315a73;background:rgba(49,90,115,.12)}.metric-pair{display:flex;justify-content:space-between;padding:9px 0;border-bottom:1px solid var(--line)}.token-diff{overflow-wrap:anywhere;font-size:12px;color:var(--muted)}details.block{margin:7px 0;border:1px solid var(--line);border-radius:9px;background:#fff}details.block summary{cursor:pointer;padding:9px 12px;font-size:12px}details.block summary span{margin-right:8px;color:var(--blue);font-weight:800}pre{max-height:360px;overflow:auto;margin:0;padding:12px;border-top:1px solid var(--line);white-space:pre-wrap;font:12px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace}.table-crop{display:block;max-width:100%;max-height:500px;margin:15px auto;border:1px solid var(--line);background:#fff}.table-scroll{overflow:auto;max-height:520px}table{width:100%;border-collapse:collapse;background:#fff;font-size:12px}th,td{padding:8px;border:1px solid var(--line);text-align:left;vertical-align:top}th{position:sticky;top:0;background:#e9e4d6}.identity dl{display:grid;grid-template-columns:120px 1fr;gap:8px}.identity dt{color:var(--muted)}code{overflow-wrap:anywhere}.muted,.empty{color:var(--muted)}.approval{border-left:5px solid #d8b96a}.toggle{font-size:13px}.bad{color:var(--red)}.small{font-size:12px}.pill{display:inline-block;margin-left:6px;padding:3px 8px;border-radius:999px;font-size:11px;font-weight:800}.pill-required{background:#f3e2c2;color:#7a4b0c}.flags{margin:.4em 0 .8em;color:var(--amber);font-size:13px}.table-pair{display:grid;grid-template-columns:minmax(300px,1fr) minmax(300px,1fr);gap:18px;align-items:start}.table-pair figure{margin:0}.table-pair figcaption{color:var(--muted);font-size:12px;text-align:center}.overlay.layer-furniture{border-style:dashed;border-color:#8a8a8a;background:rgba(120,120,120,.08)}details.card>summary{cursor:pointer;font-weight:700}@media(max-width:1000px){.table-pair{grid-template-columns:1fr}}@media(max-width:1000px){.metric-grid{grid-template-columns:repeat(3,1fr)}.report-grid{grid-template-columns:repeat(2,1fr)}.page-grid{grid-template-columns:1fr}.hero{align-items:flex-start;flex-direction:column}}@media(max-width:650px){.container{width:94vw;padding-top:18px}.hero{padding:28px}.metric-grid,.report-grid{grid-template-columns:1fr}.review-controls,.card-heading,.section-heading{align-items:stretch;flex-direction:column}.identity dl{grid-template-columns:1fr}}
"""


JS = """
const search=document.querySelector('#reportSearch');const grade=document.querySelector('#gradeFilter');const cards=[...document.querySelectorAll('.report-card')];function filterCards(){const q=(search?.value||'').trim().toLowerCase();const g=grade?.value||'all';cards.forEach(card=>{const matchText=!q||(card.dataset.search||card.textContent.toLowerCase()).includes(q);const matchGrade=g==='all'||card.dataset.grade===g;card.hidden=!(matchText&&matchGrade);});}search?.addEventListener('input',filterCards);grade?.addEventListener('change',filterCards);const overlayToggle=document.querySelector('#overlayToggle');overlayToggle?.addEventListener('change',()=>document.querySelectorAll('.overlay-layer').forEach(layer=>layer.hidden=!overlayToggle.checked));
"""


def write_site_assets(pilot_dir: Path) -> None:
    atomic_write_text(pilot_dir / "assets/app.css", CSS.strip() + "\n")
    atomic_write_text(pilot_dir / "assets/app.js", JS.strip() + "\n")


def _pilot_asset_payload(assets: list[AssetRecord]) -> list[dict[str, Any]]:
    return [asset_to_dict(asset) for asset in assets]


def _locator_resolution_payload(assets: list[AssetRecord]) -> dict[str, Any]:
    return {
        "locator": "python -m scripts.pdf_assets locate --source-uid <source_uid>",
        "validated_at": datetime.now(timezone.utc).isoformat(),
        "assets": [
            {
                "asset_uid": asset.asset_uid,
                "report_source_uid": asset.reports[0].source_uid,
                "raw_sha256": asset.raw_sha256,
                "storage_key": asset.storage_key,
            }
            for asset in assets
        ],
    }


def _load_selected_assets(pilot_dir: Path) -> list[AssetRecord]:
    payload = json.loads((pilot_dir / "selection.json").read_text(encoding="utf-8"))
    assets = []
    for row in payload:
        reports = [ReportRecord(**report) for report in row.pop("reports")]
        row.pop("changed_source", None)
        row.pop("primary_title", None)
        row.pop("organizations", None)
        asset = AssetRecord(**row, reports=reports)
        assets.append(asset)
    return assets


def _new_pilot_uid() -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{timestamp}-{uuid.uuid4().hex[:8]}"


def rescore_pilot(*, output: str | Path = PILOT_ROOT, pilot_uid: str) -> Path:
    """Recompute checks and the site from saved Docling JSON without reconverting.

    Sources are re-resolved through the PDF locator and their raw SHA-256 is
    rechecked. Conversion time, memory, and converter warnings are kept from
    the original run. Recipe-comparison windows are not rescored.
    """

    from docling_core.types.doc import DoclingDocument

    output_base = _safe_pilot_base(output)
    pilot_dir = (output_base / pilot_uid).resolve()
    if output_base not in pilot_dir.parents or not (pilot_dir / "pilot.json").is_file():
        raise FileNotFoundError(f"no pilot {pilot_uid}")
    pilot = json.loads((pilot_dir / "pilot.json").read_text(encoding="utf-8"))
    assets = _load_selected_assets(pilot_dir)
    resolve_assets(assets)
    write_site_assets(pilot_dir)
    for index, asset in enumerate(assets, start=1):
        asset_dir = pilot_dir / "reports" / asset.asset_uid
        result = _load_result(asset_dir / "result.json")
        if not result or result.get("status") != "completed":
            continue
        if _sha256_path(asset.path) != asset.raw_sha256:
            raise ValueError(f"ledger hash mismatch for {asset.asset_uid}")
        document = DoclingDocument.load_from_json(asset_dir / "document.json")
        result.update(analyze_document(asset, document, result.get("converter_warnings", []), asset_dir))
        result["rescored_at"] = datetime.now(timezone.utc).isoformat()
        atomic_write_json(asset_dir / "result.json", result)
        del document
        if index % 20 == 0 or index == len(assets):
            print(f"Rescored {index}/{len(assets)}", flush=True)
        gc.collect()

    results = [
        result for asset in assets
        if (result := _load_result(pilot_dir / "reports" / asset.asset_uid / "result.json"))
    ]
    comparisons = _load_result(pilot_dir / "comparisons.json")
    comparison_by_uid = {entry["asset_uid"]: entry for entry in (comparisons or {}).get("assets", [])}
    for result in results:
        if result.get("status") == "completed":
            render_asset_page(pilot_dir, result, comparison_by_uid.get(result["asset"]["asset_uid"]))
            result["_tables"] = _load_result(
                pilot_dir / "reports" / result["asset"]["asset_uid"] / "tables/index.json"
            ) or []
    render_index(pilot_dir, pilot, results, comparisons)
    _write_decision_template(pilot_dir, decision_template(pilot_uid, results, comparisons))
    pilot["quality_recipe"] = QUALITY_RECIPE
    pilot["rescored_at"] = datetime.now(timezone.utc).isoformat()
    atomic_write_json(pilot_dir / "pilot.json", pilot)
    print(f"Pilot review site: {pilot_dir / 'index.html'}", flush=True)
    return pilot_dir


def decision_template(
    pilot_uid: str,
    results: list[dict[str, Any]],
    comparisons: dict[str, Any] | None,
) -> dict[str, Any]:
    table_reviews = []
    for result in results:
        if result.get("status") != "completed":
            continue
        asset_uid = result["asset"]["asset_uid"]
        tables = result.get("_tables") or []
        for table in tables:
            if table.get("review_required"):
                table_reviews.append(
                    {
                        "asset_uid": asset_uid,
                        "table_id": table["table_id"],
                        "pages": table["pages"],
                        "grade": table["grade"],
                        "review_reason": table["review_reason"],
                        "flags": table["flags"],
                        "verdict": None,
                        "notes": "",
                    }
                )
    return {
        "pilot_uid": pilot_uid,
        "decision": "pending",
        "allowed_decisions": ["approved", "approved_with_changes", "rejected"],
        "reviewed_by": None,
        "reviewed_at": None,
        "approved_recipe": None,
        "approved_device": None,
        "quality_recipe": QUALITY_RECIPE,
        "quality_thresholds": dict(QUALITY_THRESHOLDS),
        "table_review_policy": (
            "Review every flagged (review/fail) table plus up to "
            f"{REVIEW_UNFLAGGED_TABLES_PER_REPORT} passing tables per report as a spot check. "
            "Allowed verdicts: correct, minor_issues, wrong."
        ),
        "table_reviews": table_reviews,
        "determinism": (comparisons or {}).get("determinism"),
        "device": (comparisons or {}).get("device"),
        "required_changes": [],
        "notes": "",
    }


def _write_decision_template(pilot_dir: Path, payload: dict[str, Any]) -> None:
    """Write the template unless a reviewer has already started filling it in."""

    path = pilot_dir / "decision-template.json"
    existing = _load_result(path)
    if existing:
        touched = (
            existing.get("decision") not in (None, "pending")
            or existing.get("reviewed_by")
            or any(row.get("verdict") for row in existing.get("table_reviews", []))
        )
        if touched:
            print("Decision template already has reviewer input; leaving it unchanged", flush=True)
            return
    atomic_write_json(path, payload)


def run_pilot(
    *,
    output: str | Path = PILOT_ROOT,
    models_path: str | Path,
    sample_size: int = 15,
    resume_uid: str | None = None,
    selection_from: str | None = None,
    variant_assets: int = 4,
    variant_pages: int = 12,
    include_mps: bool = True,
) -> Path:
    output_base = _safe_pilot_base(output)
    models = Path(models_path)
    models = models if models.is_absolute() else PROJECT_ROOT / models
    models = models.resolve()
    if not models.is_dir():
        raise FileNotFoundError(f"Docling model directory not found: {models}")
    if resume_uid and selection_from:
        raise ValueError("use either --resume or --selection-from, not both")

    pilot_uid = resume_uid or _new_pilot_uid()
    pilot_dir = (output_base / pilot_uid).resolve()
    if output_base not in pilot_dir.parents:
        raise ValueError("invalid pilot UID")
    pilot_dir.mkdir(parents=True, exist_ok=True)
    write_site_assets(pilot_dir)

    pilot_path = pilot_dir / "pilot.json"
    if resume_uid:
        pilot = json.loads(pilot_path.read_text(encoding="utf-8"))
        if pilot.get("schema_version") != PILOT_SCHEMA_VERSION:
            raise ValueError(
                f"pilot {resume_uid} uses {pilot.get('schema_version')}; start a new pilot "
                "with --selection-from to reuse its sample"
            )
        assets = _load_selected_assets(pilot_dir)
        resolve_assets(assets)
        sample_size = int(pilot["sample_size"])
    else:
        if selection_from:
            source_dir = (output_base / selection_from).resolve()
            if output_base not in source_dir.parents or not (source_dir / "selection.json").is_file():
                raise FileNotFoundError(f"no selection.json in pilot {selection_from}")
            print(f"Reusing the sample selected by pilot {selection_from}", flush=True)
            assets = _load_selected_assets(source_dir)
            resolve_assets(assets)
        else:
            print("Loading verified assets from the ledger (read-only)", flush=True)
            all_assets = load_verified_assets()
            resolve_assets(all_assets)
            print(f"Selecting {sample_size} assets from {len(all_assets)} verified assets", flush=True)
            assets = select_sample(all_assets, sample_size)
        atomic_write_json(pilot_dir / "selection.json", _pilot_asset_payload(assets))
        version = _package_version("docling")
        pilot = {
            "schema_version": PILOT_SCHEMA_VERSION,
            "pilot_uid": pilot_uid,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "status": "running",
            "sample_size": len(assets),
            "selection_from": selection_from,
            "writes": "tmp-only; database read-only; storage untouched",
            "converter_version": version,
            "docling_core_version": _package_version("docling-core"),
            "quality_recipe": QUALITY_RECIPE,
            "recipes": [
                BASELINE_RECIPE.payload(version),
                *(recipe.payload(version) for recipe in VARIANT_RECIPES),
                MPS_RECIPE.payload(version),
            ],
            "models_path": str(models.relative_to(PROJECT_ROOT)),
        }
        atomic_write_json(pilot_path, pilot)

    atomic_write_json(
        pilot_dir / "locator-resolution.json",
        _locator_resolution_payload(assets),
    )

    baseline_converter = None
    for index, asset in enumerate(assets, start=1):
        result_path = pilot_dir / "reports" / asset.asset_uid / "result.json"
        existing = _load_result(result_path)
        if existing and existing.get("status") == "completed":
            print(f"[{index}/{len(assets)}] Reusing completed {asset.asset_uid}", flush=True)
            continue
        print(
            f"[{index}/{len(assets)}] Converting {asset.primary_title} ({asset.page_count} pages)",
            flush=True,
        )
        try:
            if baseline_converter is None:
                baseline_converter = _build_converter(BASELINE_RECIPE, models)
            result = convert_asset(asset, baseline_converter, BASELINE_RECIPE, pilot_dir)
            print(
                f"[{index}/{len(assets)}] {result['quality']['grade']} in {result['duration_seconds']:.1f}s; "
                f"{result['block_count']} blocks, {result['table_count']} tables",
                flush=True,
            )
        except Exception as error:
            failure = {
                "status": "failed",
                "asset": asset_to_dict(asset),
                "error": f"{type(error).__name__}: {error}",
                "completed_at": datetime.now(timezone.utc).isoformat(),
            }
            atomic_write_json(result_path, failure)
            print(f"[{index}/{len(assets)}] FAILED: {failure['error']}", flush=True)
    del baseline_converter
    gc.collect()

    results_by_uid = {
        asset.asset_uid: _load_result(pilot_dir / "reports" / asset.asset_uid / "result.json") or {}
        for asset in assets
    }
    comparisons = None
    if variant_assets > 0:
        comparisons = run_comparisons(
            assets, results_by_uid, pilot_dir, models, variant_assets, variant_pages, include_mps
        )

    final_results = [results_by_uid[asset.asset_uid] for asset in assets if results_by_uid[asset.asset_uid]]
    comparison_by_uid = {entry["asset_uid"]: entry for entry in (comparisons or {}).get("assets", [])}
    for result in final_results:
        if result.get("status") == "completed":
            render_asset_page(pilot_dir, result, comparison_by_uid.get(result["asset"]["asset_uid"]))
            result["_tables"] = _load_result(
                pilot_dir / "reports" / result["asset"]["asset_uid"] / "tables/index.json"
            ) or []
    render_index(pilot_dir, pilot, final_results, comparisons)
    _write_decision_template(pilot_dir, decision_template(pilot_uid, final_results, comparisons))
    pilot["status"] = (
        "completed"
        if len(final_results) == len(assets)
        and all(result.get("status") == "completed" for result in final_results)
        else "partial"
    )
    pilot["completed_at"] = datetime.now(timezone.utc).isoformat()
    atomic_write_json(pilot_path, pilot)
    print(f"Pilot review site: {pilot_dir / 'index.html'}", flush=True)
    return pilot_dir
