"""Fidelity checks that compare a parse with the PDF text layer.

Moved unchanged from the approved pilot (``pilot-quality-v5-provisional``).
Needs PyMuPDF only; this module never imports Docling.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import re
from typing import Any, Iterable


TOKEN_RE = re.compile(r"[A-Za-z]+(?:['’-][A-Za-z]+)*|\d+(?:[.,]\d+)*%?")
# A numeric value: digits with optional thousands separators, decimals, and a
# trailing percent. Signs, currency symbols, and parentheses are presentation
# that the PDF text layer and the parser split inconsistently (ranges such as
# "2020–21", accounting negatives whose ")" sits in its own table column), so
# they are not part of the comparison key.
NUMBER_RE = re.compile(r"(?<![A-Za-z0-9.,])\d[\d,]*(?:\.\d+)?(?:\)?%)?")
DASHES = str.maketrans({"\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-", "\u2212": "-"})
TABLE_LABELS = {"table", "document_index"}


def normalize_tokens(text: str) -> list[str]:
    normalized = text.replace("\u00a0", " ").replace("’", "'").translate(DASHES)
    return [match.group(0).casefold() for match in TOKEN_RE.finditer(normalized)]


def normalize_number(token: str) -> str:
    """Comparison key for a numeric token: magnitude plus an optional percent."""

    value = re.sub(r"[\s$,()+\-]", "", token.translate(DASHES))
    percent = value.endswith("%")
    if percent:
        value = value[:-1]
    try:
        number = float(value)
        value = str(int(number)) if number.is_integer() else format(number, ".12g")
    except ValueError:
        pass
    return value + ("%" if percent else "")


def extract_numbers(text: str) -> list[str]:
    normalized = text.translate(DASHES).replace("\u00a0", " ")
    return [normalize_number(match.group(0)) for match in NUMBER_RE.finditer(normalized)]


def _counter_metrics(source: list[str], parsed: list[str]) -> dict[str, Any]:
    source_counts = Counter(source)
    parsed_counts = Counter(parsed)
    shared = source_counts & parsed_counts
    shared_count = sum(shared.values())
    source_count = sum(source_counts.values())
    parsed_count = sum(parsed_counts.values())
    missing = list((source_counts - parsed_counts).elements())
    added = list((parsed_counts - source_counts).elements())
    return {
        "source_count": source_count,
        "parsed_count": parsed_count,
        "shared_count": shared_count,
        "recall": shared_count / source_count if source_count else 1.0,
        "precision": shared_count / parsed_count if parsed_count else (1.0 if not source_count else 0.0),
        "missing": missing[:100],
        "added": added[:100],
        "missing_count": len(missing),
        "added_count": len(added),
    }


def _support_metrics(source: Iterable[str], parsed: list[str]) -> dict[str, Any]:
    """Share of parsed values that occur anywhere in the source at least once.

    Unlike count precision, a value repeated by the parser (chart labels
    inside a table, a heading repeated as a caption) is still supported. An
    unsupported value is one the source region never contains.
    """

    available = set(source)
    unsupported = [value for value in parsed if value not in available]
    return {
        "parsed_count": len(parsed),
        "unsupported_count": len(unsupported),
        "support": 1 - len(unsupported) / len(parsed) if parsed else 1.0,
        "unsupported": unsupported[:100],
    }


def _qtext(block: dict[str, Any]) -> str:
    value = block.get("quality_text")
    return block["text"] if value is None else value


def _block_pages(block: dict[str, Any]) -> list[int]:
    pages = block.get("pages")
    if pages:
        return [int(page) for page in pages]
    if block.get("page"):
        start = int(block["page"])
        end = int(block.get("page_end") or start)
        return list(range(start, end + 1))
    return []


def _block_regions(block: dict[str, Any]) -> list[dict[str, Any]]:
    regions = block.get("regions")
    if regions:
        return regions
    if block.get("bbox") and block.get("page"):
        return [
            {
                "page": int(block["page"]),
                "bbox": block["bbox"],
                "bbox_origin": block.get("bbox_origin"),
            }
        ]
    return []


def _source_text_by_page(pdf_path: Path) -> tuple[dict[int, str], dict[int, tuple[float, float]]]:
    import fitz

    text: dict[int, str] = {}
    sizes: dict[int, tuple[float, float]] = {}
    with fitz.open(pdf_path) as document:
        for page_index, page in enumerate(document, start=1):
            text[page_index] = page.get_text("text") or ""
            sizes[page_index] = (float(page.rect.width), float(page.rect.height))
    return text, sizes


QUALITY_RECIPE = "pilot-quality-v5-provisional"
# Provisional gates. Recalibrated from the pilot distribution; the reviewer
# confirms or changes them in the decision template.
QUALITY_THRESHOLDS: dict[str, float] = {
    "fail_number_support_below": 0.97,
    "review_number_support_below": 0.995,
    "review_text_recall_below": 0.95,
    "review_number_recall_below": 0.98,
    "table_fail_number_recall_below": 0.90,
    "table_review_number_recall_below": 1.0,
    "table_review_number_support_below": 1.0,
    "table_fail_number_support_below": 0.90,
    # A table fails on missing or unsupported numbers only when at least this
    # many values are involved, so one stray footnote marker in a 2x2 table
    # is a review flag rather than a failure.
    "table_fail_min_value_count": 2,
    "table_review_text_recall_below": 0.95,
    "table_review_empty_cell_share_above": 0.60,
}


def _quality_text(block: dict[str, Any]) -> bool:
    return bool(_qtext(block)) and block.get("label") != "picture" and bool(_block_pages(block))


def calculate_quality(
    pdf_path: Path,
    blocks: list[dict[str, Any]],
    parsed_page_count: int,
    page_numbers: Iterable[int] | None = None,
) -> dict[str, Any]:
    """Compare parsed blocks with the PDF text layer.

    All parsed layers (body, furniture, and text inside pictures) are compared
    with the full page text layer. Body-only number recall is kept as a
    diagnostic. A block spanning pages counts toward recall on every page it
    covers and once in the document totals. ``page_numbers`` restricts the
    comparison to a page window (used for recipe comparisons).
    """

    source_by_page, page_sizes = _source_text_by_page(pdf_path)
    if page_numbers is not None:
        wanted = set(page_numbers)
        source_by_page = {page: text for page, text in source_by_page.items() if page in wanted}

    covering: dict[int, list[str]] = defaultdict(list)
    spanning: Counter[int] = Counter()
    quality_blocks = [block for block in blocks if _quality_text(block)]
    for block in quality_blocks:
        pages = _block_pages(block)
        for page in pages:
            covering[page].append(_qtext(block))
            if len(pages) > 1:
                spanning[page] += 1

    pages_out: list[dict[str, Any]] = []
    for page_no, source_text in source_by_page.items():
        parsed_text = "\n".join(covering.get(page_no, []))
        pages_out.append(
            {
                "page": page_no,
                "size": page_sizes[page_no],
                "source_chars": len(source_text),
                "parsed_chars": len(parsed_text),
                "spanning_blocks": spanning.get(page_no, 0),
                "text": _counter_metrics(normalize_tokens(source_text), normalize_tokens(parsed_text)),
                "numbers": _counter_metrics(extract_numbers(source_text), extract_numbers(parsed_text)),
            }
        )

    in_window = set(source_by_page)

    def gather(selected: Iterable[dict[str, Any]], fn) -> list[str]:
        values: list[str] = []
        for block in selected:
            if in_window.intersection(_block_pages(block)):
                values.extend(fn(_qtext(block)))
        return values

    source_text_all = list(source_by_page.values())
    source_tokens = [token for page in source_text_all for token in normalize_tokens(page)]
    source_numbers = [number for page in source_text_all for number in extract_numbers(page)]
    body_blocks = [block for block in quality_blocks if block.get("content_layer", "body") == "body"]
    furniture_blocks = [block for block in quality_blocks if block.get("content_layer") == "furniture"]

    numbers_by_page = {page: set(extract_numbers(text)) for page, text in source_by_page.items()}
    support_source: list[str] = []
    support_parsed: list[str] = []
    for block in quality_blocks:
        pages = [page for page in _block_pages(block) if page in numbers_by_page]
        if not pages:
            continue
        available = set().union(*(numbers_by_page[page] for page in pages))
        for value in extract_numbers(_qtext(block)):
            support_parsed.append(value)
            if value in available:
                support_source.append(value)
    number_support = _support_metrics(support_source, support_parsed)

    text_total = _counter_metrics(source_tokens, gather(quality_blocks, normalize_tokens))
    number_total = _counter_metrics(source_numbers, gather(quality_blocks, extract_numbers))
    number_body = _counter_metrics(source_numbers, gather(body_blocks, extract_numbers))
    expected_pages = len(source_by_page)
    page_count_match = parsed_page_count == expected_pages

    return {
        "quality_recipe": QUALITY_RECIPE,
        "thresholds": dict(QUALITY_THRESHOLDS),
        "page_count": {
            "source": expected_pages,
            "parsed": parsed_page_count,
            "match": page_count_match,
        },
        "text": text_total,
        "numbers": number_total,
        "number_support": number_support,
        "numbers_body_only": {
            key: number_body[key]
            for key in ("recall", "precision", "missing_count", "added_count", "source_count", "parsed_count")
        },
        "furniture_block_count": len(furniture_blocks),
        "picture_text_block_count": sum(1 for block in quality_blocks if block.get("in_picture")),
        "pages": pages_out,
    }


def grade_asset(quality: dict[str, Any], tables: list[dict[str, Any]]) -> tuple[str, list[str]]:
    t = quality.get("thresholds") or QUALITY_THRESHOLDS
    reasons_fail: list[str] = []
    reasons_review: list[str] = []
    if not quality["page_count"]["match"]:
        reasons_fail.append("page count differs from the PDF")
    support = quality.get("number_support", {}).get("support", 1.0)
    if support < t["fail_number_support_below"]:
        reasons_fail.append("numbers not found on their source pages (fail threshold)")
    elif support < t["review_number_support_below"]:
        reasons_review.append("some numbers not found on their source pages")
    if quality["text"]["recall"] < t["review_text_recall_below"]:
        reasons_review.append("text recall below threshold")
    if quality["numbers"]["recall"] < t["review_number_recall_below"]:
        reasons_review.append("number recall below threshold")
    # Count precision (numbers repeated more often than on the page) is
    # reported but not graded: on the corpus it was benign duplication such as
    # chart labels emitted both as a table and as text.
    failed_tables = [table["table_id"] for table in tables if table.get("grade") == "fail"]
    if failed_tables:
        reasons_review.append(f"{len(failed_tables)} table(s) failed table checks")
    if reasons_fail:
        return "fail", reasons_fail + reasons_review
    if reasons_review:
        return "review", reasons_review
    return "pass", []


DECODE_LIMIT_RE = re.compile(
    r"Discarding the (\d+)x(\d+) structure predicted for table (\d+) on page (\d+)"
)
DROPPED_CELLS_RE = re.compile(
    r"(\d+) of (\d+) pdf cells matched neither a row nor a column band of the (\d+)x(\d+) grid"
)


def _fitz_clip_from_block(block: dict[str, Any], page_height: float):
    import fitz

    bbox = block.get("bbox")
    if not bbox:
        return None
    left, top, right, bottom = bbox
    origin = (block.get("bbox_origin") or "").lower()
    if "bottom" in origin:
        y0 = page_height - max(top, bottom)
        y1 = page_height - min(top, bottom)
    else:
        y0, y1 = min(top, bottom), max(top, bottom)
    return fitz.Rect(min(left, right), y0, max(left, right), y1)


def _words_in_clip(page: Any, clip: Any) -> list[str]:
    """Words whose centers fall inside ``clip``.

    ``clip`` is in the displayed (rotated) page space that Docling uses.
    PyMuPDF returns word boxes in unrotated space, so they are rotated first.
    """

    import fitz

    rotate = page.rotation_matrix if page.rotation else None
    words = []
    for word in page.get_text("words") or []:
        rect = fitz.Rect(word[:4])
        if rotate is not None:
            rect = rect * rotate
        text = word[4]
        cx, cy = (rect.x0 + rect.x1) / 2, (rect.y0 + rect.y1) / 2
        if clip.x0 <= cx <= clip.x1 and clip.y0 <= cy <= clip.y1:
            words.append(str(text))
    return words


def match_table_warnings(
    tables: list[dict[str, Any]],
    converter_warnings: list[str],
) -> list[dict[str, Any]]:
    """Attach converter warnings to tables.

    Decode-limit warnings name a page, so they attach to tables on that page.
    Dropped-cell warnings name only the predicted grid size; they attach as
    possible matches to tables of that shape. Per-table numeric coverage is
    the authoritative check either way.
    """

    unmatched: list[dict[str, Any]] = []
    for message in converter_warnings:
        decode = DECODE_LIMIT_RE.search(message)
        dropped = DROPPED_CELLS_RE.search(message)
        if decode:
            page = int(decode.group(4))
            targets = [table for table in tables if page in table["pages"]]
            kind = "decode_limit"
        elif dropped:
            shape = (int(dropped.group(3)), int(dropped.group(4)))
            targets = [table for table in tables if (table["rows"], table["columns"]) == shape]
            kind = "dropped_cells"
        else:
            continue
        exact = kind == "decode_limit" or len(targets) == 1
        for table in targets:
            table["warnings"].append({"kind": kind, "message": message, "exact_match": exact})
        if not targets:
            unmatched.append({"kind": kind, "message": message})
    return unmatched


def grade_table(table: dict[str, Any]) -> None:
    t = QUALITY_THRESHOLDS
    numbers = table["source_check"]["numbers"]
    text = table["source_check"]["text"]
    flags: list[str] = []
    fail = False
    min_values = t["table_fail_min_value_count"]
    missing_count = numbers.get("missing_count", numbers["source_count"] - numbers.get("shared_count", 0))
    if (
        numbers["source_count"]
        and numbers["recall"] < t["table_fail_number_recall_below"]
        and missing_count >= min_values
    ):
        flags.append("many source numbers missing from table")
        fail = True
    elif numbers["source_count"] and numbers["recall"] < t["table_review_number_recall_below"]:
        flags.append("source numbers missing from table")
    support = table["source_check"].get("number_support") or {
        "parsed_count": numbers["parsed_count"],
        "support": numbers["precision"],
        "unsupported_count": round(numbers["parsed_count"] * (1 - numbers["precision"])),
    }
    if (
        support["parsed_count"]
        and support["support"] < t["table_fail_number_support_below"]
        and support.get("unsupported_count", min_values) >= min_values
    ):
        flags.append("table numbers not found in source region")
        fail = True
    elif support["parsed_count"] and support["support"] < t["table_review_number_support_below"]:
        flags.append("some table numbers not found in source region")
    if text["source_count"] and text["recall"] < t["table_review_text_recall_below"]:
        flags.append("source text missing from table")
    if table["rows"] <= 1 or table["columns"] <= 1:
        flags.append("degenerate shape")
    elif table["empty_cell_share"] > t["table_review_empty_cell_share_above"]:
        flags.append("mostly empty grid")
    for warning in table["warnings"]:
        if warning["kind"] == "decode_limit":
            flags.append("structure discarded by converter")
            fail = True
        elif warning["exact_match"]:
            flags.append("converter dropped cells")
        else:
            flags.append("converter may have dropped cells")
    table["flags"] = list(dict.fromkeys(flags))
    table["grade"] = "fail" if fail else ("review" if flags else "pass")

