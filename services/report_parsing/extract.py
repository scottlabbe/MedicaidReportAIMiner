"""Convert a PDF and extract blocks, tables, figures, and page text.

Runs only in the isolated Docling environment. Docling imports stay inside
functions so importing this module from the project environment is safe.
"""

from __future__ import annotations

from hashlib import sha256
import logging
import os
from pathlib import Path
import time
from typing import Any
import warnings

from .files import _sha256_path, _write_jsonl, atomic_write_json, atomic_write_text
from .quality import (
    TABLE_LABELS,
    _block_pages,
    _block_regions,
    _counter_metrics,
    _fitz_clip_from_block,
    _support_metrics,
    _words_in_clip,
    calculate_quality,
    extract_numbers,
    grade_asset,
    grade_table,
    match_table_warnings,
    normalize_tokens,
)
from .recipe import Recipe
from .text_layer import inspect_text_layer, require_text_layer


PAGE_SCALE = 2.0
# v2 keeps sibling headings as siblings when a report skips heading levels.
BLOCK_SCHEMA_VERSION = "source-block-v2"


class _ConversionWarningCollector(logging.Handler):
    """Collect converter warnings without changing the process logging setup."""

    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        try:
            message = self.format(record).strip()
        except Exception:
            return
        if message:
            self.messages.append(message)


def _convert_with_warnings(converter: Any, source: Path, **kwargs: Any) -> tuple[Any, list[str]]:
    collector = _ConversionWarningCollector()
    root_logger = logging.getLogger()
    root_logger.addHandler(collector)
    caught: list[warnings.WarningMessage] = []
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            conversion = converter.convert(source, **kwargs)
    finally:
        root_logger.removeHandler(collector)

    messages = collector.messages + [
        f"{warning.category.__name__}: {warning.message}" for warning in caught
    ]
    return conversion, list(dict.fromkeys(messages))


def _item_text(item: Any, document: Any) -> str:
    label = getattr(getattr(item, "label", None), "value", str(getattr(item, "label", "other")))
    if label in {"table", "document_index"} and hasattr(item, "export_to_markdown"):
        try:
            return item.export_to_markdown(document).strip()
        except Exception:
            pass
    text = getattr(item, "text", None)
    if text:
        return str(text).strip()
    if label == "picture" and hasattr(item, "caption_text"):
        try:
            return str(item.caption_text(document)).strip()
        except Exception:
            return ""
    return ""


def _quality_text_of(item: Any, label: str, text: str) -> str:
    """Text used for fidelity checks, as opposed to display text.

    Tables use each cell once: the Markdown export repeats merged cells across
    every grid position and repeats the caption, which inflates numbers. List
    items include their marker ("1.", "a)"), which Docling stores apart from
    the text.
    """

    if label in TABLE_LABELS:
        cells = getattr(getattr(item, "data", None), "table_cells", None)
        if cells:
            return "\n".join(str(cell.text or "") for cell in cells)
        return text
    if label == "list_item":
        marker = str(getattr(item, "marker", "") or "").strip()
        if marker and not text.startswith(marker):
            return f"{marker} {text}"
    return text


def _label_of(item: Any) -> str:
    return getattr(getattr(item, "label", None), "value", str(getattr(item, "label", "other")))


def _content_layer_of(item: Any) -> str:
    layer = getattr(item, "content_layer", None)
    return getattr(layer, "value", str(layer)) if layer is not None else "body"


def _parent_ref(item: Any) -> str:
    parent = getattr(item, "parent", None)
    return str(getattr(parent, "cref", "") or "")


def _block_from_item(
    item: Any,
    document: Any,
    index: int,
    heading_path: list[str],
) -> dict[str, Any] | None:
    label = _label_of(item)
    text = _item_text(item, document)
    provenance = list(getattr(item, "prov", []) or [])
    if not provenance and not text:
        return None
    regions: list[dict[str, Any]] = []
    for prov in provenance:
        box = prov.bbox
        regions.append(
            {
                "page": int(prov.page_no),
                "bbox": [float(box.l), float(box.t), float(box.r), float(box.b)],
                "bbox_origin": getattr(getattr(box, "coord_origin", None), "value", None),
            }
        )
    pages = sorted({region["page"] for region in regions})
    first = regions[0] if regions else {}
    ref = str(getattr(item, "self_ref", f"#/items/{index}"))
    level = getattr(item, "level", None)
    return {
        "schema_version": BLOCK_SCHEMA_VERSION,
        "block_ref": ref,
        "index": index,
        "label": label,
        "content_layer": _content_layer_of(item),
        "in_picture": _parent_ref(item).startswith("#/pictures/"),
        "level": int(level) if level is not None else None,
        "page": pages[0] if pages else None,
        "page_end": pages[-1] if pages else None,
        "pages": pages,
        "bbox": first.get("bbox"),
        "bbox_origin": first.get("bbox_origin"),
        "regions": regions,
        "heading_path": list(heading_path),
        "text": text,
        "quality_text": _quality_text_of(item, label, text),
        "text_sha256": sha256(text.encode("utf-8")).hexdigest(),
    }


def extract_blocks(document: Any) -> tuple[list[dict[str, Any]], list[tuple[Any, dict[str, Any]]]]:
    """Return source blocks and (table item, table block) pairs.

    Body and furniture (page headers/footers) are both kept so quality checks
    compare like with like. Text inside pictures (chart labels) is included
    and marked ``in_picture``. Furniture never changes the heading path.
    """

    from docling_core.types.doc import ContentLayer

    blocks: list[dict[str, Any]] = []
    tables: list[tuple[Any, dict[str, Any]]] = []
    headings: list[tuple[int, str]] = []
    iterator = document.iterate_items(
        included_content_layers={ContentLayer.BODY, ContentLayer.FURNITURE},
        traverse_pictures=True,
    )
    for index, (item, _tree_level) in enumerate(iterator):
        label = _label_of(item)
        text = _item_text(item, document)
        if (
            label == "section_header"
            and text
            and _content_layer_of(item) == "body"
        ):
            heading_level = max(1, int(getattr(item, "level", 1) or 1))
            while headings and headings[-1][0] >= heading_level:
                headings.pop()
            headings.append((heading_level, text))
        block = _block_from_item(
            item, document, index, [heading for _level, heading in headings]
        )
        if block is None:
            continue
        blocks.append(block)
        if label in TABLE_LABELS:
            tables.append((item, block))
    return blocks, tables


def _table_cells(item: Any) -> tuple[int, int, list[str], float]:
    """Rows, columns, cell texts, and the empty-cell share of the grid."""

    data = getattr(item, "data", None)
    if data is None:
        return 0, 0, [], 1.0
    rows = int(getattr(data, "num_rows", 0) or 0)
    columns = int(getattr(data, "num_cols", 0) or 0)
    texts = [str(cell.text or "") for cell in getattr(data, "table_cells", []) or []]
    grid = getattr(data, "grid", None) or []
    total = sum(len(row) for row in grid)
    empty = sum(1 for row in grid for cell in row if not str(getattr(cell, "text", "") or "").strip())
    share = empty / total if total else 1.0
    return rows, columns, texts, share


def export_tables(
    document: Any,
    table_pairs: list[tuple[Any, dict[str, Any]]],
    pdf_path: Path,
    output_dir: Path,
    converter_warnings: list[str] | None = None,
    write_files: bool = True,
    *,
    id_format: str = "table-{:04d}",
    include_html: bool = False,
    write_index: bool = True,
) -> list[dict[str, Any]]:
    """Export each table with crops and a source-region check.

    The source check compares numbers and words that the PDF text layer places
    inside the table's bounding boxes with the table's cell text. This is how
    dropped or invented cells are found per table.
    """

    import fitz

    if write_files:
        output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    with fitz.open(pdf_path) as source:
        for index, (item, block) in enumerate(table_pairs, start=1):
            table_id = id_format.format(index)
            try:
                dataframe = item.export_to_dataframe(document)
            except Exception:
                dataframe = None
            n_rows, n_columns, cell_texts, empty_share = _table_cells(item)
            table_text = "\n".join(cell_texts) if cell_texts else block.get("text", "")
            csv_name = None
            preview: list[list[str]] = []
            columns: list[str] = []
            if dataframe is not None:
                if write_files:
                    csv_name = f"{table_id}.csv"
                    dataframe.to_csv(output_dir / csv_name, index=False)
                preview = [
                    ["" if value is None else str(value) for value in row]
                    for row in dataframe.head(30).itertuples(index=False, name=None)
                ]
                columns = [str(column) for column in dataframe.columns]

            html_name = None
            if include_html and write_files:
                try:
                    markup = item.export_to_html(document)
                except Exception:
                    markup = ""
                if markup:
                    html_name = f"{table_id}.html"
                    atomic_write_text(output_dir / html_name, markup + "\n")

            crops: list[dict[str, Any]] = []
            source_words: list[str] = []
            for region in _block_regions(block):
                page_no = int(region["page"])
                if not 1 <= page_no <= len(source):
                    continue
                page = source[page_no - 1]
                clip = _fitz_clip_from_block(region, float(page.rect.height))
                if not clip or clip.is_empty:
                    continue
                clip = clip & page.rect
                if clip.is_empty:
                    continue
                source_words.extend(_words_in_clip(page, clip))
                crop_name = f"{table_id}-p{page_no:04d}.png"
                if write_files:
                    page.get_pixmap(
                        matrix=fitz.Matrix(PAGE_SCALE, PAGE_SCALE),
                        clip=clip,
                        alpha=False,
                    ).save(output_dir / crop_name)
                crops.append({"page": page_no, "file": crop_name})
            source_text = " ".join(source_words)
            pages = _block_pages(block) or [1]
            rows.append(
                {
                    "table_id": table_id,
                    "block_ref": block.get("block_ref"),
                    "page": pages[0],
                    "pages": pages,
                    "bbox": block.get("bbox"),
                    "rows": n_rows or (int(dataframe.shape[0]) if dataframe is not None else 0),
                    "columns": n_columns or (int(dataframe.shape[1]) if dataframe is not None else 0),
                    "empty_cell_share": round(empty_share, 4),
                    "csv": csv_name,
                    "crop": crops[0]["file"] if crops else None,
                    "crops": crops,
                    "headers": columns,
                    "preview": preview,
                    "cell_text_sha256": sha256(table_text.encode("utf-8")).hexdigest(),
                    "numeric_tokens": extract_numbers(table_text),
                    "source_check": {
                        "method": "pdf words whose centers fall inside the table regions",
                        "numbers": _counter_metrics(extract_numbers(source_text), extract_numbers(table_text)),
                        "number_support": _support_metrics(extract_numbers(source_text), extract_numbers(table_text)),
                        "text": _counter_metrics(normalize_tokens(source_text), normalize_tokens(table_text)),
                    },
                    "warnings": [],
                }
            )
            if include_html:
                rows[-1]["html"] = html_name
    unmatched = match_table_warnings(rows, converter_warnings or [])
    for row in rows:
        grade_table(row)
    if write_files and write_index:
        atomic_write_json(output_dir / "index.json", rows)
        if unmatched:
            atomic_write_json(output_dir / "unmatched-warnings.json", unmatched)
    return rows


def _build_converter(recipe: Recipe, models_path: Path):
    from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import (
        HeadingHierarchyOptions,
        PdfPipelineOptions,
        TableFormerMode,
    )
    from docling.document_converter import DocumentConverter, PdfFormatOption

    device = AcceleratorDevice(recipe.device)
    options = PdfPipelineOptions(
        artifacts_path=models_path,
        do_ocr=False,
        force_backend_text=recipe.force_backend_text,
        do_table_structure=True,
        generate_picture_images=True,
        generate_page_images=False,
        images_scale=2.0,
        enable_remote_services=False,
        accelerator_options=AcceleratorOptions(device=device),
        heading_hierarchy_options=HeadingHierarchyOptions(
            enabled=recipe.heading_hierarchy
        ),
    )
    options.table_structure_options.do_cell_matching = True
    options.table_structure_options.mode = TableFormerMode(recipe.table_mode)
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )


def _package_version(package: str) -> str:
    from importlib.metadata import version

    return version(package)


class PeakMemorySampler:
    """Sample this process's resident memory while a conversion runs."""

    def __init__(self, interval: float = 0.05) -> None:
        self.interval = interval
        self.start_bytes = 0
        self.peak_bytes = 0
        self.method = "psutil-rss-sampled"
        self._stop = None
        self._thread = None

    def _rss(self) -> int:
        import psutil

        return int(psutil.Process().memory_info().rss)

    def __enter__(self) -> "PeakMemorySampler":
        import threading

        try:
            self.start_bytes = self.peak_bytes = self._rss()
        except Exception:
            self.method = "ru_maxrss-process-lifetime"
            self.start_bytes = 0
            return self
        self._stop = threading.Event()

        def run() -> None:
            while not self._stop.is_set():
                try:
                    self.peak_bytes = max(self.peak_bytes, self._rss())
                except Exception:
                    return
                self._stop.wait(self.interval)

        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        if self._stop is not None:
            self._stop.set()
            self._thread.join(timeout=2)
            try:
                self.peak_bytes = max(self.peak_bytes, self._rss())
            except Exception:
                pass
        else:
            import resource

            # macOS reports bytes, Linux kilobytes.
            value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            self.peak_bytes = int(value if os.uname().sysname == "Darwin" else value * 1024)

    def payload(self, pages: int) -> dict[str, Any]:
        mib = 1024 * 1024
        growth = max(0, self.peak_bytes - self.start_bytes)
        return {
            "method": self.method,
            "start_rss_mib": round(self.start_bytes / mib, 1),
            "peak_rss_mib": round(self.peak_bytes / mib, 1),
            "growth_mib": round(growth / mib, 1),
            "growth_mib_per_page": round(growth / mib / max(1, pages), 2),
        }



FIGURE_LABELS = {"picture"}


def export_figures(
    blocks: list[dict[str, Any]], pdf_path: Path, output_dir: Path
) -> list[dict[str, Any]]:
    """Crop every picture region from the PDF and return the figure index."""

    import fitz

    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    with fitz.open(pdf_path) as source:
        for block in blocks:
            if block["label"] not in FIGURE_LABELS:
                continue
            figure_id = f"f{len(rows) + 1:04d}"
            files: list[str] = []
            share = 0.0
            for region in _block_regions(block):
                page_no = int(region["page"])
                if not 1 <= page_no <= len(source):
                    continue
                page = source[page_no - 1]
                clip = _fitz_clip_from_block(region, float(page.rect.height))
                clip = clip & page.rect if clip else None
                if clip is None or clip.is_empty or clip.width < 1 or clip.height < 1:
                    continue
                share = max(share, abs(clip) / abs(page.rect))
                name = f"{figure_id}-p{page_no:04d}.png"
                page.get_pixmap(
                    matrix=fitz.Matrix(PAGE_SCALE, PAGE_SCALE), clip=clip, alpha=False
                ).save(output_dir / name)
                files.append(name)
            rows.append(
                {
                    "figure_id": figure_id,
                    "block_ref": block["block_ref"],
                    "page": block["page"],
                    "pages": block["pages"],
                    "bbox": block["bbox"],
                    "bbox_origin": block["bbox_origin"],
                    "page_share": round(share, 4),
                    "caption": block["text"],
                    "files": files,
                }
            )
    return rows


def plain_text(blocks: list[dict[str, Any]]) -> str:
    """Body text in reading order with a marker wherever the page changes."""

    parts: list[str] = []
    current: int | None = None
    for block in blocks:
        if block["content_layer"] != "body" or not block["text"]:
            continue
        if block["page"] is not None and block["page"] != current:
            current = block["page"]
            parts.append(f"[page {current}]")
        parts.append(block["text"])
    return "\n\n".join(parts) + "\n"


def write_derived_members(
    document: Any,
    converter_warnings: list[str],
    pdf_path: Path,
    text_layer: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    """Write every bundle member that is generated from ``document.json``.

    Nothing here needs the conversion models, so a later fix can rebuild these
    files from the saved document, its converter warnings, and the source PDF.
    """

    from docling_core.types.doc import ImageRefMode

    blocks, table_pairs = extract_blocks(document)
    quality = calculate_quality(pdf_path, blocks, len(document.pages))
    tables = export_tables(
        document,
        table_pairs,
        pdf_path,
        output_dir / "tables",
        converter_warnings,
        id_format="t{:04d}",
        include_html=True,
        write_index=False,
    )
    grade, reasons = grade_asset(quality, tables)
    figures = export_figures(blocks, pdf_path, output_dir / "figures")

    table_ids = {table["block_ref"]: table["table_id"] for table in tables}
    figure_ids = {figure["block_ref"]: figure["figure_id"] for figure in figures}
    rows = []
    for block in blocks:
        row = {key: value for key, value in block.items() if key != "quality_text"}
        row["table_id"] = table_ids.get(block["block_ref"])
        row["figure_id"] = figure_ids.get(block["block_ref"])
        rows.append(row)
    _write_jsonl(output_dir / "blocks.jsonl", rows)
    # The preview repeats the CSV; consumers read the table files instead.
    _write_jsonl(
        output_dir / "tables/index.jsonl",
        ({key: value for key, value in table.items() if key != "preview"} for table in tables),
    )
    _write_jsonl(output_dir / "figures/index.jsonl", figures)

    placeholder = {"image_mode": ImageRefMode.PLACEHOLDER}
    document.save_as_markdown(
        output_dir / "document.md",
        page_break_placeholder="\n\n<!-- page break -->\n\n",
        **placeholder,
    )
    text = plain_text(blocks)
    atomic_write_text(output_dir / "document.txt", text)
    for page_no in range(1, quality["page_count"]["source"] + 1):
        content = document.export_to_markdown(page_no=page_no, **placeholder).strip()
        atomic_write_text(output_dir / f"pages/{page_no:04d}.md", content + "\n" if content else "")

    table_grades = {
        name: sum(table["grade"] == name for table in tables) for name in ("pass", "review", "fail")
    }
    atomic_write_json(
        output_dir / "quality.json",
        {
            **quality,
            "grade": grade,
            "grade_reasons": reasons,
            "table_grades": table_grades,
            "text_layer": text_layer,
        },
    )
    return {
        "grade": grade,
        "grade_reasons": reasons,
        "table_grade_counts": table_grades,
        "quality_summary": {
            "text_recall": quality["text"]["recall"],
            "number_recall": quality["numbers"]["recall"],
            "number_support": quality["number_support"]["support"],
            "page_count_match": quality["page_count"]["match"],
        },
        "counts": {
            "page_count": quality["page_count"]["source"],
            "block_count": len(blocks),
            "table_count": len(tables),
            "figure_count": len(figures),
            "char_count": len(text),
        },
    }


def convert_to_bundle(converter: Any, pdf_path: Path, output_dir: Path) -> dict[str, Any]:
    """Convert one verified PDF and write every member except the manifest."""

    text_layer = inspect_text_layer(pdf_path)
    require_text_layer(text_layer)

    from docling_core.types.doc import DoclingDocument, ImageRefMode

    started = time.perf_counter()
    with PeakMemorySampler() as memory:
        conversion, converter_warnings = _convert_with_warnings(converter, pdf_path)
    duration = time.perf_counter() - started
    conversion.document.save_as_json(
        output_dir / "document.json",
        image_mode=ImageRefMode.PLACEHOLDER,
        ensure_ascii=False,
        sort_keys=True,
        coord_precision=4,
        confid_precision=6,
    )
    # Derive from the saved file, whose coordinates are rounded, so that a later
    # rebuild from document.json gives the same bytes.
    document = DoclingDocument.load_from_json(output_dir / "document.json")
    result = write_derived_members(
        document, converter_warnings, pdf_path, text_layer.payload(), output_dir
    )
    atomic_write_json(
        output_dir / "conversion.json",
        {
            "schema_version": "report-parse-conversion-v1",
            "converter_warnings": converter_warnings,
            "duration_seconds": round(duration, 3),
            "memory": memory.payload(text_layer.page_count),
            "packages": {
                name: _package_version(name)
                for name in ("docling", "docling-core", "docling-parse", "docling-ibm-models", "torch", "pymupdf")
            },
        },
    )
    return {
        **result,
        "image_only_pages": text_layer.image_only_pages,
        "document_sha256": _sha256_path(output_dir / "document.json"),
        "duration_seconds": round(duration, 3),
    }
