"""Find pages whose content is a scanned image rather than text.

The parse and its quality checks both rely on the PDF text layer, so a scanned
page looks complete to them. These pages are recorded beside the quality grade;
they never change it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


IMAGE_ONLY_RULE = "image-only-v1"
MAX_WORDS = 25
MIN_IMAGE_SHARE = 0.5
MIN_WHITE_SHARE = 0.6
WHITE_LEVEL = 235
RENDER_DPI = 40
MAX_DOCUMENT_SHARE = 0.5


class NoTextLayerError(ValueError):
    """The document is mostly scanned, so a text-layer parse would be misleading."""


@dataclass(frozen=True)
class TextLayerReport:
    page_count: int
    pages_with_words: int
    image_only_pages: list[dict[str, Any]]

    def payload(self) -> dict[str, Any]:
        return {
            "rule": IMAGE_ONLY_RULE,
            "page_count": self.page_count,
            "pages_with_words": self.pages_with_words,
            "image_only_pages": self.image_only_pages,
        }


def inspect_text_layer(pdf_path: Path) -> TextLayerReport:
    """List image-only pages.

    A near-white render separates a scanned document from a photographic cover.
    The rule finds candidates: a scanned page under a long text header is missed.
    """

    import fitz

    flagged: list[dict[str, Any]] = []
    with_words = 0
    with fitz.open(pdf_path) as document:
        page_count = len(document)
        for number, page in enumerate(document, start=1):
            words = len(page.get_text("words"))
            with_words += bool(words)
            if words >= MAX_WORDS:
                continue
            area = abs(page.rect)
            share = max(
                (abs(fitz.Rect(info["bbox"]) & page.rect) / area for info in page.get_image_info()),
                default=0.0,
            )
            if share < MIN_IMAGE_SHARE:
                continue
            samples = page.get_pixmap(dpi=RENDER_DPI, colorspace=fitz.csGRAY, alpha=False).samples
            white = sum(value > WHITE_LEVEL for value in samples) / max(1, len(samples))
            if white <= MIN_WHITE_SHARE:
                continue
            flagged.append(
                {
                    "page": number,
                    "words": words,
                    "image_share": round(share, 3),
                    "white_share": round(white, 3),
                }
            )
    return TextLayerReport(page_count, with_words, flagged)


def require_text_layer(report: TextLayerReport) -> None:
    pages = [page["page"] for page in report.image_only_pages]
    if not report.pages_with_words:
        raise NoTextLayerError("no page has any extractable words")
    if len(pages) > report.page_count * MAX_DOCUMENT_SHARE:
        listed = ", ".join(map(str, pages[:20])) + (", ..." if len(pages) > 20 else "")
        raise NoTextLayerError(
            f"{len(pages)} of {report.page_count} pages are scanned images: {listed}"
        )
