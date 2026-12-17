"""Small, dependency-free policies for queue document downloads."""

from __future__ import annotations

from html.parser import HTMLParser
from urllib.parse import urljoin, urlparse


TRANSIENT_HTTP_STATUS_CODES = {408, 425, 429}


class NonPdfDownloadError(ValueError):
    """Raised when a queued report URL returns a page instead of a PDF."""


class _AnchorParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.links: list[tuple[str, str]] = []
        self._href: str | None = None
        self._text_parts: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag.lower() != "a" or self._href is not None:
            return
        attributes = dict(attrs)
        self._href = attributes.get("href")
        self._text_parts = []

    def handle_data(self, data):
        if self._href is not None:
            self._text_parts.append(data)

    def handle_endtag(self, tag):
        if tag.lower() == "a" and self._href is not None:
            self.links.append((self._href, " ".join(self._text_parts)))
            self._href = None
            self._text_parts = []


def should_retry_http_status(status_code: int | None) -> bool:
    """Return whether an HTTP failure is likely to succeed on a later attempt."""
    if status_code is None:
        return True
    return status_code in TRANSIENT_HTTP_STATUS_CODES or status_code >= 500


def is_pdf_content(content: bytes) -> bool:
    return bool(content and content.lstrip().startswith(b"%PDF-"))


def require_pdf_content(content: bytes, source_url: str) -> None:
    """Reject empty, HTML, and other non-PDF responses before ingestion starts."""
    if not is_pdf_content(content):
        raise NonPdfDownloadError(
            "The report URL did not return a PDF. It may point to a summary page; "
            f"review the source URL and select its full-report PDF link: {source_url}"
        )


def extract_pdf_candidate_urls(
    html: str, base_url: str, max_candidates: int = 5
) -> list[str]:
    """Rank explicit PDF/full-report links found on a report landing page."""
    parser = _AnchorParser()
    parser.feed(html[:2_000_000])

    ranked: list[tuple[int, int, str]] = []
    seen: set[str] = set()
    for position, (href, label) in enumerate(parser.links):
        absolute_url = urljoin(base_url, href.strip())
        parsed = urlparse(absolute_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            continue
        absolute_url = absolute_url.split("#", 1)[0]
        if absolute_url in seen:
            continue

        url_text = absolute_url.casefold()
        label_text = " ".join(label.split()).casefold()
        score = 0
        if parsed.path.casefold().endswith(".pdf"):
            score += 100
        elif ".pdf" in url_text:
            score += 80
        if "full report" in label_text:
            score += 50
        elif "download report" in label_text or "view report" in label_text:
            score += 40
        elif "report pdf" in label_text or label_text == "pdf":
            score += 30
        if "download" in url_text and "report" in url_text:
            score += 15

        if score:
            seen.add(absolute_url)
            ranked.append((-score, position, absolute_url))

    ranked.sort()
    return [url for _, _, url in ranked[:max_candidates]]
