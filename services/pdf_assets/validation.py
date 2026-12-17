"""Deterministic PDF byte validation and identity extraction."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import io
from pathlib import Path

import fitz


VALIDATOR_NAME = "pymupdf-signature-validator"
VALIDATOR_VERSION = "pdf-validator-v1"


@dataclass(frozen=True)
class PDFValidation:
    raw_sha256: str
    byte_size: int
    validation_status: str
    media_type: str
    extension: str
    page_count: int | None = None
    text_sha256: str | None = None
    extractable_text_chars: int | None = None
    error: str | None = None
    validator_name: str = VALIDATOR_NAME
    validator_version: str = VALIDATOR_VERSION

    @property
    def is_valid_pdf(self) -> bool:
        return self.validation_status == "verified_pdf"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict) -> "PDFValidation":
        fields = cls.__dataclass_fields__
        return cls(**{key: item for key, item in value.items() if key in fields})


def _non_pdf_media_type(raw_bytes: bytes) -> str:
    prefix = raw_bytes[:4096].lstrip().lower()
    if prefix.startswith((b"<!doctype html", b"<html")) or b"<html" in prefix:
        return "text/html"
    if not raw_bytes:
        return "application/x-empty"
    return "application/octet-stream"


def validate_pdf_bytes(raw_bytes: bytes) -> PDFValidation:
    """Validate exact bytes and compute physical and extracted-text identities."""
    raw_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    byte_size = len(raw_bytes)
    if not raw_bytes.lstrip().startswith(b"%PDF-"):
        return PDFValidation(
            raw_sha256=raw_sha256,
            byte_size=byte_size,
            validation_status="invalid_format",
            media_type=_non_pdf_media_type(raw_bytes),
            extension=".pdf",
            error="missing PDF signature",
        )

    try:
        document = fitz.open(stream=io.BytesIO(raw_bytes), filetype="pdf")
        page_count = len(document)
        if page_count < 1:
            document.close()
            return PDFValidation(
                raw_sha256=raw_sha256,
                byte_size=byte_size,
                validation_status="corrupt",
                media_type="application/pdf",
                extension=".pdf",
                page_count=page_count,
                error="PDF contains no pages",
            )
        text_value = "".join(page.get_text() for page in document)
        document.close()
    except Exception as exc:
        return PDFValidation(
            raw_sha256=raw_sha256,
            byte_size=byte_size,
            validation_status="corrupt",
            media_type="application/pdf",
            extension=".pdf",
            error=f"{type(exc).__name__}: {str(exc)[:500]}",
        )

    return PDFValidation(
        raw_sha256=raw_sha256,
        byte_size=byte_size,
        validation_status="verified_pdf",
        media_type="application/pdf",
        extension=".pdf",
        page_count=page_count,
        text_sha256=hashlib.sha256(text_value.encode("utf-8")).hexdigest(),
        extractable_text_chars=len(text_value),
    )


def validate_pdf_path(path: str | Path) -> PDFValidation:
    return validate_pdf_bytes(Path(path).read_bytes())
