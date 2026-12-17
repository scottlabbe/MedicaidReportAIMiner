# utils/pdf_storage.py
"""
Legacy filesystem helpers for ingested report PDFs.

Canonical source assets are stored by exact raw SHA-256 through
``services.pdf_assets``; nothing here writes to ``storage/pdfs``. Reads go
through the ledger-first resolver, and the remaining helpers stage uploads
awaiting queue processing.
"""
import os
import logging
from typing import Optional

logger = logging.getLogger(__name__)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PDF_STORAGE_DIR = os.path.join("storage", "pdfs")
UPLOAD_STAGING_DIR = os.path.join("storage", "uploads")


def pdf_relative_path(content_hash: str) -> str:
    """Canonical relative path for a PDF given its content hash."""
    return os.path.join(PDF_STORAGE_DIR, f"{content_hash}.pdf")


def resolve_storage_path(relative_path: str) -> str:
    """Resolve a stored relative path to an absolute path under the project root."""
    if os.path.isabs(relative_path):
        return relative_path
    return os.path.join(PROJECT_ROOT, relative_path)


def load_pdf_bytes(report) -> Optional[bytes]:
    """
    Load the source PDF bytes for a Report, ledger first.

    The active primary asset link is authoritative and its bytes are checked
    against the asset's raw SHA-256. Historical paths are read only when the
    report has no active link. Returns None if no source is found; raises
    ``AssetIntegrityError`` if the registered asset file is missing or altered.
    """
    from services.pdf_assets.resolution import resolve_report_pdf

    resolved = resolve_report_pdf(report)
    return resolved.raw_bytes if resolved is not None else None


def save_upload_bytes(file_hash: str, raw_bytes: bytes) -> str:
    """
    Stage an uploaded PDF awaiting queue processing, returning the relative path.

    Keyed by file hash (content hash isn't known until ingestion).
    """
    from services.pdf_assets.validation import validate_pdf_bytes

    validation = validate_pdf_bytes(raw_bytes)
    if not validation.is_valid_pdf:
        raise ValueError(
            f"refusing to stage invalid PDF ({validation.validation_status}): "
            f"{validation.error or 'validation failed'}"
        )
    if validation.raw_sha256 != file_hash:
        raise ValueError("upload file hash does not match staged bytes")
    relative_path = os.path.join(UPLOAD_STAGING_DIR, f"{file_hash}.pdf")
    absolute_path = resolve_storage_path(relative_path)

    if os.path.exists(absolute_path):
        with open(absolute_path, "rb") as stream:
            existing = validate_pdf_bytes(stream.read())
        if not existing.is_valid_pdf or existing.raw_sha256 != file_hash:
            raise ValueError(
                f"existing upload staging path has different or invalid bytes: {relative_path}"
            )
        return relative_path

    os.makedirs(os.path.dirname(absolute_path), exist_ok=True)
    temp_path = f"{absolute_path}.tmp"
    with open(temp_path, "wb") as f:
        f.write(raw_bytes)
    os.replace(temp_path, absolute_path)
    return relative_path


def load_bytes_from_path(relative_path: str) -> Optional[bytes]:
    """Load bytes from a storage-relative path, or None if missing."""
    if not relative_path:
        return None
    absolute_path = resolve_storage_path(relative_path)
    if not os.path.exists(absolute_path):
        return None
    with open(absolute_path, "rb") as f:
        return f.read()


def has_stored_pdf(report) -> bool:
    """Whether the report's source PDF can be resolved (ledger first)."""
    from services.pdf_assets.resolution import AssetIntegrityError, resolve_report_pdf

    try:
        return resolve_report_pdf(report) is not None
    except (AssetIntegrityError, OSError) as error:
        logger.error("Source PDF for report %s is unavailable: %s", getattr(report, "id", None), error)
        return False
