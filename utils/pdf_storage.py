# utils/pdf_storage.py
"""
Filesystem storage for ingested report PDFs.

PDFs are stored under storage/pdfs/ at the project root, named by the
report's content hash so the same document always maps to the same file.
The relative path is persisted in Report.pdf_storage_path.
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


def save_pdf_bytes(content_hash: str, raw_bytes: bytes) -> str:
    """
    Persist PDF bytes to storage, returning the relative path.

    Idempotent: if the file already exists it is left untouched.
    """
    relative_path = pdf_relative_path(content_hash)
    absolute_path = resolve_storage_path(relative_path)

    if os.path.exists(absolute_path):
        return relative_path

    os.makedirs(os.path.dirname(absolute_path), exist_ok=True)
    temp_path = f"{absolute_path}.tmp"
    with open(temp_path, "wb") as f:
        f.write(raw_bytes)
    os.replace(temp_path, absolute_path)
    logger.info("Stored PDF at %s (%d bytes)", relative_path, len(raw_bytes))
    return relative_path


def load_pdf_bytes(report) -> Optional[bytes]:
    """
    Load stored PDF bytes for a Report.

    Tries the persisted pdf_storage_path first, then falls back to the
    canonical content-hash location. Returns None if no file is found.
    """
    candidates = []
    if report.pdf_storage_path:
        candidates.append(resolve_storage_path(report.pdf_storage_path))
    if report.content_sha256:
        candidates.append(resolve_storage_path(pdf_relative_path(report.content_sha256)))

    for path in candidates:
        if os.path.exists(path):
            with open(path, "rb") as f:
                return f.read()
    return None


def save_upload_bytes(file_hash: str, raw_bytes: bytes) -> str:
    """
    Stage an uploaded PDF awaiting queue processing, returning the relative path.

    Keyed by file hash (content hash isn't known until ingestion).
    """
    relative_path = os.path.join(UPLOAD_STAGING_DIR, f"{file_hash}.pdf")
    absolute_path = resolve_storage_path(relative_path)

    if os.path.exists(absolute_path):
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
    """Whether a stored PDF file exists for this report."""
    if report.pdf_storage_path and os.path.exists(resolve_storage_path(report.pdf_storage_path)):
        return True
    if report.content_sha256 and os.path.exists(
        resolve_storage_path(pdf_relative_path(report.content_sha256))
    ):
        return True
    return False
