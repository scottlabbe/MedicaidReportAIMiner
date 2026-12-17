"""Content-addressed, immutable storage for validated PDF assets."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile

from .validation import PDFValidation, validate_pdf_bytes


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def canonical_storage_key(raw_sha256: str) -> str:
    if len(raw_sha256) != 64 or any(char not in "0123456789abcdef" for char in raw_sha256):
        raise ValueError("raw_sha256 must be a lowercase 64-character hexadecimal digest")
    return f"storage/assets/sha256/{raw_sha256[:2]}/{raw_sha256[2:4]}/{raw_sha256}.pdf"


def resolve_project_path(storage_key: str, project_root: str | Path = PROJECT_ROOT) -> Path:
    root = Path(project_root).resolve()
    candidate = (root / storage_key).resolve()
    if candidate != root and root not in candidate.parents:
        raise ValueError(f"storage path escapes project root: {storage_key}")
    return candidate


def store_validated_pdf(
    raw_bytes: bytes,
    validation: PDFValidation | None = None,
    project_root: str | Path = PROJECT_ROOT,
) -> str:
    """Atomically store valid PDF bytes and return a project-relative storage key."""
    validation = validation or validate_pdf_bytes(raw_bytes)
    if not validation.is_valid_pdf:
        raise ValueError(
            f"refusing to store non-verified PDF ({validation.validation_status}): "
            f"{validation.error or 'validation failed'}"
        )
    if validation.byte_size != len(raw_bytes):
        raise ValueError("validation byte size no longer matches source bytes")
    fresh = validate_pdf_bytes(raw_bytes)
    if fresh.raw_sha256 != validation.raw_sha256 or not fresh.is_valid_pdf:
        raise ValueError("source bytes changed after validation")

    storage_key = canonical_storage_key(validation.raw_sha256)
    destination = resolve_project_path(storage_key, project_root)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        existing = validate_pdf_bytes(destination.read_bytes())
        if not existing.is_valid_pdf or existing.raw_sha256 != validation.raw_sha256:
            raise ValueError(f"canonical destination is corrupt or has unexpected bytes: {storage_key}")
        return storage_key

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{validation.raw_sha256}.",
        suffix=".tmp",
        dir=destination.parent,
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(raw_bytes)
            stream.flush()
            os.fsync(stream.fileno())
        written = validate_pdf_bytes(temporary_path.read_bytes())
        if not written.is_valid_pdf or written.raw_sha256 != validation.raw_sha256:
            raise ValueError("atomic write verification failed")
        os.replace(temporary_path, destination)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    return storage_key
