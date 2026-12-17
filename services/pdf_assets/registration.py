"""Database registration for validated source PDFs."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import inspect

from .storage import PROJECT_ROOT, store_validated_pdf
from .validation import PDFValidation, validate_pdf_bytes


class AssetVersionConflict(ValueError):
    """The bytes are not provably the report's source file.

    Raised when the bytes differ from the report's active primary asset (a
    possible new version) or, for a report with no asset yet, from the raw
    SHA-256 recorded on the report. Either case needs review: a new version is
    registered so that it supersedes the old link, and a same-text or
    same-URL match is confirmed before linking. Nothing is replaced silently.
    """

    def __init__(
        self,
        report_id: Any,
        expected_raw_sha256: str | None,
        incoming_raw_sha256: str,
        *,
        reason: str = "already has a different active primary asset",
    ):
        self.report_id = report_id
        self.expected_raw_sha256 = expected_raw_sha256
        self.incoming_raw_sha256 = incoming_raw_sha256
        expected = (expected_raw_sha256 or "none recorded")[:12]
        super().__init__(
            f"report {report_id} {reason} ({expected}); incoming PDF "
            f"{incoming_raw_sha256[:12]} needs review before it is linked"
        )


def asset_tables_available(session: Any) -> bool:
    bind = session.get_bind()
    inspector = inspect(bind)
    return inspector.has_table("document_assets") and inspector.has_table("report_asset_links")


def register_report_pdf(
    session: Any,
    report: Any,
    raw_bytes: bytes,
    *,
    actor: str,
    source_path: str | None = None,
    link_basis: str = "raw_sha256",
    run_id: Any | None = None,
    project_root: str | Path = PROJECT_ROOT,
) -> tuple[Any | None, PDFValidation, str]:
    """Validate/store bytes and, when migrated, register the report asset link.

    The file is always validated before storage. During a rolling deployment the
    additive asset tables may not exist yet; in that case this returns ``None`` for
    the asset while still enforcing valid canonical bytes.
    """
    from models import DocumentAsset, ReportAssetLink

    validation = validate_pdf_bytes(raw_bytes)
    if not validation.is_valid_pdf:
        raise ValueError(
            f"invalid PDF asset ({validation.validation_status}): "
            f"{validation.error or 'validation failed'}"
        )
    storage_key = store_validated_pdf(raw_bytes, validation, project_root)
    if not asset_tables_available(session):
        return None, validation, storage_key

    asset = session.query(DocumentAsset).filter_by(
        raw_sha256=validation.raw_sha256
    ).one_or_none()
    if asset is None:
        asset = DocumentAsset(
            raw_sha256=validation.raw_sha256,
            byte_size=validation.byte_size,
            media_type=validation.media_type,
            extension=validation.extension,
            storage_key=storage_key,
            validation_status=validation.validation_status,
            page_count=validation.page_count,
            text_sha256=validation.text_sha256,
            extractable_text_chars=validation.extractable_text_chars,
            first_seen_path=source_path,
            first_seen_run_id=run_id,
            validated_at=datetime.now(timezone.utc),
            validator_name=validation.validator_name,
            validator_version=validation.validator_version,
        )
        session.add(asset)
        session.flush()
    else:
        if asset.byte_size != validation.byte_size or asset.storage_key != storage_key:
            raise ValueError("existing document asset metadata conflicts with canonical bytes")

    existing = session.query(ReportAssetLink).filter(
        ReportAssetLink.report_id == report.id,
        ReportAssetLink.is_primary.is_(True),
        ReportAssetLink.superseded_at.is_(None),
        ReportAssetLink.review_status.in_(("verified", "provisional")),
    ).one_or_none()
    if existing is not None and existing.asset_id != asset.id:
        raise AssetVersionConflict(report.id, existing.asset.raw_sha256, validation.raw_sha256)
    if existing is None:
        session.add(
            ReportAssetLink(
                report_id=report.id,
                asset_id=asset.id,
                role="primary_report",
                is_primary=True,
                link_basis=link_basis,
                review_status="verified",
                source_url=report.original_report_source_url,
                linked_by=actor,
                run_id=run_id,
            )
        )
    report.pdf_storage_path = storage_key
    return asset, validation, storage_key
