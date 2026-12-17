"""Ledger-first resolution of a report's source PDF bytes.

The active primary asset link is authoritative. When it exists, its
content-addressed file is read and checked against the asset's raw SHA-256; a
missing or altered asset is an error, never a reason to fall back to another
file. Only a report with no active link may be read from historical
``pdf_storage_path`` or ``storage/pdfs/<content hash>.pdf`` locations. That
fallback is read-only and temporary: ingestion registers whatever it uses.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import logging
from pathlib import Path
from typing import Any

from .registration import asset_tables_available
from .storage import PROJECT_ROOT, resolve_project_path
from .validation import validate_pdf_bytes


logger = logging.getLogger(__name__)

ACTIVE_REVIEW_STATUSES = ("verified", "provisional")
LEGACY_PDF_DIR = "storage/pdfs"


class AssetIntegrityError(RuntimeError):
    """A report's registered asset file is missing or does not match its hash."""


@dataclass(frozen=True)
class ResolvedReportPDF:
    raw_bytes: bytes
    raw_sha256: str
    storage_key: str
    source: str  # "asset" (ledger) or "legacy" (unregistered historical path)
    asset_uid: str | None = None
    link_review_status: str | None = None

    @property
    def is_registered(self) -> bool:
        return self.source == "asset"


def _session_for(report: Any, session: Any | None) -> Any | None:
    if session is not None:
        return session
    try:
        from sqlalchemy.orm import object_session
    except ImportError:  # pragma: no cover - SQLAlchemy is a runtime dependency
        return None
    try:
        return object_session(report)
    except Exception:
        return None


def active_primary_link(report: Any, session: Any | None = None) -> Any | None:
    """Return the report's active primary asset link, or ``None``.

    ``None`` also covers a database where the additive asset tables have not
    been migrated yet.
    """

    session = _session_for(report, session)
    if session is None or getattr(report, "id", None) is None:
        return None
    if not asset_tables_available(session):
        return None
    from models import ReportAssetLink

    return session.query(ReportAssetLink).filter(
        ReportAssetLink.report_id == report.id,
        ReportAssetLink.is_primary.is_(True),
        ReportAssetLink.superseded_at.is_(None),
        ReportAssetLink.review_status.in_(ACTIVE_REVIEW_STATUSES),
    ).one_or_none()


def legacy_candidates(report: Any) -> list[str]:
    candidates = []
    stored = (getattr(report, "pdf_storage_path", None) or "").strip()
    if stored:
        candidates.append(stored)
    content_hash = getattr(report, "content_sha256", None)
    if content_hash:
        candidates.append(f"{LEGACY_PDF_DIR}/{content_hash}.pdf")
    return list(dict.fromkeys(candidates))


def _read_asset(link: Any, root: Path) -> ResolvedReportPDF:
    asset = link.asset
    path = resolve_project_path(asset.storage_key, root)
    if not path.is_file():
        raise AssetIntegrityError(
            f"registered asset {asset.id} is missing from storage: {asset.storage_key}"
        )
    data = path.read_bytes()
    digest = sha256(data).hexdigest()
    if digest != asset.raw_sha256 or len(data) != asset.byte_size:
        raise AssetIntegrityError(
            f"registered asset {asset.id} does not match its raw SHA-256: {asset.storage_key}"
        )
    return ResolvedReportPDF(
        raw_bytes=data,
        raw_sha256=digest,
        storage_key=asset.storage_key,
        source="asset",
        asset_uid=str(asset.id),
        link_review_status=link.review_status,
    )


def _read_legacy(report: Any, root: Path) -> ResolvedReportPDF | None:
    for candidate in legacy_candidates(report):
        try:
            path = resolve_project_path(candidate, root)
        except ValueError:
            logger.warning("Ignoring legacy PDF path outside the project: %s", candidate)
            continue
        if not path.is_file():
            continue
        data = path.read_bytes()
        validation = validate_pdf_bytes(data)
        if not validation.is_valid_pdf:
            logger.warning(
                "Ignoring invalid legacy PDF for report %s at %s (%s)",
                getattr(report, "id", None), candidate, validation.validation_status,
            )
            continue
        return ResolvedReportPDF(
            raw_bytes=data,
            raw_sha256=validation.raw_sha256,
            storage_key=candidate,
            source="legacy",
        )
    return None


def resolve_report_pdf(
    report: Any,
    *,
    session: Any | None = None,
    project_root: str | Path = PROJECT_ROOT,
) -> ResolvedReportPDF | None:
    """Return the report's source PDF bytes, ledger first.

    Raises ``AssetIntegrityError`` when the report has an active asset whose file
    is missing or altered. Returns ``None`` when no source can be found.
    """

    root = Path(project_root).resolve()
    link = active_primary_link(report, session)
    if link is not None:
        return _read_asset(link, root)
    return _read_legacy(report, root)
