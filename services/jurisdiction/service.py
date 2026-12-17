"""Persistence and review transitions for report jurisdiction data."""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone
from typing import Any

from .authority import resolve_source_jurisdiction
from .constants import CANONICAL_JURISDICTION_CODES
from .schemas import JurisdictionExtractionFields, SubjectJurisdictionData
from .validation import AssignmentState, validate_public_jurisdiction_state


ASSIGNMENT_NAMESPACE = uuid.UUID("0ba5f1fa-bf75-4ce5-a55c-bc83dcb3fe30")
JURISDICTION_CONTRACT_VERSION = "jurisdiction-v1"


def evidence_sha256(value: str) -> str:
    return hashlib.sha256(" ".join(value.split()).encode("utf-8")).hexdigest()


def stable_assignment_uid(
    report_source_uid: uuid.UUID,
    subject: SubjectJurisdictionData,
) -> uuid.UUID:
    identity = "|".join(
        (
            str(report_source_uid),
            subject.code,
            subject.relationship,
            subject.evidence_source,
            evidence_sha256(subject.evidence_snapshot),
        )
    )
    return uuid.uuid5(ASSIGNMENT_NAMESPACE, identity)


def _as_extraction(data: Any) -> JurisdictionExtractionFields:
    if isinstance(data, JurisdictionExtractionFields):
        return data
    if hasattr(data, "model_dump"):
        data = data.model_dump()
    return JurisdictionExtractionFields.model_validate(
        {
            "source_jurisdiction_code": data.get("source_jurisdiction_code"),
            "jurisdiction_scope_type": data.get("jurisdiction_scope_type", "unknown"),
            "subject_jurisdictions": data.get("subject_jurisdictions", []),
        }
    )


def _candidate_payload(extraction: JurisdictionExtractionFields) -> dict[str, Any]:
    return extraction.model_dump(mode="json")


def stage_extracted_jurisdictions(
    db_session,
    report,
    extraction_data: Any,
    *,
    source_url: str | None = None,
    source_content_sha256: str | None = None,
) -> None:
    """Stage model subjects provisionally while preserving reviewed data."""
    from models import ReportJurisdictionAssignment

    extraction = _as_extraction(extraction_data)
    resolution = resolve_source_jurisdiction(
        report.audit_organization,
        source_url or report.original_report_source_url,
        extraction.source_jurisdiction_code,
    )
    now = datetime.now(timezone.utc)

    if report.source_jurisdiction_review_status == "reviewed":
        if resolution.code and resolution.code != report.source_jurisdiction_code:
            report.source_jurisdiction_review_status = "needs_revalidation"
            report.source_jurisdiction_reviewed_at = None
            report.source_jurisdiction_reviewed_by = None
            report.jurisdiction_revalidation_payload = _candidate_payload(extraction)
    else:
        report.source_jurisdiction_code = resolution.code
        report.source_jurisdiction_method = resolution.method
        report.source_jurisdiction_evidence = resolution.evidence
        if resolution.reviewed:
            report.source_jurisdiction_review_status = "reviewed"
            report.source_jurisdiction_reviewed_at = now
            report.source_jurisdiction_reviewed_by = f"rule:{resolution.rule_id}"
        elif resolution.code:
            report.source_jurisdiction_review_status = "provisional"
            report.source_jurisdiction_reviewed_at = None
            report.source_jurisdiction_reviewed_by = None
        else:
            report.source_jurisdiction_review_status = "unresolved"
            report.source_jurisdiction_reviewed_at = None
            report.source_jurisdiction_reviewed_by = None

    active_rows = (
        db_session.query(ReportJurisdictionAssignment)
        .filter_by(report_id=report.id, retired_at=None)
        .all()
    )
    reviewed_rows = [row for row in active_rows if row.review_status == "reviewed"]
    reviewed_signature = {
        (row.jurisdiction_code, row.subject_relationship) for row in reviewed_rows
    }
    proposed_signature = {
        (item.code, item.relationship) for item in extraction.subject_jurisdictions
    }

    if reviewed_rows:
        if (
            extraction.jurisdiction_scope_type != report.jurisdiction_scope_type
            or proposed_signature != reviewed_signature
        ):
            report.jurisdiction_review_status = "needs_revalidation"
            report.jurisdiction_revalidation_payload = _candidate_payload(extraction)
    else:
        report.jurisdiction_scope_type = extraction.jurisdiction_scope_type
        report.jurisdiction_review_status = (
            "provisional" if extraction.subject_jurisdictions else "unresolved"
        )
        existing_by_code = {row.jurisdiction_code: row for row in active_rows}
        proposed_by_code = {
            item.code: (item, stable_assignment_uid(report.source_uid, item))
            for item in extraction.subject_jurisdictions
        }
        retired_any = False
        for code, existing in existing_by_code.items():
            proposed = proposed_by_code.get(code)
            unchanged = bool(
                proposed and existing.source_assignment_uid == proposed[1]
            )
            if existing.review_status != "reviewed" and not unchanged:
                existing.retired_at = now
                existing.retirement_reason = (
                    "Evidence changed during reprocessing"
                    if proposed
                    else "Superseded by a later ingestion proposal"
                )
                retired_any = True

        # Retire the complete changed set before inserting replacements. This is
        # required when a primary relationship moves between jurisdictions.
        if retired_any:
            db_session.flush()

        for subject in extraction.subject_jurisdictions:
            source_uid = stable_assignment_uid(report.source_uid, subject)
            existing = existing_by_code.get(subject.code)
            if existing and existing.source_assignment_uid == source_uid:
                continue
            historical = (
                db_session.query(ReportJurisdictionAssignment)
                .filter_by(source_assignment_uid=source_uid)
                .one_or_none()
            )
            if historical is not None:
                report.jurisdiction_review_status = "needs_revalidation"
                report.jurisdiction_revalidation_payload = _candidate_payload(extraction)
                continue
            db_session.add(
                ReportJurisdictionAssignment(
                    report_id=report.id,
                    jurisdiction_code=subject.code,
                    subject_relationship=subject.relationship,
                    evidence_source=subject.evidence_source,
                    evidence_snapshot=subject.evidence_snapshot,
                    evidence_sha256=evidence_sha256(subject.evidence_snapshot),
                    assignment_method="ingestion",
                    review_status="provisional",
                    source_assignment_uid=source_uid,
                    source_content_sha256=source_content_sha256,
                    rule_id="model-subject-proposal-v1",
                )
            )

    if report.jurisdiction_contract_version is not None:
        report.jurisdiction_contract_version = JURISDICTION_CONTRACT_VERSION


def review_report_jurisdictions(
    db_session,
    report,
    *,
    source_code: str,
    scope_type: str,
    subjects: list[SubjectJurisdictionData | dict[str, Any]],
    reviewer_id: str,
) -> None:
    """Atomically publish a human-reviewed source and subject assignment set."""
    source_code = source_code.strip().upper()
    if source_code not in CANONICAL_JURISDICTION_CODES:
        raise ValueError("Source jurisdiction is not canonical")
    trusted_source = resolve_source_jurisdiction(
        report.audit_organization,
        report.original_report_source_url,
    )
    if (
        trusted_source.reviewed
        and trusted_source.code
        and source_code != trusted_source.code
    ):
        raise ValueError(
            f"Source jurisdiction must be {trusted_source.code} for publisher "
            f"{report.audit_organization}"
        )
    reviewer_id = reviewer_id.strip()
    if not reviewer_id:
        raise ValueError("Reviewer identity is required")
    if scope_type == "unknown":
        raise ValueError(
            "Unknown jurisdiction scope cannot be approved for publication"
        )

    subject_models = [
        item if isinstance(item, SubjectJurisdictionData)
        else SubjectJurisdictionData.model_validate(item)
        for item in subjects
    ]
    subject_codes = [item.code for item in subject_models]
    duplicate_codes = sorted(
        {code for code in subject_codes if subject_codes.count(code) > 1}
    )
    if duplicate_codes:
        raise ValueError(
            "Each subject jurisdiction may be listed only once. Duplicate "
            f"code(s): {', '.join(duplicate_codes)}"
        )
    validation_errors = validate_public_jurisdiction_state(
        source_code=source_code,
        source_review_status="reviewed",
        scope_type=scope_type,
        assignments=[
            AssignmentState(
                code=item.code,
                relationship=item.relationship,
                review_status="reviewed",
            )
            for item in subject_models
        ],
    )
    if validation_errors:
        raise ValueError("; ".join(validation_errors))

    from models import ReportJurisdictionAssignment

    now = datetime.now(timezone.utc)
    active_rows = (
        db_session.query(ReportJurisdictionAssignment)
        .filter_by(report_id=report.id, retired_at=None)
        .all()
    )
    existing_by_code = {row.jurisdiction_code: row for row in active_rows}
    requested_by_code = {item.code: item for item in subject_models}
    unchanged_codes: set[str] = set()

    for row in active_rows:
        requested = requested_by_code.get(row.jurisdiction_code)
        same_content = bool(
            requested
            and row.subject_relationship == requested.relationship
            and row.evidence_source == requested.evidence_source
            and row.evidence_sha256 == evidence_sha256(requested.evidence_snapshot)
        )
        if same_content:
            unchanged_codes.add(row.jurisdiction_code)
        else:
            row.retired_at = now
            row.retirement_reason = f"Replaced by review from {reviewer_id}"
    db_session.flush()

    for subject in subject_models:
        existing = existing_by_code.get(subject.code)
        if subject.code in unchanged_codes:
            existing.review_status = "reviewed"
            existing.reviewed_at = now
            existing.reviewed_by = reviewer_id
            existing.rule_id = existing.rule_id or "manual-jurisdiction-review-v1"
            continue

        if existing and existing.retired_at is None:
            existing.retired_at = now
            existing.retirement_reason = f"Corrected by review from {reviewer_id}"
            db_session.flush()

        replacement = ReportJurisdictionAssignment(
            report_id=report.id,
            jurisdiction_code=subject.code,
            subject_relationship=subject.relationship,
            evidence_source=subject.evidence_source,
            evidence_snapshot=subject.evidence_snapshot,
            evidence_sha256=evidence_sha256(subject.evidence_snapshot),
            assignment_method="manual",
            review_status="reviewed",
            # Manual assignments do not claim an upstream identity. Their row
            # UUID plus retained replacement chain is the revision identity.
            source_assignment_uid=None,
            source_content_sha256=report.content_sha256,
            rule_id="manual-jurisdiction-review-v1",
            reviewed_at=now,
            reviewed_by=reviewer_id,
        )
        db_session.add(replacement)
        db_session.flush()
        if existing:
            existing.replaced_by_assignment_id = replacement.id

    report.source_jurisdiction_code = source_code
    report.source_jurisdiction_method = "manual_review"
    report.source_jurisdiction_evidence = (
        f"Reviewed source jurisdiction {source_code} by {reviewer_id}"
    )
    report.source_jurisdiction_review_status = "reviewed"
    report.source_jurisdiction_reviewed_at = now
    report.source_jurisdiction_reviewed_by = reviewer_id
    report.jurisdiction_scope_type = scope_type
    report.jurisdiction_review_status = "reviewed"
    report.jurisdiction_revalidation_payload = None
    report.jurisdiction_contract_version = JURISDICTION_CONTRACT_VERSION

    # reports.state is a frozen compatibility field. Jurisdiction review never
    # rewrites it, including on a later correction of an already-reviewed row.
