"""Generate or explicitly apply the reviewed legacy non-US jurisdiction backfill."""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sqlalchemy import text

from app import app, db
from models import Report, ReportJurisdictionAssignment
from services.jurisdiction.backfill import (
    BACKFILL_SCHEMA_VERSION,
    BULK_RULE_ID,
    build_backfill_artifact,
    report_fingerprint,
)
from services.jurisdiction.schemas import SubjectJurisdictionData
from services.jurisdiction.service import (
    JURISDICTION_CONTRACT_VERSION,
    evidence_sha256,
    stable_assignment_uid,
)


INVENTORY_SQL = text(
    """
    SELECT
        reports.id,
        reports.source_uid,
        reports.state,
        reports.report_title,
        reports.audit_organization,
        reports.audit_scope,
        reports.original_report_source_url,
        reports.content_sha256,
        reports.hidden,
        reports.lifecycle_status,
        COALESCE(string_agg(objectives.objective_text, ' ' ORDER BY objectives.id), '')
            AS objectives
    FROM reports
    LEFT JOIN objectives ON objectives.report_id = reports.id
    GROUP BY reports.id
    ORDER BY reports.id
    """
)

APPLICATION_COUNTS_SQL = text(
    """
    SELECT
        COUNT(*) AS total_reports,
        COUNT(*) FILTER (
            WHERE COALESCE(hidden, FALSE) = FALSE
              AND COALESCE(lifecycle_status, 'active') = 'active'
        ) AS visible_reports,
        COUNT(*) FILTER (
            WHERE jurisdiction_contract_version = 'jurisdiction-v1'
        ) AS jurisdiction_contract_reports,
        COUNT(*) FILTER (
            WHERE source_jurisdiction_review_status = 'reviewed'
        ) AS reviewed_source_reports,
        COUNT(*) FILTER (
            WHERE jurisdiction_review_status = 'reviewed'
        ) AS reviewed_scope_reports,
        (
            SELECT COUNT(*)
            FROM report_jurisdiction_assignments
            WHERE review_status = 'reviewed' AND retired_at IS NULL
        ) AS active_reviewed_assignments
    FROM reports
    """
)


def load_inventory_rows() -> list[dict]:
    return [dict(row) for row in db.session.execute(INVENTORY_SQL).mappings().all()]


def generate(output_path: Path) -> dict:
    artifact = build_backfill_artifact(load_inventory_rows())
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(artifact, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return artifact


def load_application_counts() -> dict[str, int]:
    row = db.session.execute(APPLICATION_COUNTS_SQL).mappings().one()
    return {key: int(value or 0) for key, value in row.items()}


def _verify_artifact(artifact: dict, current_rows: list[dict]) -> dict[int, dict]:
    if artifact.get("schemaVersion") != BACKFILL_SCHEMA_VERSION:
        raise ValueError("Unsupported jurisdiction backfill artifact version")
    current = {row["id"]: row for row in current_rows}
    candidates = {
        row["reportId"]: row
        for row in artifact.get("reports", [])
        if row.get("disposition") == "bulk_rule_candidate"
    }
    for report_id, candidate in candidates.items():
        live = current.get(report_id)
        if not live:
            raise ValueError(f"Report {report_id} no longer exists")
        if str(live["source_uid"]) != candidate["reportSourceUid"]:
            raise ValueError(f"Report {report_id} source UID changed")
        if (live.get("state") or None) != candidate.get("legacyState"):
            raise ValueError(f"Report {report_id} legacy state changed")
        if report_fingerprint(live) != candidate["fingerprint"]:
            raise ValueError(f"Report {report_id} content changed after dry run")
    return candidates


def apply_artifact(artifact: dict, *, approved_by: str) -> dict:
    candidates = _verify_artifact(artifact, load_inventory_rows())
    approved_by = approved_by.strip()
    if not approved_by:
        raise ValueError("--approved-by is required")

    before = load_application_counts()
    now = datetime.now(timezone.utc)
    created = 0
    reused = 0
    with db.session.begin_nested():
        for report_id, candidate in sorted(candidates.items()):
            report = db.session.get(Report, report_id, with_for_update=True)
            if report is None:
                raise ValueError(f"Report {report_id} disappeared during apply")
            source = candidate["sourceJurisdiction"]
            subject_payload = candidate["subjects"][0]
            subject = SubjectJurisdictionData.model_validate(
                {
                    "code": subject_payload["code"],
                    "relationship": subject_payload["relationship"],
                    "evidence_source": subject_payload["evidenceSource"],
                    "evidence_snapshot": subject_payload["evidenceSnapshot"],
                }
            )
            assignment_uid = stable_assignment_uid(report.source_uid, subject)
            active_rows = (
                db.session.query(ReportJurisdictionAssignment)
                .filter_by(report_id=report.id, retired_at=None)
                .all()
            )
            active = next(
                (row for row in active_rows if row.jurisdiction_code == subject.code),
                None,
            )
            for other in active_rows:
                if other is active:
                    continue
                if other.review_status == "reviewed":
                    raise ValueError(
                        f"Report {report.id} has a conflicting reviewed assignment"
                    )
                other.retired_at = now
                other.retirement_reason = (
                    f"Superseded by approved backfill {BULK_RULE_ID}"
                )
            if len(active_rows) > (1 if active else 0):
                db.session.flush()

            if active:
                if (
                    active.source_assignment_uid == assignment_uid
                    and active.review_status == "reviewed"
                ):
                    reused += 1
                elif active.review_status == "provisional":
                    active.subject_relationship = subject.relationship
                    active.evidence_source = subject.evidence_source
                    active.evidence_snapshot = subject.evidence_snapshot
                    active.evidence_sha256 = evidence_sha256(subject.evidence_snapshot)
                    active.assignment_method = "backfill"
                    active.review_status = "reviewed"
                    active.source_assignment_uid = assignment_uid
                    active.source_content_sha256 = report.content_sha256
                    active.rule_id = BULK_RULE_ID
                    active.reviewed_at = now
                    active.reviewed_by = approved_by
                    reused += 1
                else:
                    raise ValueError(
                        f"Report {report.id} has a conflicting reviewed assignment"
                    )
            else:
                historical = (
                    db.session.query(ReportJurisdictionAssignment)
                    .filter_by(source_assignment_uid=assignment_uid)
                    .one_or_none()
                )
                if historical is not None:
                    raise ValueError(
                        f"Report {report.id} has a retired matching assignment; "
                        "manual revalidation is required"
                    )
                db.session.add(
                    ReportJurisdictionAssignment(
                        id=uuid.uuid4(),
                        report_id=report.id,
                        jurisdiction_code=subject.code,
                        subject_relationship=subject.relationship,
                        evidence_source=subject.evidence_source,
                        evidence_snapshot=subject.evidence_snapshot,
                        evidence_sha256=evidence_sha256(subject.evidence_snapshot),
                        assignment_method="backfill",
                        review_status="reviewed",
                        source_assignment_uid=assignment_uid,
                        source_content_sha256=report.content_sha256,
                        rule_id=BULK_RULE_ID,
                        reviewed_at=now,
                        reviewed_by=approved_by,
                    )
                )
                created += 1

            report.source_jurisdiction_code = source["code"]
            report.source_jurisdiction_method = source["method"]
            report.source_jurisdiction_evidence = source["evidence"]
            report.source_jurisdiction_review_status = "reviewed"
            report.source_jurisdiction_reviewed_at = now
            report.source_jurisdiction_reviewed_by = approved_by
            report.jurisdiction_scope_type = "single_jurisdiction"
            report.jurisdiction_review_status = "reviewed"
            report.jurisdiction_contract_version = JURISDICTION_CONTRACT_VERSION
            report.jurisdiction_revalidation_payload = None

        db.session.flush()
    db.session.commit()
    return {
        "created": created,
        "reused": reused,
        "processed": len(candidates),
        "before": before,
        "after": load_application_counts(),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("exports/jurisdiction-backfill.json"),
        help="Dry-run artifact path",
    )
    parser.add_argument("--apply", type=Path, help="Apply an existing reviewed artifact")
    parser.add_argument("--approved-by", help="Reviewer identity recorded on applied rows")
    parser.add_argument(
        "--approve-bulk-rule",
        action="store_true",
        help="Explicitly approve the artifact's legacy non-US bulk rule candidates",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with app.app_context():
        if args.apply:
            if not args.approve_bulk_rule:
                raise SystemExit("--apply requires --approve-bulk-rule")
            artifact = json.loads(args.apply.read_text(encoding="utf-8"))
            result = apply_artifact(artifact, approved_by=args.approved_by or "")
            print(json.dumps(result, indent=2))
        else:
            artifact = generate(args.output)
            print(json.dumps(artifact["summary"], indent=2))
            print(f"Dry-run artifact: {args.output}")


if __name__ == "__main__":
    main()
