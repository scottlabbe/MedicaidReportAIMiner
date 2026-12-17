"""Generate or explicitly apply mechanical jurisdiction-review repairs."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sqlalchemy import text

from app import app, db
from models import Report
from services.jurisdiction.repair import (
    REPAIR_SCHEMA_VERSION,
    build_repair_artifact,
    repair_fingerprint,
)


CURRENT_REPORTS_SQL = text(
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
        reports.status,
        reports.source_jurisdiction_code,
        reports.source_jurisdiction_method,
        reports.source_jurisdiction_review_status,
        reports.jurisdiction_scope_type,
        reports.jurisdiction_review_status,
        COALESCE(string_agg(objectives.objective_text, ' ' ORDER BY objectives.id), '')
            AS objectives
    FROM reports
    LEFT JOIN objectives ON objectives.report_id = reports.id
    GROUP BY reports.id
    ORDER BY reports.id
    """
)

ACTIVE_ASSIGNMENTS_SQL = text(
    """
    SELECT id, report_id, jurisdiction_code, relationship, evidence_sha256,
           review_status
    FROM report_jurisdiction_assignments
    WHERE retired_at IS NULL
    ORDER BY report_id, jurisdiction_code, id
    """
)

COUNTS_SQL = text(
    """
    SELECT
        COUNT(*) AS total_reports,
        COUNT(*) FILTER (
            WHERE hidden = FALSE AND lifecycle_status = 'active'
        ) AS visible_reports,
        COUNT(*) FILTER (
            WHERE source_jurisdiction_review_status = 'reviewed'
        ) AS reviewed_source_reports,
        COUNT(*) FILTER (
            WHERE jurisdiction_review_status = 'reviewed'
        ) AS reviewed_scope_reports
    FROM reports
    """
)


def load_current_rows() -> list[dict]:
    return [
        dict(row)
        for row in db.session.execute(CURRENT_REPORTS_SQL).mappings().all()
    ]


def load_assignments_by_report() -> dict[int, list[dict]]:
    grouped: dict[int, list[dict]] = {}
    for row in db.session.execute(ACTIVE_ASSIGNMENTS_SQL).mappings():
        item = dict(row)
        grouped.setdefault(int(item["report_id"]), []).append(item)
    return grouped


def load_counts() -> dict[str, int]:
    row = db.session.execute(COUNTS_SQL).mappings().one()
    return {key: int(value or 0) for key, value in row.items()}


def generate(baseline_path: Path, output_path: Path) -> dict:
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    artifact = build_repair_artifact(
        baseline,
        load_current_rows(),
        load_assignments_by_report(),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(artifact, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return artifact


def _verified_actions(artifact: dict) -> list[dict]:
    if artifact.get("schemaVersion") != REPAIR_SCHEMA_VERSION:
        raise ValueError("Unsupported jurisdiction review repair artifact version")
    current = {int(row["id"]): row for row in load_current_rows()}
    assignments = load_assignments_by_report()
    actions = [
        item for item in artifact.get("reports", []) if item["mechanicalChanges"]
    ]
    for item in actions:
        report_id = int(item["reportId"])
        row = current.get(report_id)
        if row is None:
            raise ValueError(f"Report {report_id} no longer exists")
        if str(row["source_uid"]) != item["reportSourceUid"]:
            raise ValueError(f"Report {report_id} source UID changed")
        fingerprint = repair_fingerprint(
            row, assignments.get(report_id, [])
        )
        if fingerprint != item["currentFingerprint"]:
            raise ValueError(
                f"Report {report_id} changed after the repair dry run"
            )
    return actions


def apply_artifact(artifact: dict, *, approved_by: str) -> dict:
    approved_by = approved_by.strip()
    if not approved_by:
        raise ValueError("--approved-by is required")
    actions = _verified_actions(artifact)
    before = load_counts()
    now = datetime.now(timezone.utc)

    with db.session.begin_nested():
        for item in actions:
            report = db.session.get(
                Report, int(item["reportId"]), with_for_update=True
            )
            changes = item["mechanicalChanges"]

            if "legacyState" in changes:
                report.state = changes["legacyState"]["to"]

            if "publicationVisibility" in changes:
                target_visible = changes["publicationVisibility"]["to"]
                if target_visible:
                    report.hidden = False
                    report.lifecycle_status = "active"
                else:
                    # Preserve the existing non-public lifecycle classification;
                    # hidden alone restores the baseline public exclusion.
                    report.hidden = True

            if "sourceJurisdiction" in changes:
                source = changes["sourceJurisdiction"]
                report.source_jurisdiction_code = source["to"]
                report.source_jurisdiction_method = source["method"]
                report.source_jurisdiction_evidence = source["evidence"]
                report.source_jurisdiction_review_status = "reviewed"
                report.source_jurisdiction_reviewed_at = now
                report.source_jurisdiction_reviewed_by = approved_by

        db.session.flush()
    db.session.commit()
    return {
        "processed": len(actions),
        "before": before,
        "after": load_counts(),
        "semanticReReviewReportsNotApplied": artifact.get("summary", {}).get(
            "semanticReReviewReports", 0
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline",
        type=Path,
        default=Path("exports/jurisdiction-backfill.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("exports/jurisdiction-review-repair.json"),
    )
    parser.add_argument("--apply", type=Path, help="Apply a reviewed repair artifact")
    parser.add_argument("--approved-by", help="Reviewer identity for source repairs")
    parser.add_argument(
        "--approve-mechanical-repair",
        action="store_true",
        help="Explicitly approve visibility, legacy-state, and trusted-source repairs",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with app.app_context():
        if args.apply:
            if not args.approve_mechanical_repair:
                raise SystemExit("--apply requires --approve-mechanical-repair")
            artifact = json.loads(args.apply.read_text(encoding="utf-8"))
            print(json.dumps(apply_artifact(
                artifact, approved_by=args.approved_by or ""
            ), indent=2))
        else:
            artifact = generate(args.baseline, args.output)
            print(json.dumps(artifact["summary"], indent=2))
            print(f"Repair dry-run artifact: {args.output}")


if __name__ == "__main__":
    main()
