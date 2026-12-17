"""Plan deterministic repairs for jurisdiction-review side effects."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any

from .authority import resolve_source_jurisdiction


REPAIR_SCHEMA_VERSION = "jurisdiction-review-repair/1"


def repair_fingerprint(
    row: dict[str, Any], assignments: list[dict[str, Any]]
) -> str:
    """Fingerprint every field a repair decision depends on."""
    payload = {
        "id": row.get("id"),
        "source_uid": str(row.get("source_uid")),
        "state": row.get("state"),
        "report_title": row.get("report_title"),
        "audit_organization": row.get("audit_organization"),
        "audit_scope": row.get("audit_scope"),
        "objectives": row.get("objectives") or "",
        "original_report_source_url": row.get("original_report_source_url"),
        "content_sha256": row.get("content_sha256"),
        "hidden": bool(row.get("hidden")),
        "lifecycle_status": row.get("lifecycle_status"),
        "status": row.get("status"),
        "source_jurisdiction_code": row.get("source_jurisdiction_code"),
        "source_jurisdiction_method": row.get("source_jurisdiction_method"),
        "source_jurisdiction_review_status": row.get(
            "source_jurisdiction_review_status"
        ),
        "jurisdiction_scope_type": row.get("jurisdiction_scope_type"),
        "jurisdiction_review_status": row.get("jurisdiction_review_status"),
        "assignments": sorted(
            [
                {
                    "id": str(item.get("id")),
                    "code": item.get("jurisdiction_code"),
                    "relationship": item.get("relationship"),
                    "evidence_sha256": item.get("evidence_sha256"),
                    "review_status": item.get("review_status"),
                }
                for item in assignments
            ],
            key=lambda item: (item["code"] or "", item["id"]),
        ),
    }
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _is_visible(row: dict[str, Any]) -> bool:
    return not bool(row.get("hidden")) and row.get("lifecycle_status") == "active"


def build_repair_artifact(
    baseline: dict[str, Any],
    current_rows: list[dict[str, Any]],
    assignments_by_report: dict[int, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Compare the pre-review baseline with current rows without mutating data."""
    baseline_by_id = {
        int(item["reportId"]): item for item in baseline.get("reports", [])
    }
    current_by_id = {int(item["id"]): item for item in current_rows}
    if set(baseline_by_id) != set(current_by_id):
        missing = sorted(set(baseline_by_id) - set(current_by_id))
        added = sorted(set(current_by_id) - set(baseline_by_id))
        raise ValueError(
            f"Baseline/current report IDs differ; missing={missing}, added={added}"
        )

    reports: list[dict[str, Any]] = []
    for report_id in sorted(current_by_id):
        row = current_by_id[report_id]
        before = baseline_by_id[report_id]
        current_visible = _is_visible(row)
        baseline_visible = bool(before.get("visible"))
        mechanical: dict[str, Any] = {}
        semantic_reasons: list[str] = []

        if row.get("state") != before.get("legacyState"):
            mechanical["legacyState"] = {
                "from": row.get("state"),
                "to": before.get("legacyState"),
            }

        if current_visible != baseline_visible:
            mechanical["publicationVisibility"] = {
                "from": current_visible,
                "to": baseline_visible,
            }

        trusted_source = resolve_source_jurisdiction(
            row.get("audit_organization"),
            row.get("original_report_source_url"),
        )
        if (
            trusted_source.reviewed
            and trusted_source.code
            and row.get("source_jurisdiction_code") != trusted_source.code
        ):
            mechanical["sourceJurisdiction"] = {
                "from": row.get("source_jurisdiction_code"),
                "to": trusted_source.code,
                "method": trusted_source.method,
                "evidence": trusted_source.evidence,
                "ruleId": trusted_source.rule_id,
            }

        if (
            before.get("scopeType") == "multi_jurisdiction"
            and row.get("jurisdiction_scope_type") != "multi_jurisdiction"
        ):
            semantic_reasons.append("bounded_multi_state_scope_recheck")
        if (
            not trusted_source.reviewed
            and before.get("sourceJurisdiction", {}).get("code") is None
        ):
            semantic_reasons.append("unresolved_source_recheck")
        if before.get("sourceJurisdiction", {}).get("code") is None:
            semantic_reasons.append("incomplete_legacy_record_recheck")

        if mechanical or semantic_reasons:
            assignments = assignments_by_report.get(report_id, [])
            semantic_context = None
            if semantic_reasons:
                semantic_context = {
                    "auditOrganization": row.get("audit_organization"),
                    "originalReportSourceUrl": row.get(
                        "original_report_source_url"
                    ),
                    "auditScope": row.get("audit_scope"),
                    "objectives": row.get("objectives") or "",
                    "current": {
                        "sourceJurisdictionCode": row.get(
                            "source_jurisdiction_code"
                        ),
                        "scopeType": row.get("jurisdiction_scope_type"),
                        "subjects": [
                            {
                                "code": item.get("jurisdiction_code"),
                                "relationship": item.get("relationship"),
                                "reviewStatus": item.get("review_status"),
                            }
                            for item in assignments
                        ],
                    },
                    "baselineCandidate": {
                        "sourceJurisdictionCode": before.get(
                            "sourceJurisdiction", {}
                        ).get("code"),
                        "scopeType": before.get("scopeType"),
                        "subjects": before.get("subjects", []),
                        "detectedSubjectCodes": before.get(
                            "detectedSubjectCodes", []
                        ),
                        "exceptionReasons": before.get(
                            "exceptionReasons", []
                        ),
                    },
                }
            reports.append(
                {
                    "reportId": report_id,
                    "reportSourceUid": str(row["source_uid"]),
                    "reportTitle": row.get("report_title"),
                    "currentFingerprint": repair_fingerprint(
                        row, assignments
                    ),
                    "mechanicalChanges": mechanical,
                    "semanticReviewReasons": semantic_reasons,
                    "semanticReviewContext": semantic_context,
                }
            )

    baseline_visible = sum(
        bool(item.get("visible")) for item in baseline_by_id.values()
    )
    current_visible = sum(_is_visible(row) for row in current_rows)
    return {
        "schemaVersion": REPAIR_SCHEMA_VERSION,
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "baselineSchemaVersion": baseline.get("schemaVersion"),
        "summary": {
            "totalReports": len(current_rows),
            "baselineVisibleReports": baseline_visible,
            "currentVisibleReports": current_visible,
            "expectedVisibleReportsAfterMechanicalRepair": baseline_visible,
            "reportsWithMechanicalChanges": sum(
                bool(item["mechanicalChanges"]) for item in reports
            ),
            "visibilityRepairs": sum(
                "publicationVisibility" in item["mechanicalChanges"]
                for item in reports
            ),
            "legacyStateRepairs": sum(
                "legacyState" in item["mechanicalChanges"] for item in reports
            ),
            "trustedSourceRepairs": sum(
                "sourceJurisdiction" in item["mechanicalChanges"]
                for item in reports
            ),
            "semanticReReviewReports": sum(
                bool(item["semanticReviewReasons"]) for item in reports
            ),
        },
        "reports": reports,
    }
