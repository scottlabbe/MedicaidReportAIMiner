"""Deterministic jurisdiction backfill planning and application helpers."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from typing import Any

from .authority import SourceJurisdictionResolution, resolve_source_jurisdiction
from .constants import (
    CANONICAL_JURISDICTION_CODES,
    JURISDICTION_NAMES,
    MULTI_STATE_SIGNALS,
)


BACKFILL_SCHEMA_VERSION = "jurisdiction-backfill/1"
BULK_RULE_ID = "legacy-non-us-primary-subject-v1"
SOURCE_FALLBACK_RULE_ID = "legacy-non-us-source-v1"


def report_fingerprint(row: dict[str, Any]) -> str:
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
    }
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def has_multi_state_signal(row: dict[str, Any]) -> bool:
    content = " ".join(
        str(row.get(field) or "")
        for field in ("report_title", "audit_scope", "objectives")
    ).casefold()
    return any(signal in content for signal in MULTI_STATE_SIGNALS)


def named_subject_codes(row: dict[str, Any]) -> list[str]:
    content = " ".join(
        str(row.get(field) or "")
        for field in ("report_title", "audit_scope", "objectives")
    )
    codes: list[str] = []
    for code, name in JURISDICTION_NAMES.items():
        if code == "US":
            continue
        if re.search(rf"(?<![A-Za-z]){re.escape(name)}(?![A-Za-z])", content, re.I):
            codes.append(code)
    return sorted(set(codes))


def _source_resolution_for_backfill(
    row: dict[str, Any], legacy_code: str
) -> SourceJurisdictionResolution:
    resolved = resolve_source_jurisdiction(
        row.get("audit_organization"),
        row.get("original_report_source_url"),
    )
    if resolved.code or legacy_code == "US":
        return resolved
    if (
        legacy_code in CANONICAL_JURISDICTION_CODES
        and legacy_code != "US"
        and (row.get("audit_organization") or "").strip().casefold() != "unknown"
    ):
        return SourceJurisdictionResolution(
            code=legacy_code,
            method="approved_legacy_state_policy",
            evidence=(
                f"Legacy state {legacy_code}; publisher: "
                f"{row.get('audit_organization') or 'Unknown'}"
            ),
            reviewed=True,
            rule_id=SOURCE_FALLBACK_RULE_ID,
        )
    return resolved


def _subject_evidence(row: dict[str, Any], code: str) -> tuple[str, str]:
    state_name = JURISDICTION_NAMES[code]
    title = str(row.get("report_title") or "")
    scope = str(row.get("audit_scope") or "")
    objectives = str(row.get("objectives") or "")
    if re.search(rf"(?<![A-Za-z]){re.escape(state_name)}(?![A-Za-z])", title, re.I):
        return "report_title", title
    if re.search(rf"(?<![A-Za-z]){re.escape(state_name)}(?![A-Za-z])", scope, re.I):
        return "audit_scope", scope
    if re.search(
        rf"(?<![A-Za-z]){re.escape(state_name)}(?![A-Za-z])",
        objectives,
        re.I,
    ):
        return "audit_objective", objectives
    return (
        "source_metadata",
        f"Legacy jurisdiction {code}; publisher: {row.get('audit_organization') or 'Unknown'}",
    )


def build_backfill_candidate(row: dict[str, Any]) -> dict[str, Any]:
    legacy_code = str(row.get("state") or "").strip().upper()
    source = _source_resolution_for_backfill(row, legacy_code)
    base = {
        "reportId": row["id"],
        "reportSourceUid": str(row["source_uid"]),
        "visible": not bool(row.get("hidden"))
        and (row.get("lifecycle_status") or "active") == "active",
        "legacyState": legacy_code or None,
        "reportTitle": row.get("report_title"),
        "auditOrganization": row.get("audit_organization"),
        "fingerprint": report_fingerprint(row),
        "sourceJurisdiction": {
            "code": source.code,
            "method": source.method,
            "evidence": source.evidence,
            "reviewedByRule": source.reviewed,
            "ruleId": source.rule_id,
        },
        "scopeType": "unknown",
        "subjects": [],
        "detectedSubjectCodes": [],
        "reviewStatus": "pending_manual_review",
        "disposition": "exception",
        "exceptionReasons": [],
    }

    if legacy_code not in CANONICAL_JURISDICTION_CODES:
        base["exceptionReasons"].append("missing_or_noncanonical_legacy_state")
        if not source.code:
            base["exceptionReasons"].append("unresolved_source_jurisdiction")
        return base

    if legacy_code != "US":
        # The approved state-audit policy trusts a valid legacy state when the
        # publishing authority is also state-level. Federal-source reports with
        # multi-state signals still require an authoritative state list.
        if has_multi_state_signal(row) and source.code == "US":
            base["scopeType"] = "multi_jurisdiction"
            base["detectedSubjectCodes"] = named_subject_codes(row)
            base["exceptionReasons"].append("multi_state_signal")
            return base

        evidence_source, evidence_snapshot = _subject_evidence(row, legacy_code)
        base["scopeType"] = "single_jurisdiction"
        base["subjects"] = [
            {
                "code": legacy_code,
                "relationship": "primary_subject",
                "evidenceSource": evidence_source,
                "evidenceSnapshot": evidence_snapshot,
                "reviewStatus": "provisional",
            }
        ]
        if not source.code:
            base["exceptionReasons"].append("unresolved_source_jurisdiction")
            return base
        base["disposition"] = "bulk_rule_candidate"
        base["reviewStatus"] = "pending_bulk_rule_approval"
        return base

    named_codes = named_subject_codes(row)
    if has_multi_state_signal(row) or len(named_codes) > 1:
        base["scopeType"] = "multi_jurisdiction"
        base["detectedSubjectCodes"] = named_codes
        base["exceptionReasons"].append("multi_state_scope_requires_review")
    elif len(named_codes) == 1:
        code = named_codes[0]
        evidence_source, evidence_snapshot = _subject_evidence(row, code)
        base["scopeType"] = "single_jurisdiction"
        base["subjects"] = [
            {
                "code": code,
                "relationship": "primary_subject",
                "evidenceSource": evidence_source,
                "evidenceSnapshot": evidence_snapshot,
                "reviewStatus": "provisional",
            }
        ]
        base["exceptionReasons"].append("legacy_us_title_subject_requires_review")
    else:
        base["exceptionReasons"].append("legacy_us_scope_requires_review")
    if not source.code:
        base["exceptionReasons"].append("unresolved_source_jurisdiction")
    return base


def build_backfill_artifact(rows: list[dict[str, Any]]) -> dict[str, Any]:
    reports = [build_backfill_candidate(row) for row in rows]
    visible = [row for row in reports if row["visible"]]
    legacy_counts: dict[str, dict[str, int]] = {}
    authority_counts: dict[tuple[str, str], dict[str, int]] = {}
    for row, candidate in zip(rows, reports):
        state = candidate["legacyState"] or "(null)"
        authority = str(row.get("audit_organization") or "(null)")
        visible_key = "visible" if candidate["visible"] else "hiddenOrInactive"
        state_bucket = legacy_counts.setdefault(
            state, {"total": 0, "visible": 0, "hiddenOrInactive": 0}
        )
        state_bucket["total"] += 1
        state_bucket[visible_key] += 1
        authority_bucket = authority_counts.setdefault(
            (authority, state),
            {"total": 0, "visible": 0, "hiddenOrInactive": 0},
        )
        authority_bucket["total"] += 1
        authority_bucket[visible_key] += 1

    return {
        "schemaVersion": BACKFILL_SCHEMA_VERSION,
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "policy": {
            "bulkRuleId": BULK_RULE_ID,
            "description": (
                "Valid non-US legacy jurisdictions become reviewed primary subjects "
                "unless multi-state or other exception signals are present."
            ),
        },
        "summary": {
            "totalReports": len(reports),
            "visibleReports": len(visible),
            "bulkRuleCandidates": sum(
                row["disposition"] == "bulk_rule_candidate" for row in reports
            ),
            "visibleBulkRuleCandidates": sum(
                row["disposition"] == "bulk_rule_candidate" for row in visible
            ),
            "exceptions": sum(row["disposition"] == "exception" for row in reports),
            "visibleExceptions": sum(
                row["disposition"] == "exception" for row in visible
            ),
        },
        "reconciliation": {
            "byLegacyState": [
                {"legacyState": state, **counts}
                for state, counts in sorted(legacy_counts.items())
            ],
            "byAuthorityAndLegacyState": [
                {
                    "auditOrganization": authority,
                    "legacyState": state,
                    **counts,
                }
                for (authority, state), counts in sorted(authority_counts.items())
            ],
        },
        "reports": reports,
    }
