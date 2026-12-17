"""Build reviewable, deterministic publisher-normalization artifacts."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any

from .registry import PublisherRegistry


BACKFILL_SCHEMA_VERSION = "publisher-normalization/1"


def report_fingerprint(row: dict[str, Any]) -> str:
    payload = {
        "id": row.get("id"),
        "source_uid": str(row.get("source_uid")),
        "audit_organization": row.get("audit_organization"),
        "publisher_name_raw": row.get("publisher_name_raw"),
        "publisher_key": row.get("publisher_key"),
        "publisher_resolution_method": row.get("publisher_resolution_method"),
        "original_report_source_url": row.get("original_report_source_url"),
        "content_sha256": row.get("content_sha256"),
    }
    return hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()


def build_candidate(row: dict[str, Any], registry: PublisherRegistry) -> dict[str, Any]:
    publisher_name_raw = row.get("publisher_name_raw")
    raw_name = publisher_name_raw or row.get("audit_organization")
    resolution = registry.resolve(raw_name, row.get("original_report_source_url"))
    current_key = row.get("publisher_key")
    current_method = row.get("publisher_resolution_method")
    legacy_domain_conflict = bool(
        not publisher_name_raw
        and resolution.publisher_key
        and resolution.domain_candidates
        and resolution.publisher_key not in resolution.domain_candidates
    )
    visible = not bool(row.get("hidden")) and (
        row.get("lifecycle_status") or "active"
    ) == "active"
    ignored_incomplete = bool(
        not visible
        and not current_key
        and str(row.get("audit_organization") or "").strip().casefold() == "unknown"
    )

    if ignored_incomplete:
        disposition = "ignored_incomplete"
    elif current_key:
        disposition = (
            "already_normalized"
            if current_method == "manual_review"
            or resolution.publisher_key in (None, current_key)
            else "conflict"
        )
    elif legacy_domain_conflict:
        disposition = "exception"
    elif resolution.resolved:
        disposition = "exact_alias_candidate"
    else:
        disposition = "exception"

    exception_reasons: list[str] = []
    if disposition == "exception":
        if legacy_domain_conflict:
            exception_reasons.append("legacy_auditor_conflicts_with_source_domain")
        else:
            exception_reasons.append(
                "domain_candidate_requires_review"
                if resolution.domain_candidates
                else "unresolved_publisher"
            )
    elif disposition == "conflict":
        exception_reasons.append("existing_publisher_conflicts_with_registry")

    return {
        "reportId": row["id"],
        "reportSourceUid": str(row["source_uid"]),
        "visible": visible,
        "reportTitle": row.get("report_title"),
        "auditOrganization": row.get("audit_organization"),
        "publisherNameRaw": row.get("publisher_name_raw"),
        "currentPublisherKey": current_key,
        "currentResolutionMethod": current_method,
        "proposedPublisherKey": resolution.publisher_key,
        "proposedDisplayName": resolution.display_name,
        "resolutionMethod": resolution.method,
        "domainCandidates": list(resolution.domain_candidates),
        "disposition": disposition,
        "exceptionReasons": exception_reasons,
        "fingerprint": report_fingerprint(row),
    }


def build_backfill_artifact(
    rows: list[dict[str, Any]], registry: PublisherRegistry
) -> dict[str, Any]:
    reports = [build_candidate(row, registry) for row in rows]
    dispositions = {
        disposition: sum(row["disposition"] == disposition for row in reports)
        for disposition in (
            "exact_alias_candidate",
            "already_normalized",
            "conflict",
            "exception",
            "ignored_incomplete",
        )
    }
    publisher_counts: dict[str, int] = {}
    for row in reports:
        key = row.get("proposedPublisherKey")
        if key:
            publisher_counts[key] = publisher_counts.get(key, 0) + 1

    return {
        "schemaVersion": BACKFILL_SCHEMA_VERSION,
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "registryVersion": registry.version,
        "registryDigest": registry.digest,
        "summary": {
            "totalReports": len(reports),
            "visibleReports": sum(row["visible"] for row in reports),
            **dispositions,
        },
        "reconciliation": {
            "byProposedPublisher": [
                {"publisherKey": key, "total": count}
                for key, count in sorted(publisher_counts.items())
            ]
        },
        "reports": reports,
    }
