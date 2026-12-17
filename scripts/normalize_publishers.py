"""Generate or explicitly apply canonical publisher normalization."""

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
from models import Publisher, PublisherAlias, Report
from services.publisher.backfill import (
    BACKFILL_SCHEMA_VERSION,
    build_backfill_artifact,
    report_fingerprint,
)
from services.publisher.registry import (
    PublisherRegistry,
    load_publisher_registry,
    normalize_publisher_name,
)


INVENTORY_SQL = text(
    """
    SELECT
        id,
        source_uid,
        report_title,
        audit_organization,
        publisher_name_raw,
        publisher_key,
        publisher_resolution_method,
        original_report_source_url,
        content_sha256,
        hidden,
        lifecycle_status
    FROM reports
    ORDER BY id
    """
)

COUNTS_SQL = text(
    """
    SELECT
        COUNT(*) AS total_reports,
        COUNT(*) FILTER (WHERE publisher_key IS NOT NULL) AS normalized_reports,
        COUNT(DISTINCT publisher_key) FILTER (
            WHERE publisher_key IS NOT NULL
        ) AS canonical_publishers,
        COUNT(*) FILTER (
            WHERE publisher_key IS NULL
              AND COALESCE(hidden, FALSE) = FALSE
              AND COALESCE(lifecycle_status, 'active') = 'active'
        ) AS active_unresolved_reports
    FROM reports
    """
)


def load_inventory_rows() -> list[dict]:
    return [dict(row) for row in db.session.execute(INVENTORY_SQL).mappings().all()]


def load_counts() -> dict[str, int]:
    row = db.session.execute(COUNTS_SQL).mappings().one()
    return {key: int(value or 0) for key, value in row.items()}


def generate(output_path: Path, registry: PublisherRegistry) -> dict:
    artifact = build_backfill_artifact(load_inventory_rows(), registry)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(artifact, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return artifact


def _verify_artifact(
    artifact: dict,
    current_rows: list[dict],
    registry: PublisherRegistry,
) -> dict[int, dict]:
    if artifact.get("schemaVersion") != BACKFILL_SCHEMA_VERSION:
        raise ValueError("Unsupported publisher normalization artifact version")
    if artifact.get("registryVersion") != registry.version:
        raise ValueError("Publisher registry version changed after dry run")
    if artifact.get("registryDigest") != registry.digest:
        raise ValueError("Publisher registry contents changed after dry run")

    current = {row["id"]: row for row in current_rows}
    candidates = {
        row["reportId"]: row
        for row in artifact.get("reports", [])
        if row.get("disposition") == "exact_alias_candidate"
    }
    for report_id, candidate in candidates.items():
        live = current.get(report_id)
        if not live:
            raise ValueError(f"Report {report_id} no longer exists")
        if str(live["source_uid"]) != candidate["reportSourceUid"]:
            raise ValueError(f"Report {report_id} source UID changed")
        if report_fingerprint(live) != candidate["fingerprint"]:
            raise ValueError(f"Report {report_id} changed after dry run")
        proposed_key = candidate.get("proposedPublisherKey")
        if proposed_key not in registry.by_key:
            raise ValueError(
                f"Report {report_id} references unknown publisher {proposed_key}"
            )
    return candidates


def sync_registry(registry: PublisherRegistry) -> None:
    for definition in registry.publishers:
        publisher = db.session.get(Publisher, definition.key)
        if publisher is None:
            publisher = Publisher(key=definition.key)
            db.session.add(publisher)
        publisher.display_name = definition.display_name
        publisher.jurisdiction_code = definition.jurisdiction_code
        publisher.active = True

        for alias in definition.aliases:
            normalized = normalize_publisher_name(alias)
            alias_row = db.session.get(PublisherAlias, normalized)
            if alias_row is None:
                alias_row = PublisherAlias(normalized_alias=normalized)
                db.session.add(alias_row)
            elif alias_row.publisher_key != definition.key:
                raise ValueError(
                    f"Alias {alias!r} is already assigned to "
                    f"{alias_row.publisher_key}"
                )
            alias_row.raw_alias = alias
            alias_row.publisher_key = definition.key
    db.session.flush()


def apply_artifact(
    artifact: dict,
    *,
    approved_by: str,
    registry: PublisherRegistry,
) -> dict:
    approved_by = approved_by.strip()
    if not approved_by:
        raise ValueError("--approved-by is required")
    candidates = _verify_artifact(artifact, load_inventory_rows(), registry)
    before = load_counts()
    now = datetime.now(timezone.utc)
    assigned = 0
    reused = 0

    with db.session.begin_nested():
        sync_registry(registry)
        for report_id, candidate in sorted(candidates.items()):
            report = db.session.get(Report, report_id, with_for_update=True)
            if report is None:
                raise ValueError(f"Report {report_id} disappeared during apply")
            proposed_key = candidate["proposedPublisherKey"]
            if report.publisher_key is None:
                report.publisher_key = proposed_key
                assigned += 1
            elif report.publisher_key == proposed_key:
                reused += 1
            else:
                raise ValueError(
                    f"Report {report_id} already has publisher "
                    f"{report.publisher_key}"
                )
            report.publisher_name_raw = (
                candidate.get("publisherNameRaw")
                or candidate.get("auditOrganization")
            )
            report.publisher_resolution_method = "registry_alias"
            report.publisher_rule_version = registry.version
            report.publisher_reviewed_at = now
            report.publisher_reviewed_by = approved_by
        db.session.flush()
    db.session.commit()
    return {
        "assigned": assigned,
        "reused": reused,
        "processed": len(candidates),
        "before": before,
        "after": load_counts(),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("exports/publisher-normalization.json"),
        help="Dry-run artifact path",
    )
    parser.add_argument("--apply", type=Path, help="Apply a reviewed artifact")
    parser.add_argument("--approved-by", help="Reviewer identity recorded on reports")
    parser.add_argument(
        "--approve-exact-aliases",
        action="store_true",
        help="Explicitly approve all exact registry-alias candidates",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    registry = load_publisher_registry()
    with app.app_context():
        if args.apply:
            if not args.approve_exact_aliases:
                raise SystemExit("--apply requires --approve-exact-aliases")
            artifact = json.loads(args.apply.read_text(encoding="utf-8"))
            result = apply_artifact(
                artifact,
                approved_by=args.approved_by or "",
                registry=registry,
            )
            print(json.dumps(result, indent=2))
        else:
            artifact = generate(args.output, registry)
            print(json.dumps(artifact["summary"], indent=2))
            print(f"Dry-run artifact: {args.output}")


if __name__ == "__main__":
    main()
