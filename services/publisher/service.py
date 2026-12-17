"""Apply trusted publisher registry matches to report objects."""

from __future__ import annotations

from datetime import datetime, timezone

from .registry import PublisherRegistry, load_publisher_registry


def stage_publisher_resolution(
    report,
    *,
    raw_name: str | None = None,
    source_url: str | None = None,
    registry: PublisherRegistry | None = None,
) -> bool:
    """Apply an exact registry alias without replacing a conflicting assignment."""
    registry = registry or load_publisher_registry()
    publisher_name = (raw_name or "").strip() or None
    if publisher_name:
        report.publisher_name_raw = publisher_name
    resolution = registry.resolve(
        publisher_name,
        source_url or getattr(report, "original_report_source_url", None),
    )
    if not resolution.resolved:
        return False

    current_key = getattr(report, "publisher_key", None)
    if current_key and current_key != resolution.publisher_key:
        return False

    report.publisher_key = resolution.publisher_key
    report.publisher_resolution_method = resolution.method
    report.publisher_rule_version = resolution.rule_version
    report.publisher_reviewed_at = datetime.now(timezone.utc)
    report.publisher_reviewed_by = f"rule:{resolution.rule_version}"
    return True


def review_publisher_assignment(
    report,
    *,
    publisher_key: str,
    reviewer_id: str,
    registry: PublisherRegistry | None = None,
) -> None:
    """Save one human publisher decision; all other metadata is automatic."""
    registry = registry or load_publisher_registry()
    publisher_key = publisher_key.strip()
    if publisher_key not in registry.by_key:
        raise ValueError("Select a canonical publisher")
    reviewer_id = reviewer_id.strip()
    if not reviewer_id:
        raise ValueError("Reviewer identity is required")

    report.publisher_key = publisher_key
    report.publisher_resolution_method = "manual_review"
    report.publisher_rule_version = registry.version
    report.publisher_reviewed_at = datetime.now(timezone.utc)
    report.publisher_reviewed_by = reviewer_id
