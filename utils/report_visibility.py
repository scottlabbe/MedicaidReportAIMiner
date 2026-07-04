"""Shared visibility rules for report filtering and exclusion semantics."""
from sqlalchemy import and_

LIFECYCLE_ACTIVE = "active"
LIFECYCLE_QUARANTINED = "quarantined"
LIFECYCLE_EXCLUDED = "excluded"


def active_report_filter(model):
    """Reports that should participate in analysis and user-facing visuals."""
    return and_(
        model.hidden.is_(False),
        model.lifecycle_status == LIFECYCLE_ACTIVE,
    )


def non_excluded_report_filter(model):
    """Reports that are not explicitly excluded from analysis."""
    return model.lifecycle_status != LIFECYCLE_EXCLUDED


def active_report_sql(alias: str = "r") -> str:
    """SQL snippet for active analysis-ready report filtering."""
    return f"{alias}.hidden = false AND {alias}.lifecycle_status = '{LIFECYCLE_ACTIVE}'"

