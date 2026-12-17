"""Validation of public jurisdiction invariants."""

from __future__ import annotations

from dataclasses import dataclass

from .constants import CANONICAL_JURISDICTION_CODES, PUBLIC_SUBJECT_RELATIONSHIPS


@dataclass(frozen=True)
class AssignmentState:
    code: str
    relationship: str
    review_status: str
    retired: bool = False


def validate_public_jurisdiction_state(
    *,
    source_code: str | None,
    source_review_status: str,
    scope_type: str,
    assignments: list[AssignmentState],
) -> list[str]:
    errors: list[str] = []
    if source_code not in CANONICAL_JURISDICTION_CODES:
        errors.append("source jurisdiction is not canonical")
    if source_review_status != "reviewed":
        errors.append("source jurisdiction is not reviewed")

    reviewed = [
        item
        for item in assignments
        if not item.retired and item.review_status == "reviewed"
    ]
    public_subjects = [
        item for item in reviewed if item.relationship in PUBLIC_SUBJECT_RELATIONSHIPS
    ]
    primary = [item for item in reviewed if item.relationship == "primary_subject"]
    if len(primary) > 1:
        errors.append("more than one active reviewed primary subject")
    if len({item.code for item in reviewed}) != len(reviewed):
        errors.append("duplicate active reviewed subject jurisdiction")

    if scope_type == "single_jurisdiction":
        if len(public_subjects) != 1 or len(primary) != 1:
            errors.append("single jurisdiction requires exactly one reviewed primary subject")
    elif scope_type == "multi_jurisdiction":
        if len(public_subjects) < 2:
            errors.append("multi jurisdiction requires at least two reviewed subjects")
    elif scope_type == "national" and public_subjects:
        errors.append("national scope may not publish state subject assignments")
    elif scope_type == "unknown":
        errors.append("unknown jurisdiction scope is not publication ready")
    elif scope_type not in {
        "single_jurisdiction", "multi_jurisdiction", "national"
    }:
        errors.append("invalid jurisdiction scope type")
    return errors
