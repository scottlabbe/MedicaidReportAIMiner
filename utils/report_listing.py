"""Parse and validate query parameters used by the reports listing page."""

from dataclasses import dataclass
from typing import Any, Mapping


DEFAULT_PER_PAGE = 25
MAX_PER_PAGE = 100

VISIBILITY_FILTERS = {"all", "visible", "hidden"}
LIFECYCLE_FILTERS = {
    "not_excluded",
    "active",
    "quarantined",
    "excluded",
    "all",
}
FEATURED_FILTERS = {"all", "featured", "not_featured"}
SORT_KEYS = {
    "report_title",
    "audit_organization",
    "state",
    "publication_date",
    "featured",
    "hidden",
    "lifecycle_status",
    "created_at",
}
SORT_ALIASES = {
    "title": "report_title",
    "organization": "audit_organization",
}


@dataclass(frozen=True)
class ReportListParams:
    """Normalized, safe parameters for the reports listing query."""

    search: str = ""
    page: int = 1
    per_page: int = DEFAULT_PER_PAGE
    visibility: str = "all"
    lifecycle: str = "not_excluded"
    featured: str = "all"
    sort_by: str = "created_at"
    sort_dir: str = "desc"


def _positive_int(value: Any, default: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed > 0 else default


def _is_true(value: Any) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def parse_report_list_params(args: Mapping[str, Any]) -> ReportListParams:
    """Normalize report-list query parameters and preserve legacy links."""
    page = _positive_int(args.get("page"), 1)
    per_page = min(
        _positive_int(args.get("per_page"), DEFAULT_PER_PAGE),
        MAX_PER_PAGE,
    )

    visibility = str(args.get("visibility") or "all").strip().lower()
    if visibility not in VISIBILITY_FILTERS:
        visibility = "all"

    lifecycle_arg = args.get("lifecycle")
    if lifecycle_arg is None:
        lifecycle = "all" if _is_true(args.get("show_hidden")) else "not_excluded"
    else:
        lifecycle = str(lifecycle_arg).strip().lower()
        if lifecycle not in LIFECYCLE_FILTERS:
            lifecycle = "not_excluded"

    featured_arg = args.get("featured")
    if featured_arg is None:
        featured = "featured" if _is_true(args.get("featured_only")) else "all"
    else:
        featured = str(featured_arg).strip().lower()
        if featured not in FEATURED_FILTERS:
            featured = "all"

    sort_by = args.get("sort_by")
    sort_dir = args.get("sort_dir")
    if not sort_by and args.get("sort"):
        try:
            sort_by, token_dir = str(args["sort"]).rsplit("_", 1)
            sort_dir = sort_dir or token_dir
        except ValueError:
            sort_by = None

    sort_by = str(sort_by or "created_at").strip().lower()
    sort_by = SORT_ALIASES.get(sort_by, sort_by)
    if sort_by not in SORT_KEYS:
        sort_by = "created_at"

    sort_dir = str(sort_dir or "desc").strip().lower()
    if sort_dir not in {"asc", "desc"}:
        sort_dir = "desc"

    return ReportListParams(
        search=str(args.get("search") or "").strip(),
        page=page,
        per_page=per_page,
        visibility=visibility,
        lifecycle=lifecycle,
        featured=featured,
        sort_by=sort_by,
        sort_dir=sort_dir,
    )
