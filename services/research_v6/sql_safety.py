"""Read-only SQL validation for Research Agent v6."""
from __future__ import annotations

import re

FORBIDDEN_KEYWORDS = (
    "insert",
    "update",
    "delete",
    "drop",
    "alter",
    "create",
    "truncate",
    "grant",
    "revoke",
    "merge",
    "copy",
    "vacuum",
)
LIMIT_PATTERN = re.compile(r"\blimit\s+(\d+)\b", re.IGNORECASE)
NON_NUMERIC_LIMIT_PATTERN = re.compile(
    r"\blimit\s+(?!\d+\b)(:[a-zA-Z_][a-zA-Z0-9_]*|%\([a-zA-Z_][a-zA-Z0-9_]*\)s)",
    re.IGNORECASE,
)


def _strip_comments(sql: str) -> str:
    no_line_comments = re.sub(r"--[^\n]*", " ", sql)
    return re.sub(r"/\*.*?\*/", " ", no_line_comments, flags=re.DOTALL)


def validate_read_only_sql(
    *,
    sql: str,
    row_limit_default: int,
    row_limit_hard_max: int,
) -> tuple[bool, str | None, list[str]]:
    if not (sql or "").strip():
        return False, None, ["SQL is empty"]

    reasons: list[str] = []
    normalized = " ".join((sql or "").strip().split())
    if normalized.endswith(";"):
        normalized = normalized[:-1].strip()

    if ";" in normalized:
        reasons.append("Multiple statements are not allowed")

    commentless = _strip_comments(normalized).lower().strip()
    if not (commentless.startswith("select") or commentless.startswith("with")):
        reasons.append("Only SELECT/CTE statements are allowed")

    for keyword in FORBIDDEN_KEYWORDS:
        if re.search(rf"\b{keyword}\b", commentless):
            reasons.append(f"Forbidden SQL keyword detected: {keyword}")
            break

    if NON_NUMERIC_LIMIT_PATTERN.search(commentless):
        reasons.append("LIMIT must be numeric and is managed centrally")

    limit_matches = LIMIT_PATTERN.findall(commentless)
    if len(limit_matches) > 1:
        reasons.append("Multiple LIMIT clauses are not allowed")
    if not limit_matches:
        normalized = f"{normalized} LIMIT {int(row_limit_default)}"
    else:
        limit_value = int(limit_matches[0])
        if limit_value > int(row_limit_hard_max):
            reasons.append(f"LIMIT {limit_value} exceeds hard max {int(row_limit_hard_max)}")

    if reasons:
        return False, None, reasons
    return True, normalized, []
