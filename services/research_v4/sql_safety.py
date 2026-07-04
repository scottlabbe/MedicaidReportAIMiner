"""Read-only SQL validation and normalization for v4."""
from __future__ import annotations

import re
from typing import Any

from .schema_catalog import SchemaCatalog
from .types import SQLCheckResult

try:
    from sqlglot import exp, parse
except Exception:  # pragma: no cover - fallback path for missing dependency
    exp = None
    parse = None

FORBIDDEN_EXPRESSIONS = (
    "Insert",
    "Update",
    "Delete",
    "Drop",
    "Alter",
    "TruncateTable",
    "Create",
    "Grant",
    "Revoke",
    "Copy",
    "Command",
    "Merge",
)
LEGACY_TABLE_PATTERN = re.compile(r"\b(?:from|join)\s+([a-zA-Z_][a-zA-Z0-9_\.]*)", re.IGNORECASE)
LEGACY_LIMIT_PATTERN = re.compile(r"\blimit\s+(\d+)\b", re.IGNORECASE)
LEGACY_CTE_PATTERN = re.compile(r"\bwith\s+([a-zA-Z_][a-zA-Z0-9_]*)\s+as\b", re.IGNORECASE)
INVALID_STRING_AGG_DISTINCT_ORDER_PATTERN = re.compile(
    r"string_agg\s*\(\s*distinct\b.*?\border\s+by\b",
    re.IGNORECASE | re.DOTALL,
)


def _params_text(sql_params: dict[str, Any] | None) -> str:
    if not sql_params:
        return ""
    values: list[str] = []
    for value in sql_params.values():
        if isinstance(value, (list, tuple, set)):
            values.extend(str(item).lower() for item in value)
        else:
            values.append(str(value).lower())
    return " ".join(values)


def _validate_required_filters(
    *,
    normalized_sql: str,
    sql_params: dict[str, Any] | None,
    required_filters: dict[str, Any] | None,
) -> list[str]:
    if not required_filters:
        return []

    reasons: list[str] = []
    sql_lower = normalized_sql.lower()
    params_lower = _params_text(sql_params)
    combined = f"{sql_lower} {params_lower}"

    def _contains(value: str) -> bool:
        return str(value).lower() in combined

    for key in ("start_date", "end_date", "source_type"):
        val = required_filters.get(key)
        if val and not _contains(str(val)):
            reasons.append(f"Required filter '{key}' is not represented in SQL or SQL params")

    states = required_filters.get("states") or []
    for state in states:
        if not _contains(state):
            reasons.append(f"Required state filter '{state}' is not represented in SQL or SQL params")

    keywords = required_filters.get("keywords") or []
    for keyword in keywords:
        if not _contains(keyword):
            reasons.append(f"Required keyword filter '{keyword}' is not represented in SQL or SQL params")

    return reasons


def _legacy_validate_and_normalize_sql(
    *,
    sql: str,
    catalog: SchemaCatalog,
    row_limit_default: int,
    row_limit_hard_max: int,
    required_filters: dict[str, Any] | None = None,
    sql_params: dict[str, Any] | None = None,
) -> SQLCheckResult:
    reasons: list[str] = []
    normalized = " ".join((sql or "").strip().split())
    if normalized.endswith(";"):
        normalized = normalized[:-1].strip()

    if ";" in normalized:
        reasons.append("Multiple statements are not allowed")

    prefix = normalized.lower()
    if not (prefix.startswith("select") or prefix.startswith("with")):
        reasons.append("Only SELECT/CTE statements are allowed")

    for keyword in ("insert", "update", "delete", "drop", "alter", "truncate", "create", "merge"):
        if re.search(rf"\b{keyword}\b", prefix):
            reasons.append(f"Forbidden SQL keyword detected: {keyword}")
            break

    cte_names = {match.group(1).lower() for match in LEGACY_CTE_PATTERN.finditer(normalized)}
    inferred_tables: set[str] = set()
    for match in LEGACY_TABLE_PATTERN.finditer(normalized):
        table = match.group(1).split(".")[-1].strip('"').lower()
        if table in cte_names:
            continue
        inferred_tables.add(table)

    for table in sorted(inferred_tables):
        if not catalog.has_table(table):
            reasons.append(f"Unknown table referenced: {table}")

    limit_match = LEGACY_LIMIT_PATTERN.search(normalized)
    if not limit_match:
        normalized = f"{normalized} LIMIT {row_limit_default}"
    else:
        if int(limit_match.group(1)) > row_limit_hard_max:
            reasons.append(f"LIMIT {limit_match.group(1)} exceeds hard max {row_limit_hard_max}")

    reasons.extend(
        _validate_required_filters(
            normalized_sql=normalized,
            sql_params=sql_params,
            required_filters=required_filters,
        )
    )
    reasons.extend(_validate_postgres_antipatterns(normalized))

    return SQLCheckResult(
        approved=len(reasons) == 0,
        normalized_sql=normalized if len(reasons) == 0 else None,
        reasons=reasons,
        inferred_tables=sorted(inferred_tables),
    )


def _ensure_read_only_query(expr_root) -> list[str]:
    reasons: list[str] = []
    if exp is None:
        return ["sqlglot dependency is required for AST SQL validation"]

    if not isinstance(expr_root, exp.Query):
        reasons.append("Only SELECT/CTE query expressions are allowed")

    forbidden_classes = tuple(
        getattr(exp, class_name)
        for class_name in FORBIDDEN_EXPRESSIONS
        if hasattr(exp, class_name)
    )
    for node in expr_root.walk():
        if forbidden_classes and isinstance(node, forbidden_classes):
            reasons.append(f"Forbidden SQL operation detected: {node.__class__.__name__.lower()}")
            break

    return reasons


def _infer_table_references(expr_root) -> tuple[list[str], list[str]]:
    cte_names: set[str] = set()
    inferred_tables: set[str] = set()
    unknown_objects: list[str] = []

    for cte in expr_root.find_all(exp.CTE):
        alias_name = (cte.alias_or_name or "").strip('"').lower()
        if alias_name:
            cte_names.add(alias_name)

    for table in expr_root.find_all(exp.Table):
        table_name = (table.name or "").strip('"').lower()
        if not table_name:
            continue
        if table_name in cte_names:
            continue
        inferred_tables.add(table_name)

    return sorted(inferred_tables), sorted(cte_names)


def _apply_limit(expr_root, row_limit_default: int, row_limit_hard_max: int) -> tuple[Any, list[str]]:
    reasons: list[str] = []
    limit_expr = expr_root.args.get("limit")
    if limit_expr is None:
        expr_root = expr_root.limit(row_limit_default)
        return expr_root, reasons

    value_expr = limit_expr.expression if hasattr(limit_expr, "expression") else None
    if value_expr is None or not isinstance(value_expr, exp.Literal) or not value_expr.is_int:
        reasons.append("LIMIT must be an integer literal")
        return expr_root, reasons

    requested = int(value_expr.this)
    if requested > row_limit_hard_max:
        reasons.append(f"LIMIT {requested} exceeds hard max {row_limit_hard_max}")

    return expr_root, reasons


def _validate_postgres_antipatterns(normalized_sql: str) -> list[str]:
    reasons: list[str] = []
    if INVALID_STRING_AGG_DISTINCT_ORDER_PATTERN.search(normalized_sql or ""):
        reasons.append(
            "PostgreSQL anti-pattern detected: STRING_AGG(DISTINCT ...) cannot include ORDER BY inside the aggregate; "
            "deduplicate or sort in a subquery first."
        )
    return reasons


def validate_and_normalize_sql(
    *,
    sql: str,
    catalog: SchemaCatalog,
    row_limit_default: int,
    row_limit_hard_max: int,
    required_filters: dict[str, Any] | None = None,
    sql_params: dict[str, Any] | None = None,
) -> SQLCheckResult:
    if not (sql or "").strip():
        return SQLCheckResult(approved=False, reasons=["SQL is empty"])

    reasons: list[str] = []
    if parse is None or exp is None:
        return _legacy_validate_and_normalize_sql(
            sql=sql,
            catalog=catalog,
            row_limit_default=row_limit_default,
            row_limit_hard_max=row_limit_hard_max,
            required_filters=required_filters,
            sql_params=sql_params,
        )

    try:
        statements = parse(sql, read="postgres")
    except Exception as exc:
        return SQLCheckResult(approved=False, reasons=[f"SQL parse error: {exc}"], inferred_tables=[])

    if len(statements) != 1:
        return SQLCheckResult(approved=False, reasons=["Multiple statements are not allowed"], inferred_tables=[])

    root = statements[0]
    reasons.extend(_ensure_read_only_query(root))

    inferred_tables, _cte_names = _infer_table_references(root)
    for table in inferred_tables:
        if not catalog.has_table(table):
            reasons.append(f"Unknown table referenced: {table}")

    root, limit_reasons = _apply_limit(
        root,
        row_limit_default=row_limit_default,
        row_limit_hard_max=row_limit_hard_max,
    )
    reasons.extend(limit_reasons)

    normalized_sql = root.sql(dialect="postgres")
    reasons.extend(_validate_postgres_antipatterns(normalized_sql))
    reasons.extend(
        _validate_required_filters(
            normalized_sql=normalized_sql,
            sql_params=sql_params,
            required_filters=required_filters,
        )
    )

    return SQLCheckResult(
        approved=len(reasons) == 0,
        normalized_sql=normalized_sql if len(reasons) == 0 else None,
        reasons=reasons,
        inferred_tables=inferred_tables,
    )
