"""Read-only PostgreSQL query tool for v6."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sqlalchemy import text

from ..sql_safety import validate_read_only_sql


@dataclass
class QueryToolResult:
    ok: bool
    sql: str
    row_count: int
    rows: list[dict[str, Any]]
    duration_ms: int
    truncated: bool
    error: str | None

    def to_markdown_table(self) -> str:
        if not self.rows:
            return "_No rows returned._"
        headers = list(self.rows[0].keys())
        table = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
        for row in self.rows:
            table.append("| " + " | ".join(_cell(row.get(col)) for col in headers) + " |")
        return "\n".join(table)


def _cell(value: Any) -> str:
    if value is None:
        return ""
    text_value = str(value).replace("\n", " ").strip()
    return text_value[:200]


def execute_query(
    db_session,
    *,
    sql: str,
    row_limit_default: int,
    row_limit_hard_max: int,
    statement_timeout_ms: int,
    params: dict[str, Any] | None = None,
) -> QueryToolResult:
    approved, normalized_sql, reasons = validate_read_only_sql(
        sql=sql,
        row_limit_default=row_limit_default,
        row_limit_hard_max=row_limit_hard_max,
    )
    if not approved or not normalized_sql:
        return QueryToolResult(
            ok=False,
            sql=sql,
            row_count=0,
            rows=[],
            duration_ms=0,
            truncated=False,
            error="; ".join(reasons) if reasons else "SQL validation failed.",
        )

    import time

    def _safe_rollback() -> None:
        rollback = getattr(db_session, "rollback", None)
        if callable(rollback):
            try:
                rollback()
            except Exception:
                # Best effort only: preserve the original query error in result.error.
                pass

    def _execute_sql():
        begin_nested = getattr(db_session, "begin_nested", None)
        if callable(begin_nested):
            with begin_nested():
                db_session.execute(text(f"SET LOCAL statement_timeout = {int(statement_timeout_ms)}"))
                return db_session.execute(text(normalized_sql), params or {})
        db_session.execute(text(f"SET LOCAL statement_timeout = {int(statement_timeout_ms)}"))
        return db_session.execute(text(normalized_sql), params or {})

    started = time.perf_counter()
    try:
        result = _execute_sql()
        if hasattr(result, "mappings"):
            rows = [dict(row) for row in result.mappings().all()]
        else:
            rows = [dict(getattr(row, "_mapping", {})) for row in result]
        duration_ms = int((time.perf_counter() - started) * 1000)
        return QueryToolResult(
            ok=True,
            sql=normalized_sql,
            row_count=len(rows),
            rows=rows,
            duration_ms=duration_ms,
            truncated=len(rows) >= int(row_limit_default),
            error=None,
        )
    except Exception as exc:
        _safe_rollback()
        duration_ms = int((time.perf_counter() - started) * 1000)
        return QueryToolResult(
            ok=False,
            sql=normalized_sql,
            row_count=0,
            rows=[],
            duration_ms=duration_ms,
            truncated=False,
            error=str(exc),
        )
