"""Safe SQL execution wrapper for v4."""
from __future__ import annotations

import time
from typing import Any

from sqlalchemy import text


def execute_readonly_sql(
    db_session,
    *,
    sql: str,
    params: dict[str, Any] | None,
    statement_timeout_ms: int,
    sample_size: int = 20,
) -> dict[str, Any]:
    started = time.perf_counter()
    bound = params or {}
    try:
        db_session.execute(text(f"SET LOCAL statement_timeout = {int(statement_timeout_ms)}"))
        result = db_session.execute(text(sql), bound)
        rows = [dict(row._mapping) for row in result]
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        return {
            "row_count": len(rows),
            "sample_rows": rows[:sample_size],
            "duration_ms": elapsed_ms,
            "error": None,
        }
    except Exception as exc:
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        return {
            "row_count": 0,
            "sample_rows": [],
            "duration_ms": elapsed_ms,
            "error": str(exc),
        }
