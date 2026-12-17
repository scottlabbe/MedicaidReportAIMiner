"""Independent-session, read-only execution for research queries."""
from __future__ import annotations

import re
import time
from collections.abc import Callable
from typing import Any

from sqlalchemy import bindparam, text

from .types import QueryExecution, QuerySpec


_FORBIDDEN_SQL = re.compile(
    r"\b(insert|update|delete|merge|alter|drop|truncate|create|grant|revoke|copy|call|execute)\b",
    flags=re.IGNORECASE,
)


def validate_read_only_sql(sql: str) -> None:
    normalized = re.sub(r"/\*.*?\*/|--[^\n]*", " ", sql or "", flags=re.DOTALL).strip()
    if not normalized:
        raise ValueError("SQL is empty")
    if ";" in normalized.rstrip(";"):
        raise ValueError("Only one SQL statement is allowed")
    if not re.match(r"^(select|with)\b", normalized, flags=re.IGNORECASE):
        raise ValueError("Only SELECT or WITH queries are allowed")
    if _FORBIDDEN_SQL.search(normalized):
        raise ValueError("SQL contains a forbidden write or administration operation")


class ResearchRetriever:
    """Runs each query in a newly-created session and always closes it."""

    def __init__(self, session_factory: Callable[[], Any], *, statement_timeout_ms: int):
        self.session_factory = session_factory
        self.statement_timeout_ms = max(1, int(statement_timeout_ms))

    def execute(self, spec: QuerySpec) -> QueryExecution:
        started = time.perf_counter()
        try:
            validate_read_only_sql(spec.sql)
        except Exception as exc:
            return self._error_result(spec, started, exc)

        session = None
        try:
            session = self.session_factory()
            if session is None:
                raise RuntimeError("Research session factory returned no session")
            session.execute(text("SET TRANSACTION READ ONLY"))
            session.execute(text(f"SET LOCAL statement_timeout = {self.statement_timeout_ms}"))
            statement = text(spec.sql)
            for name in spec.expanding_params:
                statement = statement.bindparams(bindparam(name, expanding=True))
            result = session.execute(statement, spec.params)
            rows = [dict(row) for row in result.mappings().all()]
            self._rollback(session)
            return QueryExecution(
                query_id=spec.query_id,
                family=spec.family,
                ok=True,
                rows=rows,
                row_count=len(rows),
                duration_ms=int((time.perf_counter() - started) * 1000),
            )
        except Exception as exc:
            if session is not None:
                self._rollback(session)
            return self._error_result(spec, started, exc)
        finally:
            if session is not None:
                close = getattr(session, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        pass

    @staticmethod
    def _rollback(session: Any) -> None:
        rollback = getattr(session, "rollback", None)
        if callable(rollback):
            try:
                rollback()
            except Exception:
                pass

    @staticmethod
    def _error_result(spec: QuerySpec, started: float, exc: Exception) -> QueryExecution:
        return QueryExecution(
            query_id=spec.query_id,
            family=spec.family,
            ok=False,
            rows=[],
            row_count=0,
            duration_ms=int((time.perf_counter() - started) * 1000),
            error=str(exc),
        )
