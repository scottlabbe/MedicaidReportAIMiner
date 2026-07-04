"""SQL Agent implementation."""
from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from hashlib import sha1
from typing import Any, Callable

from ...config import ResearchV6Config
from ...tools import skill_loader
from ...tools.db import execute_query
from ...tools.topic_resolution import TopicResolution, resolve_topic
from ...types import CitationItem, SQLQueryAttempt

@dataclass
class SQLAgentResult:
    task_id: str
    results_markdown: str
    attempts: list[SQLQueryAttempt] = field(default_factory=list)
    citations: list[CitationItem] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class _SQLSelection:
    sql: str
    skill_name: str | None
    source: str
    evidence_kind: str
    note: str | None = None


class SQLAgent:
    def __init__(
        self,
        *,
        config: ResearchV6Config,
        system_prompt: str,
        session_factory: Callable[[], Any] | None,
    ):
        self.config = config
        self.system_prompt = system_prompt
        self.session_factory = session_factory
        self._skills = skill_loader.load_skill_queries(self.config.sql_skills_root)

    def dispatch_sql_task(self, task_id: str, task_description: str) -> SQLAgentResult:
        attempts: list[SQLQueryAttempt] = []
        limitations: list[str] = []
        citations: list[CitationItem] = []
        family = self._detect_query_family(task_description)
        matched_skill = skill_loader.match_skill_query_from_catalog(task_description, self._skills)
        if matched_skill and not self._skill_matches_family(matched_skill["name"], family):
            matched_skill = None
        topic = resolve_topic(task_description)
        for attempt_index in range(1, self.config.max_sql_retries + 2):
            selection = self._select_sql(task_description, attempt_index, matched_skill)
            if selection.note:
                limitations.append(selection.note)

            invalid_params = self._unsupported_bind_params(selection.sql)
            if invalid_params:
                error_message = f"Unsupported bind params in SQL: {', '.join(invalid_params)}"
                attempts.append(
                    SQLQueryAttempt(
                        query_id=f"Q-{uuid.uuid4().hex[:8]}",
                        task_id=task_id,
                        attempt_index=attempt_index,
                        skill_name=selection.skill_name,
                        sql=selection.sql,
                        status="error",
                        row_count=0,
                        duration_ms=0,
                        truncated=False,
                        error=error_message,
                        error_class="UnsupportedBindParams",
                        sql_fingerprint=self._sql_fingerprint(selection.sql),
                    )
                )
                limitations.append(f"Attempt {attempt_index} rejected before execution. {error_message}.")
                continue

            params = self._build_params_from_topic(topic, attempt_index)
            query_result = self._execute_with_fresh_session(selection.sql, params=params)
            attempt = SQLQueryAttempt(
                query_id=f"Q-{uuid.uuid4().hex[:8]}",
                task_id=task_id,
                attempt_index=attempt_index,
                skill_name=selection.skill_name,
                sql=query_result.sql,
                status="ok" if query_result.ok else "error",
                row_count=query_result.row_count,
                duration_ms=query_result.duration_ms,
                truncated=query_result.truncated,
                error=query_result.error,
                error_class=self._extract_error_class(query_result.error),
                sql_fingerprint=self._sql_fingerprint(query_result.sql),
            )
            attempts.append(attempt)

            if query_result.ok and query_result.row_count > 0:
                citations = self._extract_citations(task_id, query_result.rows)
                results_md = (
                    f"**Task:** {task_description}\n\n"
                    f"**Retrieval summary:** {self._retrieval_summary(selection, query_result.row_count)}\n\n"
                    f"**SQL used:**\n```sql\n{query_result.sql}\n```\n\n"
                    f"**Results ({query_result.row_count} rows):**\n{query_result.to_markdown_table()}\n"
                )
                caveat = self._evidence_caveat(selection)
                if caveat:
                    limitations.append(caveat)
                return SQLAgentResult(
                    task_id=task_id,
                    results_markdown=results_md,
                    attempts=attempts,
                    citations=citations,
                    limitations=limitations,
                )

            if attempt_index == self.config.max_sql_retries + 1:
                message = (
                    f"Task {task_id} had no successful SQL retrieval after {self.config.max_sql_retries + 1} attempts."
                )
                if query_result.error:
                    message = f"{message} Last error: {query_result.error}"
                limitations.append(message)
                failure_md = (
                    f"**Task:** {task_description}\n\n"
                    f"**SQL used (last attempt):**\n```sql\n{query_result.sql}\n```\n\n"
                    f"**Result:** Query failed or returned no rows.\n"
                )
                return SQLAgentResult(
                    task_id=task_id,
                    results_markdown=failure_md,
                    attempts=attempts,
                    citations=citations,
                    limitations=limitations,
                )

        return SQLAgentResult(task_id=task_id, results_markdown="", attempts=attempts, citations=citations, limitations=limitations)

    def _select_sql(
        self,
        task_description: str,
        attempt_index: int,
        matched_skill: dict[str, Any] | None,
    ) -> _SQLSelection:
        family = self._detect_query_family(task_description)
        if attempt_index == 1 and matched_skill is not None:
            return _SQLSelection(
                sql=matched_skill["sql"],
                skill_name=matched_skill["name"],
                source="skill",
                evidence_kind="direct",
            )

        if attempt_index == 1:
            return _SQLSelection(
                sql=self._fallback_custom_sql(task_description, family=family, mode="direct"),
                skill_name=None,
                source="fallback",
                evidence_kind="direct",
            )

        if attempt_index == 2:
            return _SQLSelection(
                sql=self._fallback_custom_sql(task_description, family=family, mode="context"),
                skill_name=None,
                source="fallback",
                evidence_kind="contextual",
            )

        return _SQLSelection(
            sql=self._fallback_custom_sql(task_description, family=family, mode="text_only"),
            skill_name=None,
            source="fallback",
            evidence_kind="text_only",
        )

    def _fallback_custom_sql(self, task_description: str, *, family: str, mode: str) -> str:
        del task_description
        if family == "recommendations":
            return self._recommendations_sql(mode)
        if family == "findings":
            return self._findings_sql(mode)
        return self._reports_sql(mode)

    def _build_params_from_topic(self, topic: TopicResolution, attempt_index: int) -> dict[str, Any]:
        phrase = topic.primary_phrase if attempt_index == 1 else topic.fallback_phrase
        return {
            "topic_like": f"%{phrase}%",
        }

    @staticmethod
    def _detect_query_family(task_description: str) -> str:
        task_lower = (task_description or "").lower()
        if "recommend" in task_lower:
            return "recommendations"
        if any(token in task_lower for token in ("finding", "severity", "financial", "cost")):
            return "findings"
        return "reports"

    @staticmethod
    def _skill_matches_family(skill_name: str, family: str) -> bool:
        skill_lower = (skill_name or "").lower()
        if family == "recommendations":
            return "recommendation" in skill_lower
        if family == "findings":
            return "finding" in skill_lower
        return "report" in skill_lower

    @staticmethod
    def _unsupported_bind_params(sql: str) -> list[str]:
        allowed = {"topic_like"}
        named_params = set(re.findall(r"(?<!:):([a-zA-Z_][a-zA-Z0-9_]*)", sql or ""))
        pyformat_params = set(re.findall(r"%\(([a-zA-Z_][a-zA-Z0-9_]*)\)s", sql or ""))
        invalid = {param for param in named_params if param not in allowed}
        invalid.update(f"pyformat:{param}" for param in pyformat_params)
        if named_params and pyformat_params:
            invalid.add("mixed_placeholder_style")
        return sorted(invalid)

    @staticmethod
    def _keyword_report_clause() -> str:
        return (
            "EXISTS ("
            "SELECT 1 FROM report_keywords_association rka "
            "JOIN keywords k ON k.id = rka.keyword_id "
            "WHERE rka.report_id = r.id "
            "AND LOWER(k.keyword_text) ILIKE :topic_like"
            ")"
        )

    @staticmethod
    def _report_text_clause() -> str:
        return (
            "COALESCE(r.report_title, '') ILIKE :topic_like "
            "OR COALESCE(r.audit_scope, '') ILIKE :topic_like "
            "OR COALESCE(r.llm_insight, '') ILIKE :topic_like "
            "OR COALESCE(r.potential_objective_summary, '') ILIKE :topic_like"
        )

    def _reports_sql(self, mode: str) -> str:
        keyword_clause = self._keyword_report_clause()
        report_text_clause = self._report_text_clause()
        if mode == "direct":
            where_clause = keyword_clause
        elif mode == "context":
            where_clause = f"({keyword_clause} OR {report_text_clause})"
        else:
            where_clause = f"({report_text_clause})"
        return (
            "SELECT r.id AS report_id, r.report_title, r.state, r.audit_organization, r.publication_date, "
            "r.publication_year, r.publication_month, r.original_report_source_url, "
            "ARRAY(SELECT DISTINCT k.keyword_text FROM report_keywords_association rka "
            "JOIN keywords k ON k.id = rka.keyword_id WHERE rka.report_id = r.id "
            "AND LOWER(k.keyword_text) ILIKE :topic_like) AS matched_keywords "
            "FROM reports r "
            "WHERE r.hidden = false AND r.lifecycle_status = 'active' "
            f"AND {where_clause} "
            "ORDER BY r.publication_date DESC NULLS LAST, r.publication_year DESC NULLS LAST, r.id DESC"
        )

    def _findings_sql(self, mode: str) -> str:
        keyword_clause = self._keyword_report_clause()
        row_text_clause = "COALESCE(f.finding_text, '') ILIKE :topic_like"
        report_text_clause = self._report_text_clause()
        if mode == "direct":
            where_clause = f"{keyword_clause} AND {row_text_clause}"
        elif mode == "context":
            where_clause = keyword_clause
        else:
            where_clause = f"({row_text_clause} OR {report_text_clause})"
        return (
            "SELECT r.id AS report_id, r.report_title, r.state, r.audit_organization, r.publication_date, "
            "f.id AS finding_id, f.severity_score, f.severity_label, f.extracted_amount_cents, f.financial_impact, f.finding_text "
            "FROM findings f "
            "JOIN reports r ON r.id = f.report_id "
            "WHERE r.hidden = false AND r.lifecycle_status = 'active' "
            f"AND ({where_clause}) "
            "ORDER BY f.severity_score DESC NULLS LAST, r.publication_date DESC NULLS LAST, r.id DESC"
        )

    def _recommendations_sql(self, mode: str) -> str:
        keyword_clause = self._keyword_report_clause()
        row_text_clause = "COALESCE(rec.recommendation_text, '') ILIKE :topic_like"
        report_text_clause = self._report_text_clause()
        if mode == "direct":
            where_clause = f"{keyword_clause} AND {row_text_clause}"
        elif mode == "context":
            where_clause = keyword_clause
        else:
            where_clause = f"({row_text_clause} OR {report_text_clause})"
        return (
            "SELECT r.id AS report_id, r.report_title, r.state, r.audit_organization, r.publication_date, "
            "rec.id AS recommendation_id, rec.category, rec.subcategory, rec.recommendation_text "
            "FROM recommendations rec "
            "JOIN reports r ON r.id = rec.report_id "
            "WHERE r.hidden = false AND r.lifecycle_status = 'active' "
            f"AND ({where_clause}) "
            "ORDER BY r.publication_date DESC NULLS LAST, r.id DESC"
        )

    @staticmethod
    def _retrieval_summary(selection: _SQLSelection, row_count: int) -> str:
        if selection.evidence_kind == "direct":
            return f"{row_count} rows of direct evidence using keyword-scoped retrieval with row-level topical matching where applicable."
        if selection.evidence_kind == "contextual":
            return f"{row_count} rows of contextual evidence from keyword-matched reports without row-level topical filtering."
        if selection.evidence_kind == "text_only":
            return f"{row_count} rows from text-only fallback retrieval because keyword-first retrieval did not produce usable results."
        return f"{row_count} rows from custom SQL retrieval."

    @staticmethod
    def _evidence_caveat(selection: _SQLSelection) -> str | None:
        if selection.evidence_kind == "contextual":
            return "Contextual evidence was used: rows come from keyword-matched reports without row-level topical filtering."
        if selection.evidence_kind == "text_only":
            return "Text-only fallback was used: keyword coverage may be incomplete and precision may be lower."
        return None

    @staticmethod
    def _extract_error_class(error: str | None) -> str | None:
        if not error:
            return None
        if "InFailedSqlTransaction" in error:
            return "InFailedSqlTransaction"
        first_token = error.strip().split(":", 1)[0].strip()
        return first_token[:120] if first_token else "QueryError"

    @staticmethod
    def _sql_fingerprint(sql: str) -> str:
        normalized = " ".join((sql or "").split()).lower()
        return sha1(normalized.encode("utf-8")).hexdigest()[:12]

    def _execute_with_fresh_session(self, sql: str, *, params: dict[str, Any]) -> Any:
        if not callable(self.session_factory):
            raise RuntimeError("SQLAgent requires a session factory.")
        session = self.session_factory()
        if session is None:
            raise RuntimeError("Session factory returned no session.")
        try:
            return execute_query(
                session,
                sql=sql,
                params=params,
                row_limit_default=self.config.row_limit_default,
                row_limit_hard_max=self.config.row_limit_hard_max,
                statement_timeout_ms=self.config.statement_timeout_ms,
            )
        finally:
            self._dispose_session(session)

    @staticmethod
    def _dispose_session(session: Any) -> None:
        remove = getattr(session, "remove", None)
        removed = False
        if callable(remove):
            try:
                remove()
                removed = True
            except Exception:
                pass
        close = getattr(session, "close", None)
        if callable(close) and not removed:
            try:
                close()
            except Exception:
                pass

    @staticmethod
    def _extract_citations(task_id: str, rows: list[dict[str, Any]]) -> list[CitationItem]:
        citations: list[CitationItem] = []
        seen: set[int] = set()
        for row in rows:
            report_id_value = row.get("report_id", row.get("id"))
            try:
                report_id = int(report_id_value)
            except Exception:
                continue
            if report_id in seen:
                continue
            seen.add(report_id)
            title = str(row.get("report_title") or f"Report {report_id}")
            citations.append(
                CitationItem(
                    citation_id=f"C-{report_id}",
                    task_id=task_id,
                    report_id=report_id,
                    report_title=title,
                    state=(str(row.get("state")).strip() if row.get("state") else None),
                    publication_date=(str(row.get("publication_date")).strip() if row.get("publication_date") else None),
                    audit_organization=(str(row.get("audit_organization")).strip() if row.get("audit_organization") else None),
                )
            )
        return citations

    @staticmethod
    def to_tool_payload(result: SQLAgentResult) -> str:
        payload = {
            "task_id": result.task_id,
            "results_markdown": result.results_markdown,
            "attempts": [item.model_dump() for item in result.attempts],
            "citations": [item.model_dump() for item in result.citations],
            "limitations": result.limitations,
        }
        return json.dumps(payload, ensure_ascii=True, default=str)
