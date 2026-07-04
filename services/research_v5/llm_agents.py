"""LLM-driven director/sql-planner/reflector/writer agents for topic-agnostic v5 loop."""
from __future__ import annotations

import os
import re
import uuid
from typing import Any

import instructor
from instructor import Mode
from openai import OpenAI
from pydantic import BaseModel, Field

from .config import ResearchV5Config
from .json_utils import dumps_json_safe
from .types import CoverageSnapshot, ResearchTask, SQLTaskCandidate, TaskPlanOutput, TaskReflectionOutput


class _TaskPlanOut(BaseModel):
    intent: str
    tasks: list[ResearchTask] = Field(default_factory=list)
    stop_reason_candidate: str | None = None
    coverage_targets: list[str] = Field(default_factory=list)


class _ReflectionOut(BaseModel):
    answered: bool
    relevance_score: float = Field(ge=0, le=100)
    evidence_summary: str
    missing_evidence: list[str] = Field(default_factory=list)
    followup_tasks: list[ResearchTask] = Field(default_factory=list)


class _WriterOut(BaseModel):
    public_report_markdown: str = Field(min_length=120)
    appendix_markdown: str = Field(min_length=40)
    observations: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    report_outline: list[str] = Field(default_factory=list)
    report_sections: list[dict[str, Any]] = Field(default_factory=list)
    claim_audit: list[dict[str, Any]] = Field(default_factory=list)


class LLMTaskDirector:
    def __init__(self, config: ResearchV5Config):
        self.config = config

    def create_initial_plan(
        self,
        *,
        query: str,
        user_filters: dict[str, Any],
        active_rules: list[dict[str, Any]],
        recent_runs: list[dict[str, Any]],
        schema_payload: dict[str, Any],
    ) -> TaskPlanOutput:
        fallback = self._fallback_plan(query=query)
        if not os.environ.get("OPENAI_API_KEY"):
            return fallback

        instructions = (
            "You are ResearchDirectorAgent for Medicaid audit corpus analysis. "
            "Create a topic-agnostic research task graph from the user query. "
            "Do not assume any specific domain topic beyond what the query says. "
            "Tasks should maximize evidence quality across coverage dimensions: trend, source, findings, severity, financial, recency, geography. "
            "Output concise, executable tasks only."
        )
        payload = {
            "query": query,
            "user_filters": user_filters,
            "active_rules": active_rules,
            "recent_runs": recent_runs,
            "schema_catalog": schema_payload,
            "limits": {
                "max_total_tasks": self.config.max_total_tasks,
                "max_parallel_researchers": self.config.max_parallel_researchers,
            },
            "rules": [
                "Generate 4-7 initial tasks.",
                "Keep tasks topic-agnostic and derived from query terms.",
                "Include at least trend/findings/source coverage when possible.",
                "Prefer report-level identifiers in expected outputs.",
            ],
            "output_schema": _TaskPlanOut.model_json_schema(),
        }
        try:
            client = instructor.patch(OpenAI(api_key=os.environ.get("OPENAI_API_KEY")), mode=Mode.TOOLS)
            out = client.chat.completions.create(
                model=self.config.planner_model,
                response_model=_TaskPlanOut,
                messages=[
                    {"role": "system", "content": instructions},
                    {"role": "user", "content": dumps_json_safe(payload)},
                ],
            )
            tasks = out.tasks[: self.config.max_total_tasks]
            for idx, task in enumerate(tasks, start=1):
                if not task.task_id:
                    task.task_id = f"T-{idx}-{uuid.uuid4().hex[:6]}"
                if task.parent_task_id and task.parent_task_id not in task.depends_on:
                    task.depends_on = [task.parent_task_id, *task.depends_on]
                if not task.depends_on and task.task_kind in {"extraction", "analysis", "citation"} and idx > 1:
                    task.depends_on = [tasks[0].task_id]
            if not tasks:
                return fallback
            return TaskPlanOutput(
                intent=out.intent,
                tasks=tasks,
                stop_reason_candidate=out.stop_reason_candidate,
                coverage_targets=out.coverage_targets,
            )
        except Exception:
            return fallback

    def expand_plan(
        self,
        *,
        query: str,
        coverage: CoverageSnapshot,
        open_tasks: list[ResearchTask],
        completed_tasks: list[dict[str, Any]],
        task_limit_remaining: int,
    ) -> list[ResearchTask]:
        if task_limit_remaining <= 0:
            return []
        if not os.environ.get("OPENAI_API_KEY"):
            return self._fallback_followups(coverage=coverage, task_limit_remaining=task_limit_remaining)

        instructions = (
            "You propose follow-up research tasks based on evidence gaps. "
            "Be topic-agnostic and specific. Avoid duplicate tasks."
        )
        payload = {
            "query": query,
            "coverage": coverage.model_dump(),
            "open_tasks": [item.model_dump() for item in open_tasks[:20]],
            "completed_tasks": completed_tasks[-20:],
            "task_limit_remaining": task_limit_remaining,
            "output_schema": {"tasks": list[ResearchTask.model_json_schema()]},
        }
        try:
            client = instructor.patch(OpenAI(api_key=os.environ.get("OPENAI_API_KEY")), mode=Mode.TOOLS)
            # Reuse _TaskPlanOut schema for typed extraction; only tasks are consumed.
            out = client.chat.completions.create(
                model=self.config.planner_model,
                response_model=_TaskPlanOut,
                messages=[
                    {"role": "system", "content": instructions},
                    {"role": "user", "content": dumps_json_safe(payload)},
                ],
            )
            tasks: list[ResearchTask] = []
            for item in out.tasks[:task_limit_remaining]:
                if not item.task_id:
                    item.task_id = f"T-{uuid.uuid4().hex[:8]}"
                if item.parent_task_id and item.parent_task_id not in item.depends_on:
                    item.depends_on = [item.parent_task_id, *item.depends_on]
                tasks.append(item)
            return tasks
        except Exception:
            return self._fallback_followups(coverage=coverage, task_limit_remaining=task_limit_remaining)

    @staticmethod
    def _fallback_plan(*, query: str) -> TaskPlanOutput:
        tasks = [
            ResearchTask(
                task_id=f"T-{uuid.uuid4().hex[:8]}",
                priority=1,
                question=f"How many reports mention '{query}' by year and state?",
                rationale="Establish baseline temporal and geography coverage.",
                task_kind="discovery",
                coverage_dimension="trend",
                sql_hypothesis="Counts grouped by publication_year and state from topic-matching reports.",
            ),
            ResearchTask(
                task_id=f"T-{uuid.uuid4().hex[:8]}",
                priority=1,
                question=f"Which organizations authored reports most related to '{query}'?",
                rationale="Identify source concentration and key auditors/agencies.",
                task_kind="discovery",
                coverage_dimension="source",
                sql_hypothesis="Top audit_organization counts for topic-matching reports.",
            ),
            ResearchTask(
                task_id=f"T-{uuid.uuid4().hex[:8]}",
                priority=2,
                question=f"What findings are most related to '{query}' and how severe are they?",
                rationale="Capture substantive findings and severity signal.",
                task_kind="analysis",
                coverage_dimension="severity",
                sql_hypothesis="Findings text matches plus severity fields joined with report ids.",
            ),
            ResearchTask(
                task_id=f"T-{uuid.uuid4().hex[:8]}",
                priority=2,
                question=f"What financial impacts are associated with findings related to '{query}'?",
                rationale="Assess monetary risk evidence for topic relevance.",
                task_kind="analysis",
                coverage_dimension="financial",
                sql_hypothesis="Extracted amount and qualifiers from matched findings.",
            ),
            ResearchTask(
                task_id=f"T-{uuid.uuid4().hex[:8]}",
                priority=2,
                question=f"What recent issues in the last 4 years relate to '{query}'?",
                rationale="Prioritize current relevance and recent issue emergence.",
                task_kind="citation",
                coverage_dimension="recency",
                sql_hypothesis="Publication date constrained scan with topic match evidence.",
            ),
        ]
        if len(tasks) > 2:
            root = tasks[0].task_id
            for item in tasks[2:]:
                item.depends_on = [root]
        return TaskPlanOutput(
            intent="Topic-agnostic iterative research plan for auditor-facing evidence synthesis.",
            tasks=tasks,
            stop_reason_candidate=None,
            coverage_targets=["trend", "source", "findings", "severity", "financial", "recency", "geography"],
        )

    @staticmethod
    def _fallback_followups(*, coverage: CoverageSnapshot, task_limit_remaining: int) -> list[ResearchTask]:
        tasks: list[ResearchTask] = []
        if coverage.geography_coverage < 0.5 and len(tasks) < task_limit_remaining:
            tasks.append(
                ResearchTask(
                    task_id=f"T-{uuid.uuid4().hex[:8]}",
                    priority=2,
                    question="Which states are overrepresented or underrepresented among relevant reports?",
                    rationale="Close geography coverage gaps.",
                    task_kind="analysis",
                    coverage_dimension="geography",
                )
            )
        if coverage.financial_coverage < 0.5 and len(tasks) < task_limit_remaining:
            tasks.append(
                ResearchTask(
                    task_id=f"T-{uuid.uuid4().hex[:8]}",
                    priority=2,
                    question="Are there additional findings with financial impact linked to the topic terms?",
                    rationale="Close financial evidence coverage gaps.",
                    task_kind="analysis",
                    coverage_dimension="financial",
                )
            )
        return tasks


class LLMSQLPlanner:
    def __init__(self, config: ResearchV5Config):
        self.config = config

    def plan_sql(
        self,
        *,
        task: ResearchTask,
        query: str,
        user_filters: dict[str, Any],
        schema_payload: dict[str, Any],
        prior_attempts: list[dict[str, Any]],
        candidate_report_ids: list[int] | None = None,
    ) -> SQLTaskCandidate:
        template_candidate = self._build_template_candidate(
            task=task,
            query=query,
            candidate_report_ids=candidate_report_ids or [],
        )
        if template_candidate is not None:
            return template_candidate

        topic_terms = self._expand_topic_terms(query)
        where_clause, where_params = self._topic_where_clause(topic_terms)
        fallback = SQLTaskCandidate(
            sql=(
                "SELECT r.id AS report_id, r.report_title, r.audit_organization, r.state, "
                "r.publication_year, r.publication_month, r.publication_date, r.original_report_source_url "
                "FROM reports r "
                "WHERE r.hidden = false AND r.lifecycle_status = 'active' "
                f"AND ({where_clause}) "
                "ORDER BY r.publication_date DESC NULLS LAST, r.publication_year DESC NULLS LAST, r.id DESC "
                "LIMIT 100"
            ),
            sql_params=where_params,
            expected_signal="Topic-matching report metadata sample.",
            rationale="Deterministic fallback SQL plan.",
        )
        if not os.environ.get("OPENAI_API_KEY"):
            return fallback

        instructions = (
            "You are SQLPlannerAgent. Generate one read-only PostgreSQL SELECT query to answer the research task. "
            "Use only provided schema. Prefer result columns that preserve report identifiers and evidence context. "
            "Read schema_catalog.column_types and join_hints before writing joins."
        )
        payload = {
            "task": task.model_dump(),
            "query": query,
            "user_filters": user_filters,
            "schema_catalog": schema_payload,
            "prior_attempts": prior_attempts[-6:],
            "rules": [
                "Single SELECT or CTE query only.",
                "No DDL/DML.",
                "Always include a scalar report_id (or id aliased to report_id) in final output rows.",
                "For analytic aggregates, include companion row-level report support rows or include report_id in output.",
                "Do not GROUP BY JSON/JSONB arrays or JSON object expressions.",
                "Avoid forcing all query tokens into a single column predicate; match across report title/scope/insight/objective fields.",
                "If a join compares text-like IDs to integer IDs, cast explicitly and safely.",
                "PostgreSQL forbids STRING_AGG(DISTINCT expr, delim ORDER BY other_expr); use a subquery to deduplicate or sort first.",
                "Prefer simpler row-level evidence queries over wide export aggregates when PostgreSQL aggregate rules are uncertain.",
                "Use deterministic ORDER BY for ranked outputs.",
            ],
            "output_schema": SQLTaskCandidate.model_json_schema(),
        }
        try:
            client = instructor.patch(OpenAI(api_key=os.environ.get("OPENAI_API_KEY")), mode=Mode.TOOLS)
            return client.chat.completions.create(
                model=self.config.sql_model,
                response_model=SQLTaskCandidate,
                messages=[
                    {"role": "system", "content": instructions},
                    {"role": "user", "content": dumps_json_safe(payload)},
                ],
            )
        except Exception:
            return fallback

    def _build_template_candidate(
        self,
        *,
        task: ResearchTask,
        query: str,
        candidate_report_ids: list[int],
    ) -> SQLTaskCandidate | None:
        task_text = f"{task.task_id} {task.question} {task.rationale} {task.sql_hypothesis or ''}".lower()
        date_start, date_end = self._extract_date_window(task=task, query=query)
        strict_topic_clause, strict_params = self._topic_where_clause(
            self._expand_topic_terms(query),
            strict=True,
        )

        if candidate_report_ids:
            candidate_filter = self._candidate_id_filter_sql(candidate_report_ids, alias="r")
            if self._looks_like_metadata_task(task_text):
                return SQLTaskCandidate(
                    sql=(
                        "SELECT r.id AS report_id, r.report_title, r.state, r.publication_date, "
                        "r.audit_period_start_date AS audit_period_start, "
                        "r.audit_period_end_date AS audit_period_end, r.audit_organization, r.pages, "
                        "r.original_report_source_url, r.total_financial_impact "
                        "FROM reports AS r "
                        f"WHERE {candidate_filter} "
                        "AND r.hidden = false AND r.lifecycle_status = 'active' "
                        "ORDER BY r.publication_date DESC NULLS LAST, r.id DESC "
                        "LIMIT 500"
                    ),
                    expected_signal="Structured report metadata for the discovered candidate set.",
                    rationale="Deterministic metadata query scoped to discovered report IDs.",
                )
            if self._looks_like_findings_task(task_text):
                return SQLTaskCandidate(
                    sql=(
                        "SELECT f.id AS finding_id, f.report_id, r.report_title, r.state, "
                        "r.publication_date, r.audit_organization, f.finding_text, "
                        "f.severity_label, f.severity_score, f.severity_confidence, "
                        "f.severity_method, f.extracted_amount_cents, f.amount_qualifier, "
                        "f.financial_impact, "
                        "ARRAY_REMOVE(ARRAY_AGG(DISTINCT rec.id) FILTER(WHERE rec.id IS NOT NULL), NULL) "
                        "AS recommendation_ids "
                        "FROM findings AS f "
                        "JOIN reports AS r ON r.id = f.report_id "
                        "LEFT JOIN recommendations AS rec ON rec.related_finding_id = f.id "
                        f"WHERE {candidate_filter} "
                        "AND r.hidden = false AND r.lifecycle_status = 'active' "
                        "GROUP BY f.id, f.report_id, r.report_title, r.state, r.publication_date, "
                        "r.audit_organization, f.finding_text, f.severity_label, f.severity_score, "
                        "f.severity_confidence, f.severity_method, f.extracted_amount_cents, "
                        "f.amount_qualifier, f.financial_impact "
                        "ORDER BY r.publication_date DESC NULLS LAST, r.id DESC, f.id ASC "
                        "LIMIT 500"
                    ),
                    expected_signal="Finding-level evidence scoped to the discovered candidate set.",
                    rationale="Deterministic finding extraction query scoped to discovered report IDs.",
                )
            if self._looks_like_severity_task(task_text):
                return SQLTaskCandidate(
                    sql=(
                        "SELECT f.id AS finding_id, f.report_id, r.report_title, r.state, "
                        "r.audit_organization, r.publication_date, f.finding_text, "
                        "f.severity_label AS original_severity_label, f.severity_score, "
                        "f.severity_confidence, f.severity_method, f.severity_version, "
                        "f.severity_needs_review, "
                        "CASE "
                        "WHEN f.severity_needs_review THEN 'needs_review' "
                        "WHEN f.severity_label IS NOT NULL THEN "
                        "CASE LOWER(f.severity_label) "
                        "WHEN 'critical' THEN 'critical' "
                        "WHEN 'high' THEN 'high' "
                        "WHEN 'major' THEN 'high' "
                        "WHEN 'severe' THEN 'high' "
                        "WHEN 'moderate' THEN 'medium' "
                        "WHEN 'medium' THEN 'medium' "
                        "WHEN 'minor' THEN 'low' "
                        "WHEN 'low' THEN 'low' "
                        "WHEN 'informational' THEN 'info' "
                        "WHEN 'info' THEN 'info' "
                        "WHEN 'none' THEN 'none' "
                        "ELSE CASE "
                        "WHEN COALESCE(f.severity_score, 0) >= 80 THEN 'critical' "
                        "WHEN COALESCE(f.severity_score, 0) >= 60 THEN 'high' "
                        "WHEN COALESCE(f.severity_score, 0) >= 40 THEN 'medium' "
                        "WHEN COALESCE(f.severity_score, 0) >= 1 THEN 'low' "
                        "ELSE 'unknown' END "
                        "END "
                        "ELSE CASE "
                        "WHEN COALESCE(f.severity_score, 0) >= 80 THEN 'critical' "
                        "WHEN COALESCE(f.severity_score, 0) >= 60 THEN 'high' "
                        "WHEN COALESCE(f.severity_score, 0) >= 40 THEN 'medium' "
                        "WHEN COALESCE(f.severity_score, 0) >= 1 THEN 'low' "
                        "ELSE 'unknown' END "
                        "END AS normalized_severity, "
                        "ARRAY_REMOVE(ARRAY["
                        "CASE WHEN f.finding_text ILIKE '%capitation%' THEN 'capitation overpayments' END, "
                        "CASE WHEN f.finding_text ILIKE '%enroll%' OR f.finding_text ILIKE '%eligib%' "
                        "THEN 'enrollment/eligibility' END, "
                        "CASE WHEN f.finding_text ILIKE '%encounter%' THEN 'encounter data' END, "
                        "CASE WHEN f.finding_text ILIKE '%behavioral health%' OR f.finding_text ILIKE '%mental health%' "
                        "THEN 'behavioral health' END, "
                        "CASE WHEN f.finding_text ILIKE '%pharmacy%' OR f.finding_text ILIKE '%drug%' "
                        "OR f.finding_text ILIKE '%medication%' THEN 'pharmacy' END"
                        "], NULL) AS tags "
                        "FROM findings AS f "
                        "JOIN reports AS r ON r.id = f.report_id "
                        f"WHERE {candidate_filter} "
                        "AND r.hidden = false AND r.lifecycle_status = 'active' "
                        "ORDER BY r.publication_date DESC NULLS LAST, r.id DESC, f.id ASC "
                        "LIMIT 500"
                    ),
                    expected_signal="Severity-normalized findings scoped to the discovered candidate set.",
                    rationale="Deterministic severity normalization query scoped to discovered report IDs.",
                )
            if self._looks_like_trend_task(task_text):
                return SQLTaskCandidate(
                    sql=(
                        "SELECT r.id AS report_id, r.report_title, r.state, r.publication_date, "
                        "r.publication_year, r.total_financial_impact, f.id AS finding_id, "
                        "f.finding_text, COALESCE(f.financial_impact, CAST(f.extracted_amount_cents AS DECIMAL) / 100.0) "
                        "AS finding_financial_impact, COALESCE(f.severity_label, 'unknown') AS severity_label "
                        "FROM reports AS r "
                        "LEFT JOIN findings AS f ON f.report_id = r.id "
                        f"WHERE {candidate_filter} "
                        "AND r.hidden = false AND r.lifecycle_status = 'active' "
                        "ORDER BY r.publication_year ASC NULLS LAST, r.publication_date ASC NULLS LAST, "
                        "r.id ASC, f.id ASC "
                        "LIMIT 500"
                    ),
                    expected_signal="Row-level evidence for trend, recency, and severity aggregation.",
                    rationale="Deterministic trend query emits row-level evidence instead of fragile aggregates.",
                )
            if self._looks_like_geography_task(task_text):
                return SQLTaskCandidate(
                    sql=(
                        "SELECT r.id AS report_id, r.report_title, r.state, r.audit_organization, "
                        "r.publication_date, r.total_financial_impact, r.audit_scope "
                        "FROM reports AS r "
                        f"WHERE {candidate_filter} "
                        "AND r.hidden = false AND r.lifecycle_status = 'active' "
                        "ORDER BY r.state NULLS LAST, r.audit_organization NULLS LAST, "
                        "r.publication_date DESC NULLS LAST, r.id DESC "
                        "LIMIT 500"
                    ),
                    expected_signal="State and source distribution for the discovered candidate set.",
                    rationale="Deterministic geography/source query scoped to discovered report IDs.",
                )
            if self._looks_like_overlap_task(task_text):
                return SQLTaskCandidate(
                    sql=(
                        "WITH finding_rows AS ("
                        "SELECT f.id AS finding_id, f.report_id, r.report_title, r.state, r.publication_date, "
                        "f.finding_text, COALESCE(f.financial_impact, CAST(f.extracted_amount_cents AS DECIMAL) / 100.0) "
                        "AS financial_impact, f.severity_label, "
                        "MD5(LOWER(REGEXP_REPLACE(COALESCE(f.finding_text, ''), '\\\\s+', ' ', 'g'))) AS finding_hash "
                        "FROM findings AS f "
                        "JOIN reports AS r ON r.id = f.report_id "
                        f"WHERE {candidate_filter} "
                        "AND r.hidden = false AND r.lifecycle_status = 'active'"
                        "), overlap_stats AS ("
                        "SELECT finding_hash, COUNT(DISTINCT report_id) AS overlap_report_count, "
                        "SUM(financial_impact) AS overlap_total_financial_impact, "
                        "ARRAY_AGG(DISTINCT report_id) AS overlap_report_ids, "
                        "ARRAY_AGG(DISTINCT state) AS overlap_states "
                        "FROM finding_rows "
                        "GROUP BY finding_hash"
                        ") "
                        "SELECT fr.report_id, fr.report_title, fr.state, fr.publication_date, fr.finding_id, "
                        "LEFT(fr.finding_text, 2000) AS finding_text, fr.financial_impact, fr.severity_label, "
                        "fr.finding_hash, os.overlap_report_count, os.overlap_total_financial_impact, "
                        "os.overlap_report_ids, os.overlap_states "
                        "FROM finding_rows AS fr "
                        "JOIN overlap_stats AS os USING (finding_hash) "
                        "WHERE os.overlap_report_count > 1 "
                        "ORDER BY os.overlap_report_count DESC, os.overlap_total_financial_impact DESC NULLS LAST, "
                        "fr.report_id ASC, fr.finding_id ASC "
                        "LIMIT 500"
                    ),
                    expected_signal="Repeated findings across the discovered candidate set.",
                    rationale="Deterministic overlap query avoids unsupported aggregate patterns.",
                )
            if self._looks_like_citation_task(task_text):
                return SQLTaskCandidate(
                    sql=(
                        "SELECT r.id AS report_id, r.report_title, r.state, r.publication_date, "
                        "r.audit_organization, r.original_report_source_url, r.total_financial_impact, "
                        "f.id AS finding_id, f.finding_text, "
                        "COALESCE(f.financial_impact, CAST(f.extracted_amount_cents AS DECIMAL) / 100.0) "
                        "AS finding_financial_impact, f.severity_label "
                        "FROM reports AS r "
                        "LEFT JOIN findings AS f ON f.report_id = r.id "
                        f"WHERE {candidate_filter} "
                        "AND r.hidden = false AND r.lifecycle_status = 'active' "
                        "ORDER BY COALESCE(f.financial_impact, CAST(f.extracted_amount_cents AS DECIMAL) / 100.0, "
                        "r.total_financial_impact, 0) DESC NULLS LAST, "
                        "r.publication_date DESC NULLS LAST, r.id DESC "
                        "LIMIT 500"
                    ),
                    expected_signal="Citation-ready report and finding evidence ordered by materiality.",
                    rationale="Deterministic citation query scoped to discovered report IDs.",
                )

        if task.task_kind == "discovery" or "discover" in task_text:
            params = dict(strict_params)
            where_parts = [
                "r.hidden = false",
                "r.lifecycle_status = 'active'",
            ]
            if date_start:
                params["start_date"] = date_start
                where_parts.append("r.publication_date >= CAST(:start_date AS DATE)")
            if date_end:
                params["end_date"] = date_end
                where_parts.append("r.publication_date <= CAST(:end_date AS DATE)")
            where_parts.append(f"({strict_topic_clause})")
            return SQLTaskCandidate(
                sql=(
                    "SELECT r.id AS report_id, r.publication_date, r.report_title, r.state, "
                    "r.audit_organization, r.audit_scope, r.original_report_source_url "
                    "FROM reports AS r "
                    f"WHERE {' AND '.join(where_parts)} "
                    "ORDER BY r.publication_date DESC NULLS LAST, r.id DESC "
                    "LIMIT 500"
                ),
                sql_params=params,
                expected_signal="Candidate managed-care Medicaid audit reports within the requested date range.",
                rationale="Deterministic discovery query uses strict topic anchors before downstream extraction.",
            )

        return None

    @staticmethod
    def _expand_topic_terms(query: str) -> list[str]:
        text = (query or "").lower()
        raw_terms = [term for term in re.findall(r"[a-z0-9]{3,}", text) if term not in {"from", "through", "between", "summarize", "observations", "cite", "specific", "reports"}]
        terms: list[str] = []
        for term in raw_terms[:8]:
            if term not in terms:
                terms.append(term)
        if "managed" in text and "care" in text:
            for extra in ("managed care", "mco", "capitation"):
                if extra not in terms:
                    terms.append(extra)
        if "medicaid" in text and "medicaid" not in terms:
            terms.append("medicaid")
        if not terms:
            terms.append(text.strip() or "medicaid")
        return terms[:10]

    @staticmethod
    def _topic_where_clause(terms: list[str], *, strict: bool = False) -> tuple[str, dict[str, Any]]:
        params: dict[str, Any] = {}
        fields = [
            "LOWER(COALESCE(r.report_title, ''))",
            "LOWER(COALESCE(r.llm_insight, ''))",
            "LOWER(COALESCE(r.audit_scope, ''))",
            "LOWER(COALESCE(r.potential_objective_summary, ''))",
        ]
        if not strict:
            fields.append("LOWER(COALESCE(r.audit_organization, ''))")

        disjuncts: list[str] = []
        for idx, term in enumerate(terms[:6], start=1):
            key = f"q{idx}"
            params[key] = f"%{term.lower()}%"
            for field in fields:
                disjuncts.append(f"{field} LIKE :{key}")
        if not strict:
            return (" OR ".join(disjuncts) or "1=1"), params

        anchor_terms: list[str] = []
        support_terms: list[str] = []
        lowered_terms = [term.lower() for term in terms]
        if "managed care" in lowered_terms or "managed" in lowered_terms:
            anchor_terms.extend(["managed care", "managed-care", "mco"])
        if "medicaid" in lowered_terms:
            support_terms.append("medicaid")
        if "capitation" in lowered_terms:
            support_terms.append("capitation")
        if not anchor_terms:
            anchor_terms = lowered_terms[:2]
        if not support_terms:
            support_terms = lowered_terms[:3]

        anchor_clauses: list[str] = []
        support_clauses: list[str] = []
        for idx, term in enumerate(anchor_terms[:4], start=1):
            key = f"anchor_{idx}"
            params[key] = f"%{term}%"
            for field in fields:
                anchor_clauses.append(f"{field} LIKE :{key}")
        for idx, term in enumerate(support_terms[:4], start=1):
            key = f"support_{idx}"
            params[key] = f"%{term}%"
            for field in fields:
                support_clauses.append(f"{field} LIKE :{key}")
        if anchor_clauses and support_clauses:
            return f"(({ ' OR '.join(anchor_clauses) }) AND ({ ' OR '.join(support_clauses) }))", params
        return (" OR ".join(disjuncts) or "1=1"), params

    @staticmethod
    def _candidate_id_filter_sql(candidate_report_ids: list[int], *, alias: str) -> str:
        cleaned_ids: list[str] = []
        seen: set[int] = set()
        for raw_id in candidate_report_ids[:500]:
            try:
                parsed = int(raw_id)
            except Exception:
                continue
            if parsed <= 0 or parsed in seen:
                continue
            seen.add(parsed)
            cleaned_ids.append(str(parsed))
        if not cleaned_ids:
            return "1=0"
        return f"{alias}.id IN ({', '.join(cleaned_ids)})"

    @staticmethod
    def _extract_date_window(*, task: ResearchTask, query: str) -> tuple[str | None, str | None]:
        texts = " ".join(part for part in (task.question, task.sql_hypothesis or "", query) if part)
        iso_dates = re.findall(r"\b\d{4}-\d{2}-\d{2}\b", texts)
        if len(iso_dates) >= 2:
            return iso_dates[0], iso_dates[1]

        month_map = {
            "january": 1,
            "february": 2,
            "march": 3,
            "april": 4,
            "may": 5,
            "june": 6,
            "july": 7,
            "august": 8,
            "september": 9,
            "october": 10,
            "november": 11,
            "december": 12,
        }
        long_dates = re.findall(
            r"\b("
            r"January|February|March|April|May|June|July|August|September|October|November|December"
            r")\s+(\d{1,2}),\s+(\d{4})\b",
            texts,
            flags=re.IGNORECASE,
        )
        if len(long_dates) >= 2:
            normalized = []
            for month_name, day, year in long_dates[:2]:
                month_number = month_map[month_name.lower()]
                normalized.append(f"{int(year):04d}-{month_number:02d}-{int(day):02d}")
            return normalized[0], normalized[1]
        return None, None

    @staticmethod
    def _looks_like_metadata_task(task_text: str) -> bool:
        return "metadata" in task_text

    @staticmethod
    def _looks_like_findings_task(task_text: str) -> bool:
        return "finding" in task_text and "severity" not in task_text

    @staticmethod
    def _looks_like_severity_task(task_text: str) -> bool:
        return "severity" in task_text or "tag findings" in task_text

    @staticmethod
    def _looks_like_trend_task(task_text: str) -> bool:
        return "trend" in task_text or "recency" in task_text or "temporal" in task_text

    @staticmethod
    def _looks_like_geography_task(task_text: str) -> bool:
        return "geograph" in task_text or ("state" in task_text and "distribution" in task_text)

    @staticmethod
    def _looks_like_overlap_task(task_text: str) -> bool:
        return "overlap" in task_text or "repeat finding" in task_text or "repeat noncompliance" in task_text

    @staticmethod
    def _looks_like_citation_task(task_text: str) -> bool:
        return "citation" in task_text or "observation" in task_text or "supporting statement" in task_text


class LLMTaskReflector:
    def __init__(self, config: ResearchV5Config):
        self.config = config

    def reflect(
        self,
        *,
        task: ResearchTask,
        attempts: list[dict[str, Any]],
        coverage: CoverageSnapshot,
    ) -> TaskReflectionOutput:
        fallback = self._fallback_reflection(task=task, attempts=attempts)
        if not os.environ.get("OPENAI_API_KEY"):
            return fallback

        instructions = (
            "You evaluate whether evidence answers the task and propose follow-up tasks only when needed. "
            "Be strict about evidence quality and avoid speculative conclusions."
        )
        payload = {
            "task": task.model_dump(),
            "attempts": attempts[-8:],
            "coverage": coverage.model_dump(),
            "thresholds": {
                "adequate": self.config.adequate_threshold,
                "sparse": self.config.sparse_threshold,
            },
            "output_schema": _ReflectionOut.model_json_schema(),
        }
        try:
            client = instructor.patch(OpenAI(api_key=os.environ.get("OPENAI_API_KEY")), mode=Mode.TOOLS)
            out = client.chat.completions.create(
                model=self.config.reflector_model,
                response_model=_ReflectionOut,
                messages=[
                    {"role": "system", "content": instructions},
                    {"role": "user", "content": dumps_json_safe(payload)},
                ],
            )
            # Normalize follow-up IDs.
            followups: list[ResearchTask] = []
            for item in out.followup_tasks:
                if not item.task_id:
                    item.task_id = f"T-{uuid.uuid4().hex[:8]}"
                if self._looks_like_recovery_followup(item):
                    item.parent_task_id = None
                    item.depends_on = list(dict.fromkeys([*task.depends_on, *item.depends_on]))
                else:
                    item.parent_task_id = task.task_id
                    if item.parent_task_id not in item.depends_on:
                        item.depends_on = [item.parent_task_id, *item.depends_on]
                followups.append(item)
            return TaskReflectionOutput(
                task_id=task.task_id,
                answered=out.answered,
                relevance_score=out.relevance_score,
                evidence_summary=out.evidence_summary,
                missing_evidence=out.missing_evidence,
                followup_tasks=followups,
            )
        except Exception:
            return fallback

    @staticmethod
    def _fallback_reflection(*, task: ResearchTask, attempts: list[dict[str, Any]]) -> TaskReflectionOutput:
        best = 0.0
        row_count = 0
        for item in attempts:
            best = max(best, float(item.get("relevance_score") or 0.0))
            row_count = max(row_count, int(item.get("row_count") or 0))
        answered = best > 55 or row_count >= 10
        summary = (
            f"Best relevance estimate={best:.1f}; max row_count={row_count}."
            if attempts
            else "No successful attempts yet."
        )
        return TaskReflectionOutput(
            task_id=task.task_id,
            answered=answered,
            relevance_score=best,
            evidence_summary=summary,
            missing_evidence=[] if answered else ["Need stronger or broader evidence for this task."],
            followup_tasks=[],
        )

    @staticmethod
    def _looks_like_recovery_followup(task: ResearchTask) -> bool:
        text_value = f"{task.question} {task.rationale} {task.sql_hypothesis or ''}".lower()
        recovery_terms = (
            "fix",
            "cast",
            "type",
            "schema",
            "smoke test",
            "retry",
            "re-run",
            "validate",
            "repair",
            "debug",
        )
        return any(term in text_value for term in recovery_terms)


class LLMReportWriter:
    def __init__(self, config: ResearchV5Config):
        self.config = config

    def write_report(
        self,
        *,
        query: str,
        report_mode: str,
        report_band: str,
        task_results: list[dict[str, Any]],
        citations: list[dict[str, Any]],
        quotes: list[dict[str, Any]],
        limitations: list[str],
    ) -> _WriterOut | None:
        if not os.environ.get("OPENAI_API_KEY"):
            return None

        instructions = (
            "You are ReportWriterAgent for Medicaid audit analysis. "
            "Choose structure dynamically based on evidence quality and topic. "
            "Write for Medicaid auditors. Focus on factual evidence from provided results only. "
            "Do not discuss SQL mechanics or the search workflow in the public report."
        )
        payload = {
            "query": query,
            "report_mode": report_mode,
            "report_band": report_band,
            "task_results": task_results,
            "citations": citations,
            "quotes": quotes,
            "limitations": limitations,
            "rules": [
                "Cite report IDs/titles for major claims.",
                "If evidence sparse, keep output observational and explicit about limits.",
                "Do not invent reports/findings.",
                "Open with the topic and substantive findings, not with the search or task process.",
                "Do not use phrases like 'search returned', 'top match', 'task matched', 'available database', or 'the query found' in public_report_markdown.",
                "Keep methods/process details in appendix_markdown only.",
                "Use reader-facing section titles, not internal task prompts.",
                "Provide a report_outline list in display order.",
                "Provide report_sections as structured objects with section_id/title/summary/key_points/citation_ids/quote_ids/related_question_ids/confidence.",
                "Provide claim_audit entries with claim_id/section_id/claim_text/citation_ids/quote_ids/supported/support_score/rationale.",
            ],
            "output_schema": _WriterOut.model_json_schema(),
        }
        try:
            client = instructor.patch(OpenAI(api_key=os.environ.get("OPENAI_API_KEY")), mode=Mode.TOOLS)
            return client.chat.completions.create(
                model=self.config.writer_model,
                response_model=_WriterOut,
                messages=[
                    {"role": "system", "content": instructions},
                    {"role": "user", "content": dumps_json_safe(payload)},
                ],
            )
        except Exception:
            return None
