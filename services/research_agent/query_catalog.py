"""Deterministic read-only SQL catalog for research evidence retrieval."""
from __future__ import annotations

from .types import QuerySpec, ResearchIntent


def build_report_discovery_query(intent: ResearchIntent, *, row_limit: int) -> QuerySpec:
    params: dict[str, object] = {}
    topic_clauses: list[str] = []
    relevance_clauses: list[str] = []
    fields = (
        "COALESCE(r.report_title, '')",
        "COALESCE(r.audit_scope, '')",
        "COALESCE(r.llm_insight, '')",
        "COALESCE(r.potential_objective_summary, '')",
    )
    for index, term in enumerate(intent.topic_terms[:8]):
        key = f"topic_{index}"
        params[key] = f"%{term}%"
        field_matches = " OR ".join(f"{field} ILIKE :{key}" for field in fields)
        keyword_match = (
            "EXISTS (SELECT 1 FROM report_keywords_association rka "
            "JOIN keywords k ON k.id = rka.keyword_id "
            f"WHERE rka.report_id = r.id AND k.keyword_text ILIKE :{key})"
        )
        match_expression = f"({field_matches} OR {keyword_match})"
        topic_clauses.append(match_expression)
        relevance_clauses.append(f"CASE WHEN {match_expression} THEN 1 ELSE 0 END")

    where = [
        "r.hidden = false",
        "r.lifecycle_status = 'active'",
        f"({' OR '.join(topic_clauses)})",
    ]
    expanding: list[str] = []
    if intent.date_start:
        where.append("r.publication_date >= :date_start")
        params["date_start"] = intent.date_start
    if intent.date_end:
        where.append("r.publication_date <= :date_end")
        params["date_end"] = intent.date_end
    if intent.states:
        where.append("r.state IN :states")
        params["states"] = intent.states
        expanding.append("states")

    relevance_score = " + ".join(relevance_clauses) or "0"
    sql = (
        "SELECT r.id AS report_id, r.report_title, r.audit_organization, r.state, "
        "r.publication_date, r.publication_year, r.original_report_source_url, "
        f"r.overall_conclusion, r.audit_scope, r.llm_insight, ({relevance_score}) AS relevance_score "
        "FROM reports r "
        f"WHERE {' AND '.join(where)} "
        "ORDER BY relevance_score DESC, r.publication_date DESC NULLS LAST, r.id DESC "
        f"LIMIT {max(1, int(row_limit))}"
    )
    return QuerySpec(
        query_id="reports.discovery",
        family="reports",
        sql=sql,
        params=params,
        expanding_params=expanding,
    )


def build_finding_query(report_ids: list[int], *, row_limit: int) -> QuerySpec:
    return QuerySpec(
        query_id="findings.by_report_ids",
        family="findings",
        sql=(
            "SELECT f.id AS finding_id, f.report_id, r.report_title, "
            "f.finding_text, f.severity_score, f.severity_label, "
            "f.extracted_amount_cents, f.financial_impact "
            "FROM findings f JOIN reports r ON r.id = f.report_id "
            "WHERE r.hidden = false AND r.lifecycle_status = 'active' "
            "AND f.report_id IN :report_ids "
            "ORDER BY f.severity_score DESC NULLS LAST, "
            "COALESCE(f.extracted_amount_cents, 0) DESC, f.report_id, f.id "
            f"LIMIT {max(1, int(row_limit))}"
        ),
        params={"report_ids": report_ids},
        expanding_params=["report_ids"],
    )


def build_recommendation_query(report_ids: list[int], *, row_limit: int) -> QuerySpec:
    return QuerySpec(
        query_id="recommendations.by_report_ids",
        family="recommendations",
        sql=(
            "SELECT rec.id AS recommendation_id, rec.report_id, r.report_title, "
            "rec.recommendation_text, rec.category, rec.subcategory, "
            "rec.related_finding_id "
            "FROM recommendations rec JOIN reports r ON r.id = rec.report_id "
            "WHERE r.hidden = false AND r.lifecycle_status = 'active' "
            "AND rec.report_id IN :report_ids "
            "ORDER BY rec.report_id, rec.id "
            f"LIMIT {max(1, int(row_limit))}"
        ),
        params={"report_ids": report_ids},
        expanding_params=["report_ids"],
    )


def build_evidence_queries(
    intent: ResearchIntent,
    report_ids: list[int],
    *,
    row_limit: int,
) -> list[QuerySpec]:
    if not report_ids:
        return []
    queries: list[QuerySpec] = []
    dimensions = set(intent.requested_dimensions)
    if dimensions & {"findings", "severity", "financial"}:
        queries.append(build_finding_query(report_ids, row_limit=row_limit))
    if "recommendations" in dimensions:
        queries.append(build_recommendation_query(report_ids, row_limit=row_limit))
    return queries
