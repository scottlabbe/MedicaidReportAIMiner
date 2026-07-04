"""
SQL query builders for the research agent (enriched path).

Notes:
- Uses active lifecycle visibility filtering.
- Uses reports.publication_date when available; falls back to computed MAKE_DATE expression.
- Uses enriched finding/recommendation fields (severity, dollars, categories).
"""
from typing import List, Optional

from sqlalchemy import text


BASE_FILTER = "r.hidden = false AND r.lifecycle_status = 'active'"


def _rows(result) -> list:
    return [dict(row._mapping) for row in result]


def _execute_with_trace(db_session, sql_text_obj, params: Optional[dict] = None) -> dict:
    bound_params = params or {}
    executed = db_session.execute(sql_text_obj, bound_params)
    return {
        "sql_template": str(sql_text_obj),
        "sql_params": bound_params,
        "rows": _rows(executed),
    }


def _publication_date_expr(alias: str = "r") -> str:
    computed = (
        f"MAKE_DATE({alias}.publication_year, "
        f"COALESCE({alias}.publication_month, 1), "
        f"COALESCE({alias}.publication_day, 1))"
    )
    return f"COALESCE({alias}.publication_date, {computed})"


def _source_type_clause(source_type: Optional[str], alias: str = "r") -> str:
    if source_type == "federal":
        return (
            f"({alias}.audit_organization ILIKE '%%OIG%%' "
            f"OR {alias}.audit_organization ILIKE '%%GAO%%' "
            f"OR {alias}.audit_organization ILIKE '%%CMS%%' "
            f"OR {alias}.audit_organization ILIKE '%%HHS%%')"
        )
    if source_type == "state":
        return (
            f"{alias}.state IS NOT NULL "
            f"AND {alias}.audit_organization NOT ILIKE '%%OIG%%' "
            f"AND {alias}.audit_organization NOT ILIKE '%%GAO%%' "
            f"AND {alias}.audit_organization NOT ILIKE '%%CMS%%' "
            f"AND {alias}.audit_organization NOT ILIKE '%%HHS%%'"
        )
    return "1=1"


def query_recommendation_categories(
    db_session,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    source_type: Optional[str] = None,
    limit: int = 20,
) -> dict:
    """Group recommendation categories and aggregate financial/severity impact."""
    pub_date = _publication_date_expr("r")
    clauses = [BASE_FILTER, _source_type_clause(source_type, "r")]
    params = {"limit": limit, "source_type_context": source_type}

    if start_date:
        clauses.append(f"{pub_date} >= :start_date")
        params["start_date"] = start_date
    if end_date:
        clauses.append(f"{pub_date} <= :end_date")
        params["end_date"] = end_date

    sql = text(
        f"""
        SELECT
            CASE
                WHEN :source_type_context IN ('federal', 'state') THEN :source_type_context
                ELSE NULL
            END AS source_type,
            rec.category AS category,
            COUNT(DISTINCT r.id) AS report_count,
            COUNT(rec.id) AS recommendation_count,
            SUM(f.extracted_amount_cents) FILTER (WHERE f.extracted_amount_cents IS NOT NULL) AS total_amount_cents,
            COUNT(f.id) FILTER (WHERE f.extracted_amount_cents IS NOT NULL) AS findings_with_dollars,
            MAX(f.severity_score) AS max_severity,
            ARRAY_AGG(DISTINCT r.state) FILTER (WHERE r.state IS NOT NULL) AS states,
            ARRAY_AGG(DISTINCT r.id) AS report_ids
        FROM recommendations rec
        JOIN reports r ON r.id = rec.report_id
        LEFT JOIN findings f ON f.report_id = r.id
        WHERE {' AND '.join(clauses)}
          AND rec.category IS NOT NULL
        GROUP BY rec.category
        ORDER BY recommendation_count DESC, report_count DESC
        LIMIT :limit
        """
    )
    return _execute_with_trace(db_session, sql, params)


def query_theme_trends(
    db_session,
    recent_start: str,
    recent_end: str,
    prior_start: str,
    prior_end: str,
    min_count: int = 2,
) -> dict:
    pub_date = _publication_date_expr("r")
    sql = text(
        f"""
        WITH recent AS (
            SELECT k.keyword_text AS keyword, COUNT(DISTINCT r.id) AS cnt
            FROM reports r
            JOIN report_keywords_association rk ON rk.report_id = r.id
            JOIN keywords k ON k.id = rk.keyword_id
            WHERE {BASE_FILTER}
              AND {pub_date} >= :recent_start
              AND {pub_date} <= :recent_end
            GROUP BY k.keyword_text
        ),
        prior AS (
            SELECT k.keyword_text AS keyword, COUNT(DISTINCT r.id) AS cnt
            FROM reports r
            JOIN report_keywords_association rk ON rk.report_id = r.id
            JOIN keywords k ON k.id = rk.keyword_id
            WHERE {BASE_FILTER}
              AND {pub_date} >= :prior_start
              AND {pub_date} <= :prior_end
            GROUP BY k.keyword_text
        )
        SELECT
            COALESCE(recent.keyword, prior.keyword) AS keyword,
            COALESCE(recent.cnt, 0) AS recent_count,
            COALESCE(prior.cnt, 0) AS prior_count,
            COALESCE(recent.cnt, 0) - COALESCE(prior.cnt, 0) AS delta,
            CASE
                WHEN COALESCE(prior.cnt, 0) = 0 THEN NULL
                ELSE ROUND(
                    ((COALESCE(recent.cnt, 0)::numeric - prior.cnt) / prior.cnt) * 100, 1
                )
            END AS pct_change
        FROM recent
        FULL OUTER JOIN prior ON recent.keyword = prior.keyword
        WHERE COALESCE(recent.cnt, 0) + COALESCE(prior.cnt, 0) >= :min_count
        ORDER BY delta DESC, recent_count DESC, keyword ASC
        """
    )
    return _execute_with_trace(
        db_session,
        sql,
        {
            "recent_start": recent_start,
            "recent_end": recent_end,
            "prior_start": prior_start,
            "prior_end": prior_end,
            "min_count": min_count,
        },
    )


def query_keyword_severity_correlation(
    db_session,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    min_severity: int = 7,
    limit: int = 15,
) -> dict:
    pub_date = _publication_date_expr("r")
    params = {"min_severity": min_severity, "limit": limit}
    clauses = [BASE_FILTER, "f.severity_score >= :min_severity"]

    if start_date:
        clauses.append(f"{pub_date} >= :start_date")
        params["start_date"] = start_date
    if end_date:
        clauses.append(f"{pub_date} <= :end_date")
        params["end_date"] = end_date

    sql = text(
        f"""
        WITH severe_reports AS (
            SELECT DISTINCT r.id, r.report_title, r.state, {pub_date} AS publication_date
            FROM reports r
            JOIN findings f ON f.report_id = r.id
            WHERE {' AND '.join(clauses)}
        ),
        severe_keywords AS (
            SELECT sr.id AS report_id, sr.report_title, k.keyword_text
            FROM severe_reports sr
            JOIN report_keywords_association rk ON rk.report_id = sr.id
            JOIN keywords k ON k.id = rk.keyword_id
        )
        SELECT
            a.keyword_text AS keyword_1,
            b.keyword_text AS keyword_2,
            COUNT(DISTINCT a.report_id) AS co_occurrence_count,
            ARRAY_AGG(DISTINCT a.report_id) AS report_ids,
            ARRAY_AGG(DISTINCT a.report_title) AS report_titles
        FROM severe_keywords a
        JOIN severe_keywords b
          ON a.report_id = b.report_id
         AND a.keyword_text < b.keyword_text
        GROUP BY a.keyword_text, b.keyword_text
        HAVING COUNT(DISTINCT a.report_id) >= 2
        ORDER BY co_occurrence_count DESC, keyword_1 ASC, keyword_2 ASC
        LIMIT :limit
        """
    )
    return _execute_with_trace(db_session, sql, params)


def query_federal_vs_state(
    db_session,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> dict:
    pub_date = _publication_date_expr("r")
    clauses = [BASE_FILTER]
    params = {}

    if start_date:
        clauses.append(f"{pub_date} >= :start_date")
        params["start_date"] = start_date
    if end_date:
        clauses.append(f"{pub_date} <= :end_date")
        params["end_date"] = end_date

    sql = text(
        f"""
        WITH categorized AS (
            SELECT
                r.id, r.report_title, r.state, r.audit_organization,
                CASE
                    WHEN r.audit_organization ILIKE '%%OIG%%'
                      OR r.audit_organization ILIKE '%%GAO%%'
                      OR r.audit_organization ILIKE '%%CMS%%'
                      OR r.audit_organization ILIKE '%%HHS%%'
                    THEN 'federal'
                    ELSE 'state'
                END AS source_type
            FROM reports r
            WHERE {' AND '.join(clauses)}
        ),
        stats AS (
            SELECT
                c.source_type,
                COUNT(DISTINCT c.id) AS report_count,
                COUNT(DISTINCT f.id) AS total_findings,
                COUNT(DISTINCT rec.id) AS total_recommendations,
                ROUND(
                    COUNT(DISTINCT f.id)::numeric / NULLIF(COUNT(DISTINCT c.id), 0), 1
                ) AS avg_findings_per_report,
                ROUND(
                    COUNT(DISTINCT rec.id)::numeric / NULLIF(COUNT(DISTINCT c.id), 0), 1
                ) AS avg_recs_per_report,
                ROUND(AVG(f.severity_score) FILTER (WHERE f.severity_score IS NOT NULL), 1) AS avg_severity,
                MAX(f.severity_score) AS max_severity
            FROM categorized c
            LEFT JOIN findings f ON f.report_id = c.id
            LEFT JOIN recommendations rec ON rec.report_id = c.id
            GROUP BY c.source_type
        ),
        top_keywords AS (
            SELECT
                c.source_type, k.keyword_text,
                COUNT(DISTINCT c.id) AS keyword_count,
                ROW_NUMBER() OVER (
                    PARTITION BY c.source_type ORDER BY COUNT(DISTINCT c.id) DESC
                ) AS rn
            FROM categorized c
            JOIN report_keywords_association rk ON rk.report_id = c.id
            JOIN keywords k ON k.id = rk.keyword_id
            GROUP BY c.source_type, k.keyword_text
        ),
        top_categories AS (
            SELECT
                c.source_type,
                rec.category,
                COUNT(*) AS cat_count,
                ROW_NUMBER() OVER (
                    PARTITION BY c.source_type ORDER BY COUNT(*) DESC
                ) AS rn
            FROM categorized c
            JOIN recommendations rec ON rec.report_id = c.id
            WHERE rec.category IS NOT NULL
            GROUP BY c.source_type, rec.category
        )
        SELECT
            s.source_type,
            s.report_count,
            s.total_findings,
            s.total_recommendations,
            s.avg_findings_per_report,
            s.avg_recs_per_report,
            s.avg_severity,
            s.max_severity,
            ARRAY(
                SELECT tk.keyword_text || ' (' || tk.keyword_count || ')'
                FROM top_keywords tk
                WHERE tk.source_type = s.source_type AND tk.rn <= 10
            ) AS top_keywords,
            ARRAY(
                SELECT tc.category || ' (' || tc.cat_count || ')'
                FROM top_categories tc
                WHERE tc.source_type = s.source_type AND tc.rn <= 8
            ) AS top_rec_categories
        FROM stats s
        ORDER BY s.source_type
        """
    )
    return _execute_with_trace(db_session, sql, params)


def query_significant_findings(
    db_session,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    min_severity: int = 5,
    limit: int = 25,
) -> dict:
    pub_date = _publication_date_expr("r")
    clauses = [BASE_FILTER, "f.severity_score >= :min_severity"]
    params = {"min_severity": min_severity, "limit": limit}

    if start_date:
        clauses.append(f"{pub_date} >= :start_date")
        params["start_date"] = start_date
    if end_date:
        clauses.append(f"{pub_date} <= :end_date")
        params["end_date"] = end_date

    sql = text(
        f"""
        SELECT
            f.id AS finding_id,
            f.finding_text,
            f.severity_score,
            f.severity_label,
            f.extracted_amount_cents,
            f.amount_qualifier,
            r.id AS report_id,
            r.report_title,
            r.state,
            r.audit_organization,
            {pub_date} AS publication_date,
            ARRAY(
                SELECT k.keyword_text
                FROM report_keywords_association rk
                JOIN keywords k ON k.id = rk.keyword_id
                WHERE rk.report_id = r.id
            ) AS keywords
        FROM findings f
        JOIN reports r ON r.id = f.report_id
        WHERE {' AND '.join(clauses)}
        ORDER BY
            f.severity_score DESC NULLS LAST,
            f.extracted_amount_cents DESC NULLS LAST,
            {pub_date} DESC,
            f.id DESC
        LIMIT :limit
        """
    )
    return _execute_with_trace(db_session, sql, params)


def query_reports_filtered(
    db_session,
    states: Optional[List[str]] = None,
    keywords: Optional[List[str]] = None,
    source_type: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    search_text: Optional[str] = None,
    limit: int = 50,
) -> dict:
    """General-purpose report search with filter support."""
    pub_date = _publication_date_expr("r")
    clauses = [BASE_FILTER, _source_type_clause(source_type, "r")]
    params = {"limit": limit}

    if start_date:
        clauses.append(f"{pub_date} >= :start_date")
        params["start_date"] = start_date
    if end_date:
        clauses.append(f"{pub_date} <= :end_date")
        params["end_date"] = end_date
    if states:
        clauses.append("r.state = ANY(:states)")
        params["states"] = states
    if keywords:
        clauses.append(
            """
            EXISTS (
                SELECT 1
                FROM report_keywords_association rk
                JOIN keywords k ON k.id = rk.keyword_id
                WHERE rk.report_id = r.id
                  AND k.keyword_text = ANY(:keywords)
            )
            """
        )
        params["keywords"] = keywords
    if search_text:
        params["search_text"] = search_text
        params["search_like"] = f"%{search_text}%"
        clauses.append(
            """
            (
                r.report_title ILIKE :search_like
                OR r.overall_conclusion ILIKE :search_like
                OR r.llm_insight ILIKE :search_like
                OR EXISTS (
                    SELECT 1
                    FROM findings f_search
                    WHERE f_search.report_id = r.id
                      AND (
                        f_search.finding_search @@ plainto_tsquery('english', :search_text)
                        OR f_search.finding_text ILIKE :search_like
                      )
                )
            )
            """
        )

    sql = text(
        f"""
        SELECT
            r.id,
            r.report_title,
            r.state,
            r.audit_organization,
            {pub_date} AS publication_date,
            r.overall_conclusion,
            r.llm_insight,
            (SELECT COUNT(*) FROM findings f WHERE f.report_id = r.id) AS finding_count,
            (SELECT COUNT(*) FROM recommendations rec WHERE rec.report_id = r.id) AS rec_count,
            (SELECT MAX(f2.severity_score) FROM findings f2 WHERE f2.report_id = r.id) AS max_severity,
            ARRAY(
                SELECT k2.keyword_text
                FROM report_keywords_association rk2
                JOIN keywords k2 ON k2.id = rk2.keyword_id
                WHERE rk2.report_id = r.id
            ) AS keywords
        FROM reports r
        WHERE {' AND '.join(clauses)}
        ORDER BY {pub_date} DESC, r.id DESC
        LIMIT :limit
        """
    )
    return _execute_with_trace(db_session, sql, params)


def query_full_context(
    db_session,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    source_type: Optional[str] = None,
) -> dict:
    pub_date = _publication_date_expr("r")
    clauses = [BASE_FILTER, _source_type_clause(source_type, "r")]
    params = {}

    if start_date:
        clauses.append(f"{pub_date} >= :start_date")
        params["start_date"] = start_date
    if end_date:
        clauses.append(f"{pub_date} <= :end_date")
        params["end_date"] = end_date

    sql = text(
        f"""
        SELECT
            r.id,
            r.report_title,
            r.state,
            r.audit_organization,
            {pub_date} AS publication_date,
            r.overall_conclusion,
            r.llm_insight,
            (SELECT MAX(f.severity_score) FROM findings f WHERE f.report_id = r.id) AS max_severity
        FROM reports r
        WHERE {' AND '.join(clauses)}
        ORDER BY {pub_date} DESC, r.id DESC
        """
    )
    return _execute_with_trace(db_session, sql, params)
