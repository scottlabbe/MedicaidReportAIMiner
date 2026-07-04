"""Dispatch and execution wrapper for research SQL query patterns."""
from . import query_patterns as qp

PREVIEW_LIMIT = 20

PATTERNS = {
    "recommendation_categories": qp.query_recommendation_categories,
    "theme_trends": qp.query_theme_trends,
    "keyword_severity_correlation": qp.query_keyword_severity_correlation,
    "federal_vs_state": qp.query_federal_vs_state,
    "significant_findings": qp.query_significant_findings,
    "reports_filtered": qp.query_reports_filtered,
    "full_context": qp.query_full_context,
}


def run_query(db_session, pattern_name: str, params: dict) -> dict:
    params = params or {}

    if pattern_name not in PATTERNS:
        return {
            "pattern": pattern_name,
            "params": params,
            "data": [],
            "row_count": 0,
            "error": f"Unknown pattern: {pattern_name}. Available: {list(PATTERNS.keys())}",
        }

    try:
        raw = PATTERNS[pattern_name](db_session, **params)
        if isinstance(raw, dict) and "rows" in raw:
            data = raw.get("rows") or []
            sql_template = raw.get("sql_template")
            sql_params = raw.get("sql_params") or {}
        else:
            # Backward compatibility for legacy query functions returning list[dict]
            data = raw or []
            sql_template = None
            sql_params = {}

        result_preview = data[:PREVIEW_LIMIT]
        return {
            "pattern": pattern_name,
            "params": params,
            "data": data,
            "row_count": len(data),
            "sql_template": sql_template,
            "sql_params": sql_params,
            "result_preview": result_preview,
            "error": None,
        }
    except Exception as exc:
        return {
            "pattern": pattern_name,
            "params": params,
            "data": [],
            "row_count": 0,
            "sql_template": None,
            "sql_params": {},
            "result_preview": [],
            "error": str(exc),
        }
