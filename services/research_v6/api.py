"""Request handling helpers for Research Agent v6."""
from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from .config import is_research_agent_v6_enabled
from .orchestrator import ResearchAgentV6Orchestrator
from .types import ResearchV6Request

_ALLOWED_FIELDS = {"query"}
_REMOVED_FIELDS = {"report_mode", "user_filters", "debug"}


def handle_research_v6_request(
    *,
    payload: dict[str, Any],
    db_session,
    orchestrator: ResearchAgentV6Orchestrator | None = None,
    feature_enabled: bool | None = None,
) -> tuple[dict[str, Any], int]:
    enabled = is_research_agent_v6_enabled() if feature_enabled is None else feature_enabled
    if not enabled:
        return {
            "error": "Research Agent v6 is disabled. Set RESEARCH_AGENT_V6_ENABLED=true to enable.",
            "feature_flag": "RESEARCH_AGENT_V6_ENABLED",
        }, 403

    payload = payload or {}
    if not isinstance(payload, dict):
        return {"error": "Request body must be a JSON object."}, 400

    unsupported_fields = sorted(set(payload.keys()) - _ALLOWED_FIELDS)
    if unsupported_fields:
        removed = sorted(field for field in unsupported_fields if field in _REMOVED_FIELDS)
        if removed:
            return {
                "error": (
                    "Unsupported field(s) for /api/research/v6/ask: "
                    + ", ".join(removed)
                    + ". This endpoint accepts only 'query'."
                )
            }, 400
        return {
            "error": (
                "Unknown field(s): "
                + ", ".join(unsupported_fields)
                + ". This endpoint accepts only 'query'."
            )
        }, 400

    query = (payload.get("query") or "").strip()
    if not query:
        return {"error": "Field 'query' is required."}, 400

    try:
        request_obj = ResearchV6Request(query=query)
    except ValidationError as exc:
        errors = exc.errors()
        message = errors[0]["msg"] if errors else "Invalid request payload."
        return {"error": message}, 400

    runtime = orchestrator or ResearchAgentV6Orchestrator()
    result = runtime.run(db_session, request_obj)

    body: dict[str, Any] = {
        "correlation_id": result.correlation_id,
        "report_markdown_public": result.report_markdown_public,
        "eval_comments_markdown": result.eval_comments_markdown,
        "citations": [item.model_dump() for item in result.citations],
        "executed_queries": [
            {
                "query_id": item.query_id,
                "task_id": item.task_id,
                "attempt_index": item.attempt_index,
                "skill_name": item.skill_name,
                "status": item.status,
                "row_count": item.row_count,
                "duration_ms": item.duration_ms,
                "truncated": item.truncated,
                "error": item.error,
            }
            for item in result.executed_queries
        ],
        "limitations": result.limitations,
        "status": result.status,
        "latency_ms": result.latency_ms,
    }

    status_code = 200 if result.status == "completed" else 206 if result.status == "partial" else 500
    return body, status_code
