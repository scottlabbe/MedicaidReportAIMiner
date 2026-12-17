"""Isolated API routes for the simplified, read-only research agent."""
from __future__ import annotations

from flask import Blueprint, jsonify, request
from pydantic import ValidationError
from sqlalchemy.orm import sessionmaker

from app import db
from services.research_agent import ResearchAgentConfig, ResearchAgentService, ResearchRequest


research_bp = Blueprint("research_agent", __name__)


def _build_service(config: ResearchAgentConfig) -> ResearchAgentService:
    # A real SQLAlchemy Session is created per retrieval. This deliberately
    # avoids sharing Flask's scoped session across research queries.
    research_session_factory = sessionmaker(
        bind=db.engine,
        expire_on_commit=False,
    )
    return ResearchAgentService(
        session_factory=research_session_factory,
        config=config,
    )


@research_bp.route("/api/research/v6/ask", methods=["POST"])
@research_bp.route("/api/research/ask", methods=["POST"])
def research_ask():
    """Create a readable report from active, visible database evidence."""
    config = ResearchAgentConfig()
    if not config.enabled:
        return jsonify(
            {
                "error": (
                    "Research Agent is disabled. Set "
                    "RESEARCH_AGENT_SIMPLIFIED_ENABLED=true to enable it."
                ),
                "feature_flag": "RESEARCH_AGENT_SIMPLIFIED_ENABLED",
            }
        ), 403

    payload = request.get_json(silent=True) or {}
    try:
        research_request = ResearchRequest.model_validate(payload)
    except ValidationError as exc:
        errors = exc.errors()
        message = errors[0].get("msg", "Invalid request") if errors else "Invalid request"
        return jsonify({"error": message}), 400

    result = _build_service(config).run(research_request)
    body = {
        "correlation_id": result.correlation_id,
        "status": result.status,
        "report_markdown_public": result.report_markdown_public,
        "message_markdown": result.message_markdown,
        "citations": [item.model_dump(mode="json") for item in result.citations],
        "quality": result.quality.model_dump(mode="json"),
        "latency_ms": result.latency_ms,
    }
    if research_request.debug:
        body["diagnostics"] = result.diagnostics

    status_code = 503 if result.status == "failed" else 200
    return jsonify(body), status_code
