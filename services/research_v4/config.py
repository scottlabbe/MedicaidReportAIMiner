"""Configuration for Research Agent v4."""
from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class ResearchV4Config:
    planner_model: str = os.environ.get("RESEARCH_AGENT_V4_PLANNER_MODEL", "gpt-5-mini")
    sql_model: str = os.environ.get("RESEARCH_AGENT_V4_SQL_MODEL", "gpt-5-mini")
    verifier_model: str = os.environ.get("RESEARCH_AGENT_V4_VERIFIER_MODEL", "gpt-5-mini")
    synthesizer_model: str = os.environ.get("RESEARCH_AGENT_V4_SYNTH_MODEL", "gpt-5-mini")

    max_parallel_subquestions: int = int(os.environ.get("RESEARCH_AGENT_V4_MAX_PARALLEL", "3"))
    max_followup_rounds_per_subquestion: int = int(os.environ.get("RESEARCH_AGENT_V4_MAX_FOLLOWUPS", "2"))
    max_sql_attempts_per_round: int = int(os.environ.get("RESEARCH_AGENT_V4_MAX_SQL_ATTEMPTS", "2"))

    statement_timeout_ms: int = int(os.environ.get("RESEARCH_AGENT_V4_STATEMENT_TIMEOUT_MS", "15000"))
    row_limit_default: int = int(os.environ.get("RESEARCH_AGENT_V4_ROW_LIMIT_DEFAULT", "500"))
    row_limit_hard_max: int = int(os.environ.get("RESEARCH_AGENT_V4_ROW_LIMIT_HARD_MAX", "2000"))
    query_budget_per_subquestion_s: int = int(os.environ.get("RESEARCH_AGENT_V4_QUERY_BUDGET_S", "45"))
    global_run_budget_s: int = int(os.environ.get("RESEARCH_AGENT_V4_GLOBAL_BUDGET_S", "300"))

    min_answer_confidence: float = float(os.environ.get("RESEARCH_AGENT_V4_MIN_CONFIDENCE", "0.72"))
    narrative_reports_enabled: bool = (
        os.environ.get("RESEARCH_AGENT_V4_NARRATIVE_REPORTS", "true").strip().lower()
        in {"1", "true", "yes", "on"}
    )


def is_research_agent_v4_enabled() -> bool:
    raw = os.environ.get("RESEARCH_AGENT_V4_ENABLED")
    if raw is None:
        return False
    return raw.strip().lower() in {"1", "true", "yes", "on"}
