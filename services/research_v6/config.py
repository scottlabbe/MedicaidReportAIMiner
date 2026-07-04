"""Configuration for Research Agent v6 PRD runtime."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _default_path(*parts: str) -> str:
    return str(Path(__file__).resolve().parent.joinpath(*parts))


@dataclass(frozen=True)
class ResearchV6Config:
    planner_model: str = os.environ.get("RESEARCH_AGENT_V6_PLANNER_MODEL", "gpt-5-mini")
    sql_model: str = os.environ.get("RESEARCH_AGENT_V6_SQL_MODEL", "gpt-5-mini")
    analyst_model: str = os.environ.get("RESEARCH_AGENT_V6_ANALYST_MODEL", "gpt-5-mini")
    report_model: str = os.environ.get("RESEARCH_AGENT_V6_REPORT_MODEL", "gpt-5-mini")
    evaluator_model: str = os.environ.get("RESEARCH_AGENT_V6_EVALUATOR_MODEL", "gpt-5-mini")

    # Temporary defaults retained from prior v6 behavior.
    max_iterations: int = int(os.environ.get("RESEARCH_AGENT_V6_MAX_ITERATIONS", "3"))
    max_sql_retries: int = int(os.environ.get("RESEARCH_AGENT_V6_MAX_SQL_RETRIES", "2"))
    run_timeout_s: int = int(os.environ.get("RESEARCH_AGENT_V6_RUN_TIMEOUT_S", "180"))
    row_limit_default: int = int(os.environ.get("RESEARCH_AGENT_V6_ROW_LIMIT_DEFAULT", "200"))
    row_limit_hard_max: int = int(os.environ.get("RESEARCH_AGENT_V6_ROW_LIMIT_HARD_MAX", "200"))
    statement_timeout_ms: int = int(os.environ.get("RESEARCH_AGENT_V6_STATEMENT_TIMEOUT_MS", "30000"))

    workspace_root: str = os.environ.get("RESEARCH_AGENT_V6_WORKSPACE_ROOT", "memory/research_v6/runs")
    shared_context_path: str = os.environ.get(
        "RESEARCH_AGENT_V6_SHARED_CONTEXT_PATH",
        _default_path("shared_context.md"),
    )
    agents_root: str = os.environ.get(
        "RESEARCH_AGENT_V6_AGENTS_ROOT",
        _default_path("agents"),
    )
    sql_skills_root: str = os.environ.get(
        "RESEARCH_AGENT_V6_SQL_SKILLS_ROOT",
        _default_path("agents", "sql_agent", "skills"),
    )

    # Retained safety switch for local/offline tests.
    force_fallback_logic: bool = _env_bool("RESEARCH_AGENT_V6_FORCE_FALLBACK", False)


def is_research_agent_v6_enabled() -> bool:
    return _env_bool("RESEARCH_AGENT_V6_ENABLED", False)
