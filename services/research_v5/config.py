"""Configuration for Research Agent v5."""
from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class ResearchV5Config:
    llm_loop_enabled: bool = (
        os.environ.get("RESEARCH_AGENT_V5_LLM_LOOP", "false").strip().lower()
        in {"1", "true", "yes", "on"}
    )
    planner_model: str = os.environ.get("RESEARCH_AGENT_V5_PLANNER_MODEL", "gpt-5-mini")
    sql_model: str = os.environ.get("RESEARCH_AGENT_V5_SQL_MODEL", "gpt-5-mini")
    reflector_model: str = os.environ.get("RESEARCH_AGENT_V5_REFLECTOR_MODEL", "gpt-5-mini")
    writer_model: str = os.environ.get("RESEARCH_AGENT_V5_WRITER_MODEL", "gpt-5-mini")

    max_parallel_researchers: int = int(os.environ.get("RESEARCH_AGENT_V5_MAX_PARALLEL", "3"))
    max_retries_per_researcher: int = int(os.environ.get("RESEARCH_AGENT_V5_MAX_RETRIES", "3"))
    max_iterations: int = int(os.environ.get("RESEARCH_AGENT_V5_MAX_ITERATIONS", "5"))
    max_total_tasks: int = int(os.environ.get("RESEARCH_AGENT_V5_MAX_TOTAL_TASKS", "18"))
    global_run_budget_s: int = int(os.environ.get("RESEARCH_AGENT_V5_GLOBAL_BUDGET_S", "240"))
    per_task_budget_s: int = int(os.environ.get("RESEARCH_AGENT_V5_PER_TASK_BUDGET_S", "45"))

    adequate_threshold: float = float(os.environ.get("RESEARCH_AGENT_V5_ADEQUATE_THRESHOLD", "55"))
    sparse_threshold: float = float(os.environ.get("RESEARCH_AGENT_V5_SPARSE_THRESHOLD", "20"))

    budget_limit_usd: float = float(os.environ.get("RESEARCH_AGENT_V5_BUDGET_LIMIT_USD", "3.0"))
    estimate_planner_usd: float = float(os.environ.get("RESEARCH_AGENT_V5_ESTIMATE_PLANNER_USD", "0.02"))
    estimate_research_attempt_usd: float = float(os.environ.get("RESEARCH_AGENT_V5_ESTIMATE_RESEARCH_ATTEMPT_USD", "0.03"))
    estimate_reflection_usd: float = float(os.environ.get("RESEARCH_AGENT_V5_ESTIMATE_REFLECTION_USD", "0.02"))
    estimate_synthesizer_usd: float = float(os.environ.get("RESEARCH_AGENT_V5_ESTIMATE_SYNTH_USD", "0.03"))

    max_reports_per_attempt: int = int(os.environ.get("RESEARCH_AGENT_V5_MAX_REPORTS_PER_ATTEMPT", "6"))
    max_quotes_total: int = int(os.environ.get("RESEARCH_AGENT_V5_MAX_QUOTES_TOTAL", "6"))

    memory_root: str = os.environ.get("RESEARCH_AGENT_V5_MEMORY_ROOT", "memory/research_v5")


def is_research_agent_v5_enabled() -> bool:
    for env_key in ("RESEARCH_AGENT_V5_ENABLED", "RESEARCH_AGENT_V4_ENABLED"):
        raw = os.environ.get(env_key)
        if raw is not None:
            return raw.strip().lower() in {"1", "true", "yes", "on"}
    return False
