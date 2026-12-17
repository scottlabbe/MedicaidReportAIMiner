"""Configuration for the isolated research reporting runtime."""
from __future__ import annotations

import os
from dataclasses import dataclass


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class ResearchAgentConfig:
    """Runtime limits; none of these settings affect report ingestion."""

    enabled: bool = _env_bool(
        "RESEARCH_AGENT_SIMPLIFIED_ENABLED",
        _env_bool("RESEARCH_AGENT_V6_ENABLED", False),
    )
    # Opt-in because enabling this sends the reduced evidence bundle to OpenAI.
    use_llm_writer: bool = _env_bool("RESEARCH_AGENT_USE_LLM_WRITER", False)
    writer_model: str = os.environ.get("RESEARCH_AGENT_WRITER_MODEL", "gpt-5-mini")
    statement_timeout_ms: int = int(
        os.environ.get("RESEARCH_AGENT_STATEMENT_TIMEOUT_MS", "30000")
    )
    report_limit: int = int(os.environ.get("RESEARCH_AGENT_REPORT_LIMIT", "25"))
    evidence_limit: int = int(os.environ.get("RESEARCH_AGENT_EVIDENCE_LIMIT", "500"))
    max_themes: int = int(os.environ.get("RESEARCH_AGENT_MAX_THEMES", "5"))
    min_long_report_words: int = int(
        os.environ.get("RESEARCH_AGENT_MIN_LONG_REPORT_WORDS", "900")
    )
    max_report_words: int = int(os.environ.get("RESEARCH_AGENT_MAX_REPORT_WORDS", "2000"))
    max_scope_note_words: int = int(
        os.environ.get("RESEARCH_AGENT_MAX_SCOPE_NOTE_WORDS", "80")
    )
    max_caveat_phrases: int = int(
        os.environ.get("RESEARCH_AGENT_MAX_CAVEAT_PHRASES", "2")
    )
    persist_artifacts: bool = _env_bool("RESEARCH_AGENT_PERSIST_ARTIFACTS", True)
    artifact_root: str = os.environ.get(
        "RESEARCH_AGENT_ARTIFACT_ROOT", "memory/research_agent/runs"
    )


def is_research_agent_enabled() -> bool:
    return ResearchAgentConfig().enabled
