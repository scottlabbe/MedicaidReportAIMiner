"""Typed contracts for Research Agent v6 PRD runtime."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class ResearchV6Request(BaseModel):
    query: str = Field(min_length=3)

    @field_validator("query")
    @classmethod
    def _normalize_query(cls, value: str) -> str:
        normalized = value.strip()
        if len(normalized) < 3:
            raise ValueError("query must contain at least 3 non-whitespace characters")
        return normalized


class PlannerTask(BaseModel):
    task_id: str
    description: str = Field(min_length=5)
    data_need: str = Field(min_length=5)
    status: Literal["pending", "in_progress", "complete", "skipped"] = "pending"
    notes: str | None = None
    depends_on: list[str] = Field(default_factory=list)


class PlannerIterationOutput(BaseModel):
    status: Literal["in_progress", "complete", "incomplete"] = "in_progress"
    research_plan_markdown: str
    new_findings_markdown: str = ""
    tasks: list[PlannerTask] = Field(default_factory=list)
    completion_reason: str | None = None


class SQLQueryAttempt(BaseModel):
    query_id: str
    task_id: str
    attempt_index: int = Field(ge=1)
    skill_name: str | None = None
    sql: str
    status: Literal["ok", "error"] = "ok"
    row_count: int = Field(default=0, ge=0)
    duration_ms: int = Field(default=0, ge=0)
    truncated: bool = False
    error: str | None = None
    error_class: str | None = None
    sql_fingerprint: str | None = None
    recovery_action: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class CitationItem(BaseModel):
    citation_id: str
    task_id: str
    report_id: int
    report_title: str
    state: str | None = None
    publication_date: str | None = None
    audit_organization: str | None = None


class CostUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0


class ResearchV6RunResult(BaseModel):
    correlation_id: str
    status: Literal["completed", "partial", "failed"]
    iterations_used: int = 0
    workspace_dir: str
    output_paths: dict[str, str] = Field(default_factory=dict)
    report_markdown_public: str = ""
    eval_comments_markdown: str = ""
    citations: list[CitationItem] = Field(default_factory=list)
    executed_queries: list[SQLQueryAttempt] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    latency_ms: int = 0
    cost_usage: dict[str, CostUsage] = Field(default_factory=dict)
    trace_events: list[dict[str, Any]] = Field(default_factory=list)


class ResearchV6Response(BaseModel):
    correlation_id: str
    report_markdown_public: str
    eval_comments_markdown: str = ""
    citations: list[CitationItem] = Field(default_factory=list)
    executed_queries: list[SQLQueryAttempt] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    status: Literal["completed", "partial", "failed"]
    latency_ms: int = Field(ge=0)
