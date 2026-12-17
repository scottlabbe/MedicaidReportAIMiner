"""Typed contracts shared across research retrieval and reporting."""
from __future__ import annotations

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


ResearchDimension = Literal[
    "reports",
    "findings",
    "recommendations",
    "severity",
    "financial",
    "geography",
    "trend",
]
QueryFamily = Literal["reports", "findings", "recommendations"]
RunStatus = Literal[
    "complete",
    "partial_with_evidence",
    "insufficient_evidence",
    "failed",
]


class ResearchRequest(BaseModel):
    query: str = Field(min_length=3, max_length=4000)
    debug: bool = False

    @field_validator("query")
    @classmethod
    def normalize_query(cls, value: str) -> str:
        normalized = " ".join(value.split())
        if len(normalized) < 3:
            raise ValueError("query must contain at least 3 non-whitespace characters")
        return normalized


class ResearchIntent(BaseModel):
    original_question: str
    topic: str
    topic_terms: list[str] = Field(min_length=1)
    date_start: date | None = None
    date_end: date | None = None
    states: list[str] = Field(default_factory=list)
    requested_dimensions: list[ResearchDimension] = Field(default_factory=list)


class QuerySpec(BaseModel):
    query_id: str
    family: QueryFamily
    sql: str
    params: dict[str, Any] = Field(default_factory=dict)
    expanding_params: list[str] = Field(default_factory=list)


class QueryExecution(BaseModel):
    query_id: str
    family: QueryFamily
    ok: bool
    rows: list[dict[str, Any]] = Field(default_factory=list)
    row_count: int = 0
    duration_ms: int = 0
    error: str | None = None


class Citation(BaseModel):
    report_id: int
    report_title: str
    audit_organization: str | None = None
    state: str | None = None
    publication_date: str | None = None
    source_url: str | None = None


class EvidenceItem(BaseModel):
    evidence_id: str
    evidence_type: Literal["report", "finding", "recommendation", "metric"]
    report_id: int
    report_title: str
    text: str | None = None
    severity_score: int | None = None
    amount_dollars: float | None = None
    category: str | None = None


class ThemeSummary(BaseModel):
    theme_id: str
    title: str
    conclusion: str
    report_ids: list[int] = Field(default_factory=list)
    report_count: int = 0
    evidence_count: int = 0
    key_amounts: list[float] = Field(default_factory=list)
    supporting_evidence_ids: list[str] = Field(default_factory=list)
    confidence: Literal["strong", "moderate", "limited"] = "limited"


class EvidenceBundle(BaseModel):
    intent: ResearchIntent
    status: RunStatus
    themes: list[ThemeSummary] = Field(default_factory=list)
    evidence: list[EvidenceItem] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    scope_note: str | None = None
    diagnostics: dict[str, Any] = Field(default_factory=dict)


class QualityResult(BaseModel):
    passed: bool
    issues: list[str] = Field(default_factory=list)
    metrics: dict[str, int | float] = Field(default_factory=dict)


class ResearchRunResult(BaseModel):
    correlation_id: str
    status: RunStatus
    report_markdown_public: str = ""
    message_markdown: str = ""
    citations: list[Citation] = Field(default_factory=list)
    quality: QualityResult
    diagnostics: dict[str, Any] = Field(default_factory=dict)
    latency_ms: int = 0
