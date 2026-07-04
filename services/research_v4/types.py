"""Typed contracts for Research Agent v4."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class ResearchV4Request(BaseModel):
    query: str = Field(min_length=3)
    report_mode: Literal["brief", "deep"]
    report_style: Literal["technical", "narrative"] = "narrative"
    include_appendix: bool = True
    user_filters: dict[str, Any] | None = None
    max_subquestions: int = Field(default=3, ge=1, le=3)
    debug: bool = False


class PlannedSubQuestion(BaseModel):
    subquestion_id: str
    hypothesis: str = Field(min_length=5)
    question: str = Field(min_length=5)
    priority: int = Field(ge=1, le=3)
    intended_signal: str = Field(min_length=3)
    expected_metric_types: list[str] = Field(default_factory=list)
    initial_confidence_target: float = Field(default=0.72, ge=0, le=1)


class PlanOutput(BaseModel):
    intent: str
    subquestions: list[PlannedSubQuestion] = Field(min_length=3, max_length=3)


class SQLCheckResult(BaseModel):
    approved: bool
    normalized_sql: str | None = None
    reasons: list[str] = Field(default_factory=list)
    inferred_tables: list[str] = Field(default_factory=list)


class SQLAttemptResult(BaseModel):
    attempt_id: str
    subquestion_id: str
    round_index: int
    attempt_index: int
    generated_sql: str
    normalized_sql: str | None = None
    sql_params: dict[str, Any] = Field(default_factory=dict)
    approved_by_sql_checker: bool = False
    sql_checker_reasons: list[str] = Field(default_factory=list)
    inferred_tables: list[str] = Field(default_factory=list)
    duration_ms: int | None = None
    row_count: int = 0
    sample_rows: list[dict[str, Any]] = Field(default_factory=list)
    error: str | None = None
    created_at: datetime = Field(default_factory=datetime.utcnow)


class FollowupItem(BaseModel):
    subquestion_id: str
    round_index: int
    question: str
    rationale: str
    answer_summary: str | None = None
    linked_attempt_ids: list[str] = Field(default_factory=list)


class VerifierRubric(BaseModel):
    relevance: float = Field(ge=0, le=1)
    completeness: float = Field(ge=0, le=1)
    data_quality: float = Field(ge=0, le=1)
    consistency: float = Field(ge=0, le=1)


class VerifierResult(BaseModel):
    approved: bool
    confidence: float = Field(ge=0, le=1)
    rubric: VerifierRubric
    rationale: str
    missing_evidence: list[str] = Field(default_factory=list)


class SubQuestionResult(BaseModel):
    subquestion_id: str
    hypothesis: str
    question: str
    status: Literal["approved", "unresolved", "timeout", "failed"]
    confidence: float = Field(ge=0, le=1)
    verifier_approved: bool
    verifier_rationale: str
    evidence_summary: str
    key_points: list[str] = Field(default_factory=list)
    attempt_ids: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class CitationItem(BaseModel):
    citation_id: str
    subquestion_id: str
    report_id: int
    report_title: str
    audit_organization: str | None = None
    state: str | None = None
    publication_date: str | None = None
    original_report_source_url: str | None = None


class QuoteItem(BaseModel):
    quote_id: str
    citation_id: str
    subquestion_id: str
    text: str = Field(min_length=1)
    speaker_or_source: str | None = None
    location_hint: str | None = None


class ClaimSupportItem(BaseModel):
    claim_id: str
    subquestion_id: str
    claim_text: str = Field(min_length=3)
    citation_ids: list[str] = Field(default_factory=list)
    quote_ids: list[str] = Field(default_factory=list)


class SynthesizedReport(BaseModel):
    report_markdown: str
    public_report_markdown: str = ""
    appendix_markdown: str = ""
    key_findings: list[str] = Field(default_factory=list)
    recommended_actions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    citations: list[CitationItem] = Field(default_factory=list)
    quotes: list[QuoteItem] = Field(default_factory=list)
    claim_support: list[ClaimSupportItem] = Field(default_factory=list)


class ResearchV4Response(BaseModel):
    correlation_id: str
    report_markdown: str
    report_markdown_public: str = ""
    report_appendix_markdown: str = ""
    subquestion_results: list[SubQuestionResult] = Field(default_factory=list)
    overall_confidence: float = Field(ge=0, le=1)
    limitations: list[str] = Field(default_factory=list)
    trace_summary: dict[str, Any] = Field(default_factory=dict)
    citations: list[CitationItem] = Field(default_factory=list)
    quotes: list[QuoteItem] = Field(default_factory=list)
    claim_support: list[ClaimSupportItem] = Field(default_factory=list)

    @field_validator("subquestion_results")
    @classmethod
    def ensure_subquestion_count(cls, value: list[SubQuestionResult]) -> list[SubQuestionResult]:
        if len(value) > 3:
            raise ValueError("subquestion_results cannot exceed 3")
        return value

    @model_validator(mode="after")
    def ensure_markdown_alias(self) -> "ResearchV4Response":
        if self.report_markdown_public and not self.report_markdown:
            self.report_markdown = self.report_markdown_public
        if self.report_markdown and not self.report_markdown_public:
            self.report_markdown_public = self.report_markdown
        return self


class RunTraceEvent(BaseModel):
    event_type: str
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=datetime.utcnow)
