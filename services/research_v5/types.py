"""Typed contracts for Research Agent v5."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class ResearchV5Request(BaseModel):
    query: str = Field(min_length=3)
    report_mode: Literal["brief", "deep"]
    include_appendix: bool = True
    user_filters: dict[str, Any] | None = None
    debug: bool = False


class PlannedQuestion(BaseModel):
    question_id: str
    hypothesis: str = Field(min_length=5)
    question: str = Field(min_length=5)
    intended_signal: str = Field(min_length=3)


class PlanOutput(BaseModel):
    intent: str
    questions: list[PlannedQuestion] = Field(min_length=3, max_length=3)


class ResearchTask(BaseModel):
    task_id: str
    parent_task_id: str | None = None
    depends_on: list[str] = Field(default_factory=list)
    task_kind: Literal["discovery", "extraction", "analysis", "citation"] = "analysis"
    status: Literal[
        "pending",
        "running",
        "completed",
        "failed",
        "skipped",
        "skipped_dependency",
        "skipped_budget",
        "skipped_time",
    ] = "pending"
    priority: int = Field(default=3, ge=1, le=5)
    question: str = Field(min_length=5)
    rationale: str = Field(min_length=3)
    coverage_dimension: Literal[
        "trend",
        "source",
        "findings",
        "severity",
        "financial",
        "recency",
        "geography",
        "general",
    ] = "general"
    sql_hypothesis: str | None = None


class TaskPlanOutput(BaseModel):
    intent: str
    tasks: list[ResearchTask] = Field(default_factory=list)
    stop_reason_candidate: str | None = None
    coverage_targets: list[str] = Field(default_factory=list)


class TaskReflectionOutput(BaseModel):
    task_id: str
    answered: bool
    relevance_score: float = Field(ge=0, le=100)
    evidence_summary: str
    missing_evidence: list[str] = Field(default_factory=list)
    followup_tasks: list[ResearchTask] = Field(default_factory=list)


class CoverageSnapshot(BaseModel):
    trend_coverage: float = Field(ge=0, le=1)
    source_coverage: float = Field(ge=0, le=1)
    findings_coverage: float = Field(ge=0, le=1)
    severity_coverage: float = Field(ge=0, le=1)
    financial_coverage: float = Field(ge=0, le=1)
    recency_coverage: float = Field(ge=0, le=1)
    geography_coverage: float = Field(ge=0, le=1)


class SQLTaskCandidate(BaseModel):
    sql: str = Field(min_length=5)
    sql_params: dict[str, Any] = Field(default_factory=dict)
    expected_signal: str = Field(min_length=3)
    rationale: str = Field(min_length=3)


class MatchedReportItem(BaseModel):
    report_id: int
    title: str
    state: str | None = None
    publication_date: str | None = None
    relevance_score: float = Field(ge=0, le=100)
    audit_organization: str | None = None
    original_report_source_url: str | None = None


class AttemptEvidenceItem(BaseModel):
    report_id: int
    chunk_id: str | None = None
    finding_id: int | None = None
    recommendation_id: int | None = None
    snippet: str
    source_type: Literal["chunk", "finding", "recommendation", "report"] = "report"


class QuestionAttemptResult(BaseModel):
    attempt_id: str
    question_id: str
    attempt_index: int
    query_variant: str
    relevance_score: float = Field(ge=0, le=100)
    row_count: int = Field(default=0, ge=0)
    matched_reports: list[MatchedReportItem] = Field(default_factory=list)
    evidence_items: list[AttemptEvidenceItem] = Field(default_factory=list)
    duration_ms: int | None = None
    error: str | None = None
    created_at: datetime = Field(default_factory=datetime.utcnow)


class QuestionResult(BaseModel):
    question_id: str
    hypothesis: str
    question: str
    status: Literal[
        "adequate_answered",
        "sparse_answered",
        "no_evidence",
        "timeout",
        "failed",
        "skipped_dependency",
        "skipped_budget",
        "skipped_time",
    ]
    best_relevance_score: float = Field(ge=0, le=100)
    observations: list[str] = Field(default_factory=list)
    matched_reports: list[MatchedReportItem] = Field(default_factory=list)
    attempt_ids: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class CitationItem(BaseModel):
    citation_id: str
    question_id: str
    report_id: int
    report_title: str
    audit_organization: str | None = None
    state: str | None = None
    publication_date: str | None = None
    original_report_source_url: str | None = None


class QuoteItem(BaseModel):
    quote_id: str
    citation_id: str
    question_id: str
    text: str = Field(min_length=1)
    location_hint: str | None = None


class ClaimSupportItem(BaseModel):
    claim_id: str
    question_id: str
    claim_text: str = Field(min_length=3)
    citation_ids: list[str] = Field(default_factory=list)
    quote_ids: list[str] = Field(default_factory=list)


class ReportSection(BaseModel):
    section_id: str
    title: str = Field(min_length=3)
    summary: str = Field(min_length=5)
    key_points: list[str] = Field(default_factory=list)
    related_question_ids: list[str] = Field(default_factory=list)
    citation_ids: list[str] = Field(default_factory=list)
    quote_ids: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0, le=1)


class ClaimAuditItem(BaseModel):
    claim_id: str
    section_id: str | None = None
    claim_text: str = Field(min_length=3)
    citation_ids: list[str] = Field(default_factory=list)
    quote_ids: list[str] = Field(default_factory=list)
    supported: bool = False
    support_score: float = Field(default=0.0, ge=0, le=1)
    rationale: str | None = None


class TaskDiagnosticItem(BaseModel):
    question_id: str
    task_kind: Literal["discovery", "extraction", "analysis", "citation"] = "analysis"
    status: str
    row_count: int = 0
    matched_report_count: int = 0
    citation_count: int = 0
    grounding_ratio: float = Field(default=0.0, ge=0, le=1)
    skip_reason: str | None = None
    error_class: Literal[
        "none",
        "sql_shape",
        "timeout",
        "transient",
        "db",
        "validation",
        "unknown",
    ] = "none"
    error_message: str | None = None


class GroundingStats(BaseModel):
    distinct_report_count: int = Field(default=0, ge=0)
    citation_count: int = Field(default=0, ge=0)
    grounding_ratio: float = Field(default=0.0, ge=0, le=1)


class LearningUpdates(BaseModel):
    applied_rules: list[str] = Field(default_factory=list)
    new_candidates: list[str] = Field(default_factory=list)
    promoted_rules: list[str] = Field(default_factory=list)


class RunMemoryPaths(BaseModel):
    manifest: str
    final_report_md: str
    final_report_json: str


class SynthesizedReport(BaseModel):
    report_markdown: str
    public_report_markdown: str = ""
    appendix_markdown: str = ""
    observations: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class ResearchV5Response(BaseModel):
    correlation_id: str
    report_markdown: str
    report_markdown_public: str = ""
    report_appendix_markdown: str = ""
    question_results: list[QuestionResult] = Field(default_factory=list)
    subquestion_results: list[dict[str, Any]] = Field(default_factory=list)
    report_band: Literal["none", "sparse", "adequate"]
    report_relevance_score: float = Field(ge=0, le=100)
    observations: list[str] = Field(default_factory=list)
    matched_reports: list[MatchedReportItem] = Field(default_factory=list)
    run_memory_paths: RunMemoryPaths
    learning_updates: LearningUpdates
    overall_confidence: float = Field(ge=0, le=1)
    limitations: list[str] = Field(default_factory=list)
    trace_summary: dict[str, Any] = Field(default_factory=dict)
    citations: list[CitationItem] = Field(default_factory=list)
    quotes: list[QuoteItem] = Field(default_factory=list)
    claim_support: list[ClaimSupportItem] = Field(default_factory=list)
    report_outline: list[str] = Field(default_factory=list)
    report_sections: list[ReportSection] = Field(default_factory=list)
    claim_audit: list[ClaimAuditItem] = Field(default_factory=list)
    grounding_warnings: list[str] = Field(default_factory=list)
    grounding_stats: GroundingStats = Field(default_factory=GroundingStats)
    task_diagnostics: list[TaskDiagnosticItem] = Field(default_factory=list)

    @field_validator("question_results")
    @classmethod
    def ensure_question_count(cls, value: list[QuestionResult]) -> list[QuestionResult]:
        if len(value) > 25:
            raise ValueError("question_results cannot exceed 25")
        return value

    @model_validator(mode="after")
    def ensure_markdown_alias(self) -> "ResearchV5Response":
        if self.report_markdown_public and not self.report_markdown:
            self.report_markdown = self.report_markdown_public
        if self.report_markdown and not self.report_markdown_public:
            self.report_markdown_public = self.report_markdown
        return self


class RunTraceEvent(BaseModel):
    event_type: str
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=datetime.utcnow)
