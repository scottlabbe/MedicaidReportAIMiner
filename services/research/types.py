"""Shared data contracts for Research Agent v3 orchestration."""
from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, model_validator


class ToolName(str, Enum):
    recommendation_categories = "recommendation_categories"
    theme_trends = "theme_trends"
    keyword_severity_correlation = "keyword_severity_correlation"
    federal_vs_state = "federal_vs_state"
    significant_findings = "significant_findings"
    reports_filtered = "reports_filtered"
    full_context = "full_context"


class ResearchRequest(BaseModel):
    query: str = Field(min_length=3)
    user_filters: dict[str, Any] | None = None
    mode: Literal["answer", "explore"] = "answer"
    max_steps: int = Field(default=10, ge=1, le=25)
    debug: bool = False


class PlannedStep(BaseModel):
    tool_name: ToolName
    params: dict[str, Any] = Field(default_factory=dict)
    purpose: str = Field(min_length=3)
    expected_signal: str = Field(min_length=3)


class ResearchPlan(BaseModel):
    intent: str = Field(min_length=2)
    confidence: float = Field(ge=0, le=1)
    needs_clarification: bool = False
    clarification_questions: list[str] = Field(default_factory=list, max_length=2)
    assumptions: list[str] = Field(default_factory=list)
    research_questions: list[str] = Field(default_factory=list, min_length=1)
    steps: list[PlannedStep] = Field(default_factory=list)
    success_criteria: list[str] = Field(default_factory=list)


class EvidenceItem(BaseModel):
    evidence_id: str
    tool_name: ToolName
    tool_params: dict[str, Any]
    row_count: int
    result_preview: list[dict[str, Any]]
    sql_template: Optional[str] = None
    sql_params: dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None


class Citation(BaseModel):
    claim_id: str
    evidence_id: str
    support_level: Literal["direct", "inferred"] = "direct"


class FinalAnswer(BaseModel):
    answer_markdown: str
    key_findings: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    follow_up_questions: list[str] = Field(default_factory=list)


class VerifierIssue(BaseModel):
    claim_id: str
    reason: str


class VerifierResult(BaseModel):
    approved: bool
    issues: list[VerifierIssue] = Field(default_factory=list)


class AgentResponse(BaseModel):
    correlation_id: str
    request: ResearchRequest
    plan: ResearchPlan
    evidence: list[EvidenceItem] = Field(default_factory=list)
    answer: FinalAnswer
    verifier: VerifierResult

    @model_validator(mode="after")
    def ensure_verifier_match(self) -> "AgentResponse":
        if self.verifier.approved:
            return self
        if not self.verifier.issues:
            raise ValueError("Verifier rejected response without issues")
        return self
