"""
LLM-based severity scoring for findings.
"""
from __future__ import annotations

import os
import json
import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional

import instructor
from instructor import Mode
from openai import OpenAI
from pydantic import BaseModel, Field, field_validator

from models import Finding, Report

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gpt-5-mini"
DEFAULT_CONFIDENCE_THRESHOLD = 0.75
DEFAULT_BATCH_SIZE = 25
DEFAULT_SEVERITY_VERSION = 1

SEVERITY_LABELS = {
    "informational",
    "area_for_improvement",
    "deficiency",
    "noncompliance",
    "questioned_costs",
    "significant_deficiency",
    "material_noncompliance",
    "material_weakness",
    "adverse_opinion",
}


class FindingSeverityResult(BaseModel):
    finding_id: int
    severity_score: int = Field(ge=0, le=10)
    severity_label: str
    severity_reason: str = Field(min_length=12, max_length=800)
    severity_confidence: float = Field(ge=0, le=1)

    @field_validator("severity_label")
    @classmethod
    def validate_label(cls, value: str) -> str:
        label = (value or "").strip().lower()
        if label not in SEVERITY_LABELS:
            raise ValueError(f"Unsupported severity_label: {value}")
        return label

    @field_validator("severity_reason")
    @classmethod
    def validate_reason(cls, value: str) -> str:
        cleaned = " ".join(value.split())
        if not cleaned:
            raise ValueError("severity_reason cannot be empty")
        return cleaned


class SeverityBatchResponse(BaseModel):
    findings: List[FindingSeverityResult]

    @field_validator("findings")
    @classmethod
    def validate_unique_ids(cls, value: List[FindingSeverityResult]) -> List[FindingSeverityResult]:
        ids = [item.finding_id for item in value]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate finding_id values in LLM output")
        return value


@dataclass
class SeverityScoringStats:
    report_id: int
    model: str
    scored_count: int = 0
    review_needed_count: int = 0
    batches: int = 0


class FindingsSeverityLLMService:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        max_batch_size: int = DEFAULT_BATCH_SIZE,
        severity_version: int = DEFAULT_SEVERITY_VERSION,
        api_key: Optional[str] = None,
    ):
        if confidence_threshold < 0 or confidence_threshold > 1:
            raise ValueError("confidence_threshold must be in [0, 1]")
        self.model = model
        self.confidence_threshold = confidence_threshold
        self.max_batch_size = max_batch_size
        self.severity_version = severity_version
        resolved_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not resolved_key:
            raise ValueError("OPENAI_API_KEY environment variable is required for severity scoring")
        self.client = instructor.patch(OpenAI(api_key=resolved_key), mode=Mode.TOOLS)

    def score_report(
        self,
        db_session,
        report: Report,
        finding_ids: Optional[List[int]] = None,
    ) -> SeverityScoringStats:
        if report is None:
            raise ValueError("report is required")

        findings_query = db_session.query(Finding).filter(Finding.report_id == report.id)
        if finding_ids:
            findings_query = findings_query.filter(Finding.id.in_(finding_ids))
        findings = findings_query.order_by(Finding.id.asc()).all()
        if not findings:
            return SeverityScoringStats(report_id=report.id, model=self.model)

        context = self._build_context(report)
        stats = SeverityScoringStats(report_id=report.id, model=self.model)
        for batch in self._chunk_findings(findings):
            self._score_findings_recursive(context, batch, db_session, stats)
            stats.batches += 1
        return stats

    def _build_context(self, report: Report) -> Dict[str, object]:
        objectives = [obj.objective_text.strip() for obj in report.objectives if obj.objective_text]
        executive_summary_parts = [
            (report.overall_conclusion or "").strip(),
            (report.llm_insight or "").strip(),
            (report.potential_objective_summary or "").strip(),
        ]
        executive_summary = "\n".join([part for part in executive_summary_parts if part])
        publication_date = f"{report.publication_year:04d}-{report.publication_month:02d}-{(report.publication_day or 1):02d}"
        return {
            "report_id": report.id,
            "report_title": report.report_title,
            "audit_organization": report.audit_organization,
            "publication_date": publication_date,
            "state": report.state,
            "objectives": objectives,
            "executive_summary": executive_summary,
        }

    def _chunk_findings(self, findings: List[Finding]) -> List[List[Finding]]:
        if len(findings) <= self.max_batch_size:
            return [findings]
        return [
            findings[idx:idx + self.max_batch_size]
            for idx in range(0, len(findings), self.max_batch_size)
        ]

    def _score_findings_recursive(
        self,
        context: Dict[str, object],
        findings: List[Finding],
        db_session,
        stats: SeverityScoringStats,
    ) -> None:
        try:
            batch_response = self._score_batch(context, findings)
            self._apply_results(db_session, findings, batch_response, stats)
        except Exception as exc:
            if len(findings) == 1:
                raise ValueError(
                    f"Severity scoring failed for finding {findings[0].id}: {exc}"
                ) from exc
            mid = len(findings) // 2
            self._score_findings_recursive(context, findings[:mid], db_session, stats)
            self._score_findings_recursive(context, findings[mid:], db_session, stats)

    def _score_batch(
        self,
        context: Dict[str, object],
        findings: List[Finding],
    ) -> SeverityBatchResponse:
        findings_payload = [
            {
                "finding_id": finding.id,
                "finding_text": finding.finding_text,
            }
            for finding in findings
        ]
        system_prompt = (
            "You are a Medicaid audit severity classification expert. "
            "Classify each finding independently using only provided context. "
            "Be conservative and avoid overstating severity. "
            "Do not infer missing dollar amounts or unsupported conclusions. "
            "Return one classification per finding_id."
        )
        user_prompt = {
            "task": "Assign severity for each finding",
            "severity_scale": {
                "10": ["material_weakness", "adverse_opinion"],
                "9": "material_noncompliance",
                "7": "significant_deficiency",
                "6": "questioned_costs",
                "5": "noncompliance",
                "4": "deficiency",
                "2": "area_for_improvement",
                "0": "informational",
            },
            "report_context": context,
            "findings": findings_payload,
            "requirements": [
                "Use the full report context and each finding text.",
                "Provide exactly one best severity label and score per finding.",
                "severity_label must be exactly one of: "
                + ", ".join(sorted(SEVERITY_LABELS))
                + " (a single label, never a combination).",
                "Provide evidence-based rationale grounded in supplied text only.",
                "If unsure, lower confidence and use conservative score.",
            ],
        }
        return self.client.chat.completions.create(
            model=self.model,
            response_model=SeverityBatchResponse,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(user_prompt, ensure_ascii=True)},
            ],
        )

    def _apply_results(
        self,
        db_session,
        findings: List[Finding],
        batch_response: SeverityBatchResponse,
        stats: SeverityScoringStats,
    ) -> None:
        by_id = {item.finding_id: item for item in batch_response.findings}
        expected_ids = {finding.id for finding in findings}
        missing = expected_ids - set(by_id.keys())
        extras = set(by_id.keys()) - expected_ids
        if missing:
            raise ValueError(f"Missing classifications for finding ids: {sorted(missing)}")
        if extras:
            raise ValueError(f"Unexpected classifications for finding ids: {sorted(extras)}")

        now = datetime.utcnow()
        for finding in findings:
            result = by_id[finding.id]
            finding.severity_score = result.severity_score
            finding.severity_label = result.severity_label
            finding.severity_reason = result.severity_reason
            finding.severity_confidence = result.severity_confidence
            finding.severity_method = "llm"
            finding.severity_model = self.model
            finding.severity_version = self.severity_version
            finding.severity_scored_at = now
            finding.severity_needs_review = result.severity_confidence < self.confidence_threshold
            if finding.severity_needs_review:
                stats.review_needed_count += 1
            stats.scored_count += 1
            db_session.add(finding)


def mark_findings_for_manual_review(findings: List[Finding], reason: str) -> None:
    now = datetime.utcnow()
    reason_text = f"Severity scoring unavailable: {reason}"
    for finding in findings:
        finding.severity_needs_review = True
        finding.severity_method = "manual"
        finding.severity_reason = reason_text
        finding.severity_scored_at = now
        finding.severity_confidence = 0.0
