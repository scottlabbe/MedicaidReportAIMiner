# services/enrichment/categorize_llm.py
"""
LLM-based recommendation categorization and finding linking.

Categorizes each recommendation into a fixed taxonomy and, when the report's
findings are provided, links the recommendation to the finding that motivates
it (Recommendation.related_finding_id).
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import List, Optional

import instructor
from instructor import Mode
from openai import OpenAI
from pydantic import BaseModel, Field, field_validator

DEFAULT_MODEL = "gpt-5-mini"
DEFAULT_BATCH_SIZE = 30

ALLOWED_CATEGORIES = {
    "eligibility",
    "managed_care",
    "payments_claims",
    "provider_enrollment",
    "internal_controls",
    "oversight_monitoring",
    "fraud_abuse",
    "data_reporting",
    "policy_compliance",
    "other",
}


class RecommendationCategoryResult(BaseModel):
    recommendation_id: int
    category: str
    subcategory: str = Field(min_length=2)
    related_finding_id: Optional[int] = Field(
        None,
        description="ID of the provided finding that most directly motivates this "
                    "recommendation, or null if none clearly applies.")
    confidence: float = Field(ge=0, le=1)
    rationale: str = Field(min_length=10)

    @field_validator("category")
    @classmethod
    def validate_category(cls, value: str) -> str:
        normalized = (value or "").strip().lower()
        if normalized not in ALLOWED_CATEGORIES:
            raise ValueError(f"Unsupported category: {value}")
        return normalized

    @field_validator("subcategory")
    @classmethod
    def validate_subcategory(cls, value: str) -> str:
        cleaned = re.sub(r"[^a-z0-9_ ]+", "", (value or "").strip().lower())
        cleaned = "_".join(cleaned.split()).strip("_")
        if len(cleaned) < 2:
            cleaned = "uncategorized"
        return cleaned[:80]


class RecommendationCategoryBatch(BaseModel):
    recommendations: List[RecommendationCategoryResult]

    @field_validator("recommendations")
    @classmethod
    def validate_unique_ids(cls, value: List[RecommendationCategoryResult]) -> List[RecommendationCategoryResult]:
        ids = [item.recommendation_id for item in value]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate recommendation_id values in LLM output")
        return value


@dataclass
class CategorizationStats:
    processed: int = 0
    categorized: int = 0
    linked: int = 0
    fallback_other: int = 0
    llm_failures: int = 0


def fallback_category_from_text(text_value: str) -> tuple[str, str]:
    """Keyword-based fallback used when the LLM fails for a recommendation."""
    text_lower = (text_value or "").lower()
    if "managed care" in text_lower or "mco" in text_lower or "pbm" in text_lower:
        return "managed_care", "managed_care_operations"
    if "claim" in text_lower or "payment" in text_lower or "reimburse" in text_lower:
        return "payments_claims", "claims_payment_controls"
    if "eligib" in text_lower or "enrollment" in text_lower:
        return "eligibility", "eligibility_verification"
    if "fraud" in text_lower or "abuse" in text_lower:
        return "fraud_abuse", "fraud_abuse_controls"
    if "monitor" in text_lower or "oversight" in text_lower or "review" in text_lower:
        return "oversight_monitoring", "program_oversight"
    if "report" in text_lower or "data" in text_lower:
        return "data_reporting", "reporting_quality"
    if "policy" in text_lower or "compliance" in text_lower:
        return "policy_compliance", "policy_compliance"
    if "control" in text_lower or "process" in text_lower:
        return "internal_controls", "internal_control_improvements"
    return "other", "uncategorized"


class RecommendationCategorizer:
    def __init__(self, model: str = DEFAULT_MODEL, api_key: Optional[str] = None,
                 batch_size: int = DEFAULT_BATCH_SIZE):
        resolved_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not resolved_key:
            raise ValueError("OPENAI_API_KEY environment variable is required")
        self.model = model
        self.batch_size = batch_size
        self.client = instructor.patch(OpenAI(api_key=resolved_key), mode=Mode.TOOLS)

    def categorize_report(self, db_session, report, recommendations, findings=None) -> CategorizationStats:
        """
        Categorize (and link) a report's Recommendation ORM objects in place.

        Never raises for individual LLM failures: falls back to keyword
        categorization for any recommendation the LLM could not classify.
        """
        stats = CategorizationStats()
        recommendations = [r for r in recommendations if r.id is not None]
        if not recommendations:
            return stats

        findings = findings or []
        valid_finding_ids = {f.id for f in findings if f.id is not None}
        findings_context = [
            {"finding_id": f.id, "finding_text": f.finding_text}
            for f in findings if f.id is not None
        ]

        payload = [
            {"recommendation_id": r.id, "recommendation_text": r.recommendation_text}
            for r in recommendations
        ]
        by_id = {}
        for batch in _chunk(payload, self.batch_size):
            response = self._classify_batch_resilient(batch, findings_context)
            if response:
                by_id.update({item.recommendation_id: item for item in response.recommendations})

        for rec in recommendations:
            result = by_id.get(rec.id)
            if result is None:
                category, subcategory = fallback_category_from_text(rec.recommendation_text)
                stats.llm_failures += 1
                if category == "other":
                    stats.fallback_other += 1
            else:
                category = result.category
                subcategory = result.subcategory
                if category == "other":
                    stats.fallback_other += 1
                if result.related_finding_id in valid_finding_ids:
                    rec.related_finding_id = result.related_finding_id
                    stats.linked += 1

            rec.category = category
            rec.subcategory = subcategory
            db_session.add(rec)
            stats.processed += 1
            stats.categorized += 1

        return stats

    def _classify_batch(self, rec_batch: list[dict], findings_context: list[dict]) -> RecommendationCategoryBatch:
        system_prompt = (
            "You categorize Medicaid audit recommendations into a fixed taxonomy "
            "and link each recommendation to the audit finding that motivates it. "
            "Use only the provided text. Choose one category and specific subcategory. "
            "Subcategory must be short snake_case and at most 80 characters."
        )
        user_payload = {
            "taxonomy": sorted(ALLOWED_CATEGORIES),
            "rules": [
                "Return exactly one result per recommendation_id.",
                "If uncertain about category, use category='other' with a descriptive subcategory.",
                "Set related_finding_id only when a provided finding clearly motivates the "
                "recommendation; otherwise use null. Never invent finding ids.",
                "Do not invent financial values or legal citations.",
                "subcategory must be <= 80 characters, snake_case, concise.",
            ],
            "findings": findings_context,
            "recommendations": rec_batch,
        }
        return self.client.chat.completions.create(
            model=self.model,
            response_model=RecommendationCategoryBatch,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=True)},
            ],
        )

    def _classify_batch_resilient(self, rec_batch: list[dict],
                                  findings_context: list[dict]) -> Optional[RecommendationCategoryBatch]:
        """Split-and-retry so one malformed response doesn't abort the whole batch."""
        if not rec_batch:
            return RecommendationCategoryBatch(recommendations=[])
        try:
            return self._classify_batch(rec_batch, findings_context)
        except Exception:
            if len(rec_batch) == 1:
                return None
            mid = len(rec_batch) // 2
            left = self._classify_batch_resilient(rec_batch[:mid], findings_context)
            right = self._classify_batch_resilient(rec_batch[mid:], findings_context)
            if left is None and right is None:
                return None
            merged = []
            if left is not None:
                merged.extend(left.recommendations)
            if right is not None:
                merged.extend(right.recommendations)
            return RecommendationCategoryBatch(recommendations=merged)


def _chunk(items: list[dict], size: int) -> list[list[dict]]:
    return [items[i: i + size] for i in range(0, len(items), size)]


def run_backfill(
    db_session,
    model: str = DEFAULT_MODEL,
    batch_size: int = DEFAULT_BATCH_SIZE,
    limit: Optional[int] = None,
    recategorize_all: bool = False,
) -> dict:
    """
    Backfill categories (and finding links) report by report.

    Used by the CLI wrapper; processes reports that have uncategorized
    recommendations (or all reports with recategorize_all).
    """
    from models import Report, Recommendation

    query = db_session.query(Report).join(Recommendation).order_by(Report.id)
    if not recategorize_all:
        query = query.filter(Recommendation.category.is_(None))
    reports = query.distinct().all()
    if limit is not None:
        reports = reports[:limit]

    categorizer = RecommendationCategorizer(model=model, batch_size=batch_size)
    totals = CategorizationStats()

    for report in reports:
        recommendations = report.recommendations
        if not recategorize_all:
            recommendations = [r for r in recommendations if r.category is None]
        stats = categorizer.categorize_report(
            db_session, report, recommendations, findings=report.findings
        )
        db_session.commit()
        totals.processed += stats.processed
        totals.categorized += stats.categorized
        totals.linked += stats.linked
        totals.fallback_other += stats.fallback_other
        totals.llm_failures += stats.llm_failures
        print(f"  report {report.id}: categorized={stats.categorized} linked={stats.linked}", flush=True)

    return {
        "reports": len(reports),
        "processed": totals.processed,
        "categorized": totals.categorized,
        "linked": totals.linked,
        "fallback_other": totals.fallback_other,
        "llm_failures": totals.llm_failures,
        "model": model,
    }
