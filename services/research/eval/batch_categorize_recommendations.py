"""
LLM-based recommendation categorization batch job.

Usage:
    python -m services.research.eval.batch_categorize_recommendations
    python -m services.research.eval.batch_categorize_recommendations --limit 300
    python -m services.research.eval.batch_categorize_recommendations --recategorize-all
"""
from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass
from typing import List, Optional

import instructor
from instructor import Mode
from instructor.core.exceptions import InstructorRetryException
from openai import OpenAI
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import text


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
    fallback_other: int = 0
    llm_failures: int = 0


class RecommendationCategorizer:
    def __init__(self, model: str = DEFAULT_MODEL):
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable is required")
        self.model = model
        self.client = instructor.patch(OpenAI(api_key=api_key), mode=Mode.TOOLS)

    def classify_batch(self, rec_batch: list[dict]) -> RecommendationCategoryBatch:
        system_prompt = (
            "You categorize Medicaid audit recommendations into a fixed taxonomy. "
            "Use the recommendation text only. Choose one category and specific subcategory. "
            "Subcategory must be short snake_case and at most 80 characters."
        )
        user_payload = {
            "taxonomy": sorted(ALLOWED_CATEGORIES),
            "rules": [
                "Return exactly one category per recommendation_id.",
                "If uncertain, use category='other' with a descriptive subcategory.",
                "Do not invent financial values or legal citations.",
                "subcategory must be <= 80 characters, snake_case, concise.",
            ],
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


def _chunk(items: list[dict], size: int) -> list[list[dict]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def _fallback_category_from_text(text_value: str) -> tuple[str, str]:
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


def _classify_batch_resilient(categorizer: RecommendationCategorizer, rec_batch: list[dict]) -> Optional[RecommendationCategoryBatch]:
    if not rec_batch:
        return RecommendationCategoryBatch(recommendations=[])
    try:
        return categorizer.classify_batch(rec_batch)
    except InstructorRetryException:
        # Split-and-retry strategy to avoid aborting the entire run due one malformed response.
        if len(rec_batch) == 1:
            return None
        mid = len(rec_batch) // 2
        left = _classify_batch_resilient(categorizer, rec_batch[:mid])
        right = _classify_batch_resilient(categorizer, rec_batch[mid:])
        if left is None and right is None:
            return None
        merged = []
        if left is not None:
            merged.extend(left.recommendations)
        if right is not None:
            merged.extend(right.recommendations)
        return RecommendationCategoryBatch(recommendations=merged)


def run_batch(
    db_session,
    model: str = DEFAULT_MODEL,
    batch_size: int = DEFAULT_BATCH_SIZE,
    limit: Optional[int] = None,
    recategorize_all: bool = False,
) -> dict:
    where_clause = "" if recategorize_all else "WHERE category IS NULL"
    limit_clause = "LIMIT :limit" if limit else ""
    rows = db_session.execute(
        text(
            f"""
            SELECT id, report_id, recommendation_text
            FROM recommendations
            {where_clause}
            ORDER BY id
            {limit_clause}
            """
        ),
        {"limit": limit} if limit else {},
    ).fetchall()

    payload = [
        {
            "recommendation_id": row.id,
            "report_id": row.report_id,
            "recommendation_text": row.recommendation_text,
        }
        for row in rows
    ]

    if not payload:
        return {"processed": 0, "categorized": 0, "fallback_other": 0, "model": model}

    categorizer = RecommendationCategorizer(model=model)
    stats = CategorizationStats()

    for batch in _chunk(payload, batch_size):
        response = _classify_batch_resilient(categorizer, batch)
        by_id = {item.recommendation_id: item for item in response.recommendations} if response else {}

        for rec in batch:
            rec_id = rec["recommendation_id"]
            result = by_id.get(rec_id)
            if result is None:
                category, subcategory = _fallback_category_from_text(rec["recommendation_text"])
                stats.llm_failures += 1
                if category == "other":
                    stats.fallback_other += 1
            else:
                category = result.category
                subcategory = result.subcategory
                if category == "other":
                    stats.fallback_other += 1

            db_session.execute(
                text(
                    """
                    UPDATE recommendations
                    SET category = :category,
                        subcategory = :subcategory
                    WHERE id = :id
                    """
                ),
                {"category": category, "subcategory": subcategory, "id": rec_id},
            )
            stats.processed += 1
            stats.categorized += 1

        db_session.commit()

    return {
        "processed": stats.processed,
        "categorized": stats.categorized,
        "fallback_other": stats.fallback_other,
        "llm_failures": stats.llm_failures,
        "model": model,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Backfill recommendation category/subcategory with LLM")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--recategorize-all", action="store_true")
    args = parser.parse_args()

    from app import app, db

    with app.app_context():
        summary = run_batch(
            db.session,
            model=args.model,
            batch_size=args.batch_size,
            limit=args.limit,
            recategorize_all=args.recategorize_all,
        )
        print(summary)
