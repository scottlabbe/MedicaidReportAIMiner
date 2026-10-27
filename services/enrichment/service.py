# services/enrichment/service.py
"""
Unified post-extraction enrichment for reports.

Runs every enrichment stage on a report's findings and recommendations:
  1. Dollar amount extraction (regex, no LLM)
  2. Finding severity scoring (LLM)
  3. Recommendation categorization + finding linking (LLM)

Called inline from the ingestion pipeline so new and reprocessed reports are
fully enriched, and by the CLI backfill scripts so batch runs behave
identically. Individual stage failures are recorded and fall back gracefully;
enrich_report never raises.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional

from services.enrichment.severity_llm import (
    DEFAULT_MODEL,
    FindingsSeverityLLMService,
    mark_findings_for_manual_review,
)
from services.enrichment.categorize_llm import RecommendationCategorizer
from services.enrichment.dollars import apply_dollar_extraction

logger = logging.getLogger(__name__)


@dataclass
class EnrichmentResult:
    report_id: int
    findings_with_amounts: int = 0
    severity_scored: int = 0
    severity_review_needed: int = 0
    recommendations_categorized: int = 0
    recommendations_linked: int = 0
    errors: List[str] = field(default_factory=list)

    @property
    def success(self) -> bool:
        return not self.errors


class EnrichmentService:
    def __init__(self, model: str = DEFAULT_MODEL, api_key: Optional[str] = None):
        self.model = model
        self.api_key = api_key

    def enrich_report(
        self,
        db_session,
        report,
        findings: Optional[list] = None,
        recommendations: Optional[list] = None,
    ) -> EnrichmentResult:
        """
        Enrich a report's findings and recommendations in place.

        Args:
            db_session: Active SQLAlchemy session (caller commits).
            report: Report ORM object.
            findings: Finding ORM objects to enrich (defaults to all of the report's).
            recommendations: Recommendation ORM objects to enrich (defaults to all).
        """
        from models import Finding, Recommendation

        if findings is None:
            findings = db_session.query(Finding).filter_by(report_id=report.id).all()
        if recommendations is None:
            recommendations = db_session.query(Recommendation).filter_by(report_id=report.id).all()

        result = EnrichmentResult(report_id=report.id)

        # Stage 1: dollar extraction (regex; effectively cannot fail)
        try:
            result.findings_with_amounts = apply_dollar_extraction(findings)
        except Exception as e:
            logger.error("Dollar extraction failed for report %s: %s", report.id, e)
            result.errors.append(f"dollar extraction: {e}")

        # Stage 2: severity scoring (LLM)
        if findings:
            try:
                severity_service = FindingsSeverityLLMService(
                    model=self.model, api_key=self.api_key
                )
                stats = severity_service.score_report(
                    db_session=db_session,
                    report=report,
                    finding_ids=[f.id for f in findings if f.id is not None],
                )
                result.severity_scored = stats.scored_count
                result.severity_review_needed = stats.review_needed_count
            except Exception as e:
                logger.error("Severity scoring failed for report %s: %s", report.id, e)
                result.errors.append(f"severity scoring: {e}")
                mark_findings_for_manual_review(findings, str(e))

        # Stage 3: recommendation categorization + finding linking (LLM)
        if recommendations:
            try:
                categorizer = RecommendationCategorizer(
                    model=self.model, api_key=self.api_key
                )
                stats = categorizer.categorize_report(
                    db_session, report, recommendations, findings=findings
                )
                result.recommendations_categorized = stats.categorized
                result.recommendations_linked = stats.linked
                if stats.llm_failures:
                    result.errors.append(
                        f"categorization: {stats.llm_failures} recommendation(s) "
                        "fell back to keyword categories"
                    )
            except Exception as e:
                logger.error("Categorization failed for report %s: %s", report.id, e)
                result.errors.append(f"categorization: {e}")
                self._apply_fallback_categories(db_session, recommendations)

        logger.info(
            "Enrichment for report %s: amounts=%s severity_scored=%s (review=%s) "
            "categorized=%s linked=%s errors=%s",
            report.id,
            result.findings_with_amounts,
            result.severity_scored,
            result.severity_review_needed,
            result.recommendations_categorized,
            result.recommendations_linked,
            result.errors or "none",
        )
        return result

    @staticmethod
    def _apply_fallback_categories(db_session, recommendations) -> None:
        from services.enrichment.categorize_llm import fallback_category_from_text

        for rec in recommendations:
            if rec.category:
                continue
            category, subcategory = fallback_category_from_text(rec.recommendation_text)
            rec.category = category
            rec.subcategory = subcategory
            db_session.add(rec)
