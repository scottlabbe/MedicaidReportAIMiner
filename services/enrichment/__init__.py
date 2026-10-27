# services/enrichment/__init__.py
"""Unified LLM enrichment for reports: severity, categories, dollar amounts."""
from services.enrichment.service import EnrichmentService, EnrichmentResult
from services.enrichment.severity_llm import (
    FindingsSeverityLLMService,
    mark_findings_for_manual_review,
)
from services.enrichment.categorize_llm import RecommendationCategorizer
from services.enrichment.dollars import extract_largest_amount, apply_dollar_extraction

__all__ = [
    "EnrichmentService",
    "EnrichmentResult",
    "FindingsSeverityLLMService",
    "mark_findings_for_manual_review",
    "RecommendationCategorizer",
    "extract_largest_amount",
    "apply_dollar_extraction",
]
