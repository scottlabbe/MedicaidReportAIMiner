"""
LLM-based recommendation categorization batch job.

Thin CLI wrapper around services.enrichment.categorize_llm — the same code
that runs inline during ingestion, so backfills can never drift from pipeline
behavior. Also links recommendations to their motivating findings
(related_finding_id) as a side effect of categorization.

Usage:
    python -m scripts.batch_categorize_recommendations
    python -m scripts.batch_categorize_recommendations --limit 300
    python -m scripts.batch_categorize_recommendations --recategorize-all
"""
from __future__ import annotations

import argparse

# app must initialize before the enrichment package so models can import.
from app import app, db
from services.enrichment.categorize_llm import (  # noqa: F401  (re-exported for compatibility)
    ALLOWED_CATEGORIES,
    DEFAULT_BATCH_SIZE,
    DEFAULT_MODEL,
    RecommendationCategorizer,
    run_backfill,
)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Backfill recommendation category/subcategory with LLM")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--limit", type=int, help="Max reports to process")
    parser.add_argument("--recategorize-all", action="store_true")
    args = parser.parse_args()

    with app.app_context():
        summary = run_backfill(
            db.session,
            model=args.model,
            batch_size=args.batch_size,
            limit=args.limit,
            recategorize_all=args.recategorize_all,
        )
        print(summary)
