"""
Batch dollar extraction for findings.

Thin CLI wrapper around services.enrichment.dollars — the same code that runs
inline during ingestion, so backfills can never drift from pipeline behavior.

Usage:
    python -m scripts.batch_enrich_dollars
    python -m scripts.batch_enrich_dollars --limit 500
    python -m scripts.batch_enrich_dollars --rescore-all
"""
from __future__ import annotations

import argparse

# app must initialize before the enrichment package so models can import.
from app import app, db
from services.enrichment.dollars import (  # noqa: F401  (re-exported for compatibility)
    ExtractResult,
    extract_largest_amount,
    run_backfill as run_batch,
)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Backfill extracted dollar amounts for findings")
    parser.add_argument("--limit", type=int, help="Only process first N findings")
    parser.add_argument("--rescore-all", action="store_true", help="Recompute all rows, not only nulls")
    args = parser.parse_args()

    with app.app_context():
        summary = run_batch(db.session, limit=args.limit, rescore_all=args.rescore_all)
        print(summary)
