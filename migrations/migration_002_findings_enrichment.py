"""
Migration: add findings enrichment columns and indexes.
"""
import os
import sys
import logging

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import app, db
from sqlalchemy import text

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def add_columns() -> None:
    statements = [
        "ALTER TABLE findings ADD COLUMN IF NOT EXISTS extracted_amount_cents BIGINT",
        "ALTER TABLE findings ADD COLUMN IF NOT EXISTS amount_qualifier TEXT",
        (
            "ALTER TABLE findings "
            "ADD COLUMN IF NOT EXISTS finding_search tsvector "
            "GENERATED ALWAYS AS (to_tsvector('english', COALESCE(finding_text, ''))) STORED"
        ),
    ]
    for sql in statements:
        db.session.execute(text(sql))
    db.session.commit()
    logger.info("Ensured findings enrichment columns")


def add_indexes() -> None:
    statements = [
        "CREATE INDEX IF NOT EXISTS idx_findings_search ON findings USING GIN(finding_search)",
        "CREATE INDEX IF NOT EXISTS idx_findings_extracted_amount ON findings (extracted_amount_cents DESC)",
    ]
    for sql in statements:
        db.session.execute(text(sql))
    db.session.commit()
    logger.info("Ensured findings enrichment indexes")


def run_migration() -> None:
    with app.app_context():
        logger.info("Starting migration: migration_002_findings_enrichment")
        add_columns()
        add_indexes()
        logger.info("Migration complete")


if __name__ == "__main__":
    run_migration()

