"""
Migration script to add LLM severity scoring fields to findings.
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import app, db
from sqlalchemy import text
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def add_columns() -> None:
    statements = [
        "ALTER TABLE findings ADD COLUMN IF NOT EXISTS severity_score INTEGER",
        "ALTER TABLE findings ADD COLUMN IF NOT EXISTS severity_label VARCHAR(64)",
        "ALTER TABLE findings ADD COLUMN IF NOT EXISTS severity_reason TEXT",
        "ALTER TABLE findings ADD COLUMN IF NOT EXISTS severity_confidence DOUBLE PRECISION",
        "ALTER TABLE findings ADD COLUMN IF NOT EXISTS severity_method VARCHAR(20)",
        "ALTER TABLE findings ADD COLUMN IF NOT EXISTS severity_model VARCHAR(100)",
        (
            "ALTER TABLE findings "
            "ADD COLUMN IF NOT EXISTS severity_needs_review BOOLEAN NOT NULL DEFAULT FALSE"
        ),
        "ALTER TABLE findings ADD COLUMN IF NOT EXISTS severity_scored_at TIMESTAMP",
        "ALTER TABLE findings ADD COLUMN IF NOT EXISTS severity_version INTEGER DEFAULT 1",
    ]
    for sql in statements:
        db.session.execute(text(sql))
    db.session.commit()
    logger.info("Added severity columns to findings")


def add_indexes() -> None:
    statements = [
        "CREATE INDEX IF NOT EXISTS idx_findings_severity_score ON findings (severity_score DESC)",
        "CREATE INDEX IF NOT EXISTS idx_findings_needs_review ON findings (severity_needs_review)",
        "CREATE INDEX IF NOT EXISTS idx_findings_severity_method ON findings (severity_method)",
    ]
    for sql in statements:
        db.session.execute(text(sql))
    db.session.commit()
    logger.info("Added severity indexes")


def run_migration() -> None:
    with app.app_context():
        logger.info("Starting migration: add_finding_severity_fields")
        add_columns()
        add_indexes()
        logger.info("Migration complete")


if __name__ == "__main__":
    run_migration()
