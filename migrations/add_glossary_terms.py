"""
Migration: add glossary_terms table for per-report acronym glossaries.
"""
import os
import sys
import logging

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import app, db
from sqlalchemy import text

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_table() -> None:
    db.session.execute(
        text(
            """
            CREATE TABLE IF NOT EXISTS glossary_terms (
                id SERIAL PRIMARY KEY,
                source_uid UUID NOT NULL UNIQUE,
                report_id INTEGER NOT NULL REFERENCES reports(id),
                acronym VARCHAR(50) NOT NULL,
                definition TEXT NOT NULL,
                source VARCHAR(20) NOT NULL DEFAULT 'document',
                created_at TIMESTAMP DEFAULT now(),
                CONSTRAINT uq_glossary_report_acronym UNIQUE (report_id, acronym)
            )
            """
        )
    )
    db.session.commit()
    logger.info("Ensured glossary_terms table")


def add_indexes() -> None:
    db.session.execute(
        text(
            """
            CREATE INDEX IF NOT EXISTS idx_glossary_terms_report_id
              ON glossary_terms(report_id)
            """
        )
    )
    db.session.commit()
    logger.info("Ensured idx_glossary_terms_report_id")


def run_migration() -> None:
    with app.app_context():
        logger.info("Starting migration: add_glossary_terms")
        create_table()
        add_indexes()
        logger.info("Migration complete")


if __name__ == "__main__":
    run_migration()
