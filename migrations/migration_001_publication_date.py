"""
Migration: add computed publication_date column and index on reports.
"""
import os
import sys
import logging

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import app, db
from sqlalchemy import text

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def add_publication_date_column() -> None:
    db.session.execute(
        text(
            """
            ALTER TABLE reports
            ADD COLUMN IF NOT EXISTS publication_date DATE
            GENERATED ALWAYS AS (
                MAKE_DATE(
                    publication_year,
                    COALESCE(publication_month, 1),
                    COALESCE(publication_day, 1)
                )
            ) STORED
            """
        )
    )
    db.session.commit()
    logger.info("Ensured reports.publication_date generated column")


def add_index() -> None:
    db.session.execute(
        text(
            """
            CREATE INDEX IF NOT EXISTS idx_reports_publication_date
              ON reports(publication_date)
            """
        )
    )
    db.session.commit()
    logger.info("Ensured idx_reports_publication_date")


def run_migration() -> None:
    with app.app_context():
        logger.info("Starting migration: migration_001_publication_date")
        add_publication_date_column()
        add_index()
        logger.info("Migration complete")


if __name__ == "__main__":
    run_migration()

