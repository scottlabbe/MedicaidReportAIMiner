"""
Migration: add recommendation category columns and index.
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
        "ALTER TABLE recommendations ADD COLUMN IF NOT EXISTS category TEXT",
        "ALTER TABLE recommendations ADD COLUMN IF NOT EXISTS subcategory TEXT",
    ]
    for sql in statements:
        db.session.execute(text(sql))
    db.session.commit()
    logger.info("Ensured recommendation category columns")


def add_indexes() -> None:
    db.session.execute(
        text(
            """
            CREATE INDEX IF NOT EXISTS idx_recommendations_category
              ON recommendations(category)
            """
        )
    )
    db.session.commit()
    logger.info("Ensured idx_recommendations_category")


def run_migration() -> None:
    with app.app_context():
        logger.info("Starting migration: migration_003_recommendation_categories")
        add_columns()
        add_indexes()
        logger.info("Migration complete")


if __name__ == "__main__":
    run_migration()

