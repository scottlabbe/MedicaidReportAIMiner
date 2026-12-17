"""Add indexes used by report listing filters, sorts, and contains-search."""

import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sqlalchemy import text

from app import app, db


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


STATEMENTS = [
    "CREATE EXTENSION IF NOT EXISTS pg_trgm",
    """
    CREATE INDEX IF NOT EXISTS ix_reports_title_trgm
    ON reports USING GIN (report_title gin_trgm_ops)
    """,
    """
    CREATE INDEX IF NOT EXISTS ix_reports_organization_trgm
    ON reports USING GIN (audit_organization gin_trgm_ops)
    """,
    """
    CREATE INDEX IF NOT EXISTS ix_reports_hidden_created
    ON reports (hidden, created_at DESC, id DESC)
    """,
    """
    CREATE INDEX IF NOT EXISTS ix_reports_lifecycle_created
    ON reports (lifecycle_status, created_at DESC, id DESC)
    """,
    """
    CREATE INDEX IF NOT EXISTS ix_reports_publication_sort
    ON reports (
        (COALESCE(publication_year, 0) * 100 + COALESCE(publication_month, 1)),
        id DESC
    )
    """,
]


def run_migration() -> None:
    with app.app_context():
        logger.info("Starting migration: add_report_listing_indexes")
        try:
            for statement in STATEMENTS:
                db.session.execute(text(statement))
            db.session.commit()
        except Exception:
            db.session.rollback()
            raise
        logger.info("Report listing indexes are ready")


if __name__ == "__main__":
    run_migration()
