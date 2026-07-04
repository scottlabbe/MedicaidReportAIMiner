"""
Migration: add lifecycle/exclusion fields to reports and backfill from hidden/status.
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
        "ALTER TABLE reports ADD COLUMN IF NOT EXISTS lifecycle_status VARCHAR(20) DEFAULT 'quarantined'",
        "ALTER TABLE reports ADD COLUMN IF NOT EXISTS exclusion_reason TEXT",
        "ALTER TABLE reports ADD COLUMN IF NOT EXISTS exclusion_note TEXT",
        "ALTER TABLE reports ADD COLUMN IF NOT EXISTS excluded_by VARCHAR(100)",
        "ALTER TABLE reports ADD COLUMN IF NOT EXISTS excluded_at TIMESTAMP",
    ]
    for sql in statements:
        db.session.execute(text(sql))
    db.session.commit()
    logger.info("Added lifecycle/exclusion columns")


def backfill_lifecycle() -> None:
    db.session.execute(
        text(
            """
            UPDATE reports
            SET lifecycle_status = CASE
                WHEN hidden = FALSE THEN 'active'
                WHEN hidden = TRUE AND (
                    COALESCE(exclusion_reason, '') <> ''
                    OR excluded_at IS NOT NULL
                    OR lifecycle_status = 'excluded'
                ) THEN 'excluded'
                ELSE 'quarantined'
            END
            """
        )
    )
    db.session.commit()
    logger.info("Backfilled lifecycle_status for all reports from status/hidden/exclusion metadata")


def add_indexes() -> None:
    statements = [
        "CREATE INDEX IF NOT EXISTS idx_reports_lifecycle_status ON reports (lifecycle_status)",
        "CREATE INDEX IF NOT EXISTS idx_reports_excluded_at ON reports (excluded_at)",
    ]
    for sql in statements:
        db.session.execute(text(sql))
    db.session.commit()
    logger.info("Added lifecycle indexes")


def run_migration() -> None:
    with app.app_context():
        logger.info("Starting migration: add_report_lifecycle_exclusion_fields")
        add_columns()
        backfill_lifecycle()
        add_indexes()
        counts = db.session.execute(
            text(
                """
                SELECT lifecycle_status, COUNT(*)
                FROM reports
                GROUP BY lifecycle_status
                ORDER BY lifecycle_status
                """
            )
        ).fetchall()
        for row in counts:
            logger.info("lifecycle_status=%s count=%s", row[0], row[1])
        logger.info("Migration complete")


if __name__ == "__main__":
    run_migration()
