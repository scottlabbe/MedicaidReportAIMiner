"""
One-time migration: promote non-hidden quarantined reports to active.

Use this to recover full reports visibility after lifecycle rollout.
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import app, db
from sqlalchemy import text
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def run_migration() -> None:
    with app.app_context():
        before = db.session.execute(
            text(
                """
                SELECT lifecycle_status, hidden, COUNT(*)
                FROM reports
                GROUP BY lifecycle_status, hidden
                ORDER BY lifecycle_status, hidden
                """
            )
        ).fetchall()
        logger.info("Before promotion:")
        for row in before:
            logger.info("lifecycle_status=%s hidden=%s count=%s", row[0], row[1], row[2])

        result = db.session.execute(
            text(
                """
                UPDATE reports
                SET lifecycle_status = 'active'
                WHERE lifecycle_status = 'quarantined'
                  AND hidden = FALSE
                """
            )
        )
        db.session.commit()
        logger.info("Promoted %s non-hidden quarantined reports to active", result.rowcount)

        after = db.session.execute(
            text(
                """
                SELECT lifecycle_status, hidden, COUNT(*)
                FROM reports
                GROUP BY lifecycle_status, hidden
                ORDER BY lifecycle_status, hidden
                """
            )
        ).fetchall()
        logger.info("After promotion:")
        for row in after:
            logger.info("lifecycle_status=%s hidden=%s count=%s", row[0], row[1], row[2])


if __name__ == "__main__":
    run_migration()

