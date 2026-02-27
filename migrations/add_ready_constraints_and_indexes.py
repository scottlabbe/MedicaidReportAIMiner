"""
Migration script to enforce ingestion-ready invariants and add lookup indexes.
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import app, db
from sqlalchemy import text
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def normalize_invalid_ready_rows() -> None:
    """
    Quarantine any rows incorrectly marked ready before adding the constraint.
    """
    result = db.session.execute(
        text(
            """
            UPDATE reports
            SET status = 'processing',
                hidden = TRUE
            WHERE status = 'ready'
              AND NOT (COALESCE(has_summary, FALSE) AND COALESCE(has_embeddings, FALSE))
            """
        )
    )
    db.session.commit()
    logger.info("Quarantined %s invalid ready rows", result.rowcount)


def add_ready_constraint() -> None:
    """
    Add DB-level invariant:
    status='ready' requires has_summary=true and has_embeddings=true.
    """
    db.session.execute(
        text(
            """
            DO $$
            BEGIN
                IF NOT EXISTS (
                    SELECT 1
                    FROM pg_constraint
                    WHERE conname = 'ck_reports_ready_requires_complete_pipelines'
                      AND conrelid = 'reports'::regclass
                ) THEN
                    ALTER TABLE reports
                    ADD CONSTRAINT ck_reports_ready_requires_complete_pipelines
                    CHECK (
                        (status <> 'ready')
                        OR (COALESCE(has_summary, FALSE) AND COALESCE(has_embeddings, FALSE))
                    );
                END IF;
            END
            $$;
            """
        )
    )
    db.session.commit()
    logger.info("Ready-state check constraint ensured")


def add_indexes() -> None:
    """
    Add lookup indexes used by ingestion duplicate checks.
    """
    db.session.execute(
        text(
            """
            CREATE INDEX IF NOT EXISTS ix_reports_content_sha256
                ON reports (content_sha256);
            """
        )
    )
    db.session.execute(
        text(
            """
            CREATE INDEX IF NOT EXISTS ix_reports_original_report_source_url
                ON reports (original_report_source_url);
            """
        )
    )
    # file_hash already has a UNIQUE constraint in the model. Ensure some index exists on it.
    db.session.execute(
        text(
            """
            DO $$
            BEGIN
                IF NOT EXISTS (
                    SELECT 1
                    FROM pg_indexes
                    WHERE schemaname = ANY (current_schemas(false))
                      AND tablename = 'reports'
                      AND indexdef ILIKE '%(file_hash)%'
                ) THEN
                    CREATE INDEX ix_reports_file_hash ON reports (file_hash);
                END IF;
            END
            $$;
            """
        )
    )
    db.session.commit()
    logger.info("Ingestion lookup indexes ensured")


def run_migration() -> None:
    with app.app_context():
        logger.info("Starting migration: add_ready_constraints_and_indexes")
        normalize_invalid_ready_rows()
        add_ready_constraint()
        add_indexes()
        logger.info("Migration complete")


if __name__ == "__main__":
    run_migration()
