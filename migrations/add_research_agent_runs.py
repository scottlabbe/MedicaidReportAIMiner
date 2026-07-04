"""Migration: add research_agent_runs table for persisted orchestration traces."""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import app, db
from sqlalchemy import text
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def add_table() -> None:
    db.session.execute(
        text(
            """
            CREATE TABLE IF NOT EXISTS research_agent_runs (
                id SERIAL PRIMARY KEY,
                correlation_id UUID NOT NULL UNIQUE DEFAULT gen_random_uuid(),
                query_text TEXT NOT NULL,
                request_payload JSONB NOT NULL,
                plan_payload JSONB,
                evidence_payload JSONB,
                answer_payload JSONB,
                verifier_payload JSONB,
                step_count INTEGER NOT NULL DEFAULT 0,
                citation_count INTEGER NOT NULL DEFAULT 0,
                needs_clarification BOOLEAN NOT NULL DEFAULT FALSE,
                verifier_approved BOOLEAN NOT NULL DEFAULT FALSE,
                status VARCHAR(30) NOT NULL DEFAULT 'completed',
                error_message TEXT,
                latency_ms INTEGER,
                created_at TIMESTAMP NOT NULL DEFAULT NOW(),
                updated_at TIMESTAMP NOT NULL DEFAULT NOW()
            )
            """
        )
    )
    db.session.commit()
    logger.info("Created research_agent_runs table")


def add_indexes() -> None:
    statements = [
        "CREATE INDEX IF NOT EXISTS idx_research_agent_runs_created_at ON research_agent_runs (created_at DESC)",
        "CREATE INDEX IF NOT EXISTS idx_research_agent_runs_status ON research_agent_runs (status)",
        "CREATE INDEX IF NOT EXISTS idx_research_agent_runs_verifier_approved ON research_agent_runs (verifier_approved)",
        "CREATE INDEX IF NOT EXISTS idx_research_agent_runs_needs_clarification ON research_agent_runs (needs_clarification)",
    ]
    for sql in statements:
        db.session.execute(text(sql))
    db.session.commit()
    logger.info("Created research_agent_runs indexes")


def run_migration() -> None:
    with app.app_context():
        logger.info("Starting migration: add_research_agent_runs")
        db.session.execute(text("CREATE EXTENSION IF NOT EXISTS pgcrypto"))
        db.session.commit()
        add_table()
        add_indexes()
        logger.info("Migration complete")


if __name__ == "__main__":
    run_migration()
