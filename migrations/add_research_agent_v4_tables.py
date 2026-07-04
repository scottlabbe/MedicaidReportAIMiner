"""Migration: add research_agent_v4_* tables for full traceability."""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import app, db
from sqlalchemy import text
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def run_statements(statements: list[str]) -> None:
    for sql in statements:
        db.session.execute(text(sql))
    db.session.commit()


def run_migration() -> None:
    with app.app_context():
        logger.info("Starting migration: add_research_agent_v4_tables")
        db.session.execute(text("CREATE EXTENSION IF NOT EXISTS pgcrypto"))
        db.session.commit()

        run_statements([
            """
            CREATE TABLE IF NOT EXISTS research_agent_v4_runs (
                id SERIAL PRIMARY KEY,
                correlation_id UUID NOT NULL UNIQUE DEFAULT gen_random_uuid(),
                query_text TEXT NOT NULL,
                request_payload JSONB NOT NULL,
                report_mode VARCHAR(20) NOT NULL,
                status VARCHAR(30) NOT NULL DEFAULT 'completed',
                overall_confidence DOUBLE PRECISION NOT NULL DEFAULT 0.0,
                report_markdown TEXT NOT NULL,
                limitations JSONB NOT NULL DEFAULT '[]'::jsonb,
                latency_ms INTEGER,
                error_message TEXT,
                created_at TIMESTAMP NOT NULL DEFAULT NOW(),
                updated_at TIMESTAMP NOT NULL DEFAULT NOW()
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS research_agent_v4_subquestions (
                id SERIAL PRIMARY KEY,
                run_id INTEGER NOT NULL REFERENCES research_agent_v4_runs(id) ON DELETE CASCADE,
                subquestion_id VARCHAR(64) NOT NULL,
                hypothesis TEXT NOT NULL,
                question TEXT NOT NULL,
                priority INTEGER NOT NULL DEFAULT 3,
                intended_signal TEXT,
                expected_metric_types JSONB NOT NULL DEFAULT '[]'::jsonb,
                initial_confidence_target DOUBLE PRECISION NOT NULL DEFAULT 0.72,
                status VARCHAR(30) NOT NULL DEFAULT 'unresolved',
                verifier_approved BOOLEAN NOT NULL DEFAULT FALSE,
                verifier_confidence DOUBLE PRECISION NOT NULL DEFAULT 0.0,
                verifier_rationale TEXT,
                evidence_summary TEXT,
                key_points JSONB NOT NULL DEFAULT '[]'::jsonb,
                limitations JSONB NOT NULL DEFAULT '[]'::jsonb,
                trace_payload JSONB NOT NULL DEFAULT '{}'::jsonb,
                created_at TIMESTAMP NOT NULL DEFAULT NOW(),
                updated_at TIMESTAMP NOT NULL DEFAULT NOW()
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS research_agent_v4_sql_attempts (
                id SERIAL PRIMARY KEY,
                run_id INTEGER NOT NULL REFERENCES research_agent_v4_runs(id) ON DELETE CASCADE,
                subquestion_row_id INTEGER NOT NULL REFERENCES research_agent_v4_subquestions(id) ON DELETE CASCADE,
                subquestion_id VARCHAR(64) NOT NULL,
                attempt_id VARCHAR(80) NOT NULL UNIQUE,
                round_index INTEGER NOT NULL DEFAULT 1,
                attempt_index INTEGER NOT NULL DEFAULT 1,
                generated_sql TEXT NOT NULL,
                normalized_sql TEXT,
                sql_params JSONB NOT NULL DEFAULT '{}'::jsonb,
                approved_by_sql_checker BOOLEAN NOT NULL DEFAULT FALSE,
                sql_checker_reasons JSONB NOT NULL DEFAULT '[]'::jsonb,
                inferred_tables JSONB NOT NULL DEFAULT '[]'::jsonb,
                duration_ms INTEGER,
                row_count INTEGER NOT NULL DEFAULT 0,
                sample_rows JSONB NOT NULL DEFAULT '[]'::jsonb,
                error TEXT,
                created_at TIMESTAMP NOT NULL DEFAULT NOW()
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS research_agent_v4_followups (
                id SERIAL PRIMARY KEY,
                run_id INTEGER NOT NULL REFERENCES research_agent_v4_runs(id) ON DELETE CASCADE,
                subquestion_row_id INTEGER NOT NULL REFERENCES research_agent_v4_subquestions(id) ON DELETE CASCADE,
                subquestion_id VARCHAR(64) NOT NULL,
                round_index INTEGER NOT NULL DEFAULT 1,
                question TEXT NOT NULL,
                rationale TEXT NOT NULL,
                answer_summary TEXT,
                linked_attempt_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
                created_at TIMESTAMP NOT NULL DEFAULT NOW()
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS research_agent_v4_events (
                id SERIAL PRIMARY KEY,
                run_id INTEGER NOT NULL REFERENCES research_agent_v4_runs(id) ON DELETE CASCADE,
                subquestion_id VARCHAR(64),
                event_type VARCHAR(80) NOT NULL,
                payload JSONB NOT NULL DEFAULT '{}'::jsonb,
                created_at TIMESTAMP NOT NULL DEFAULT NOW()
            )
            """,
        ])

        run_statements([
            "CREATE INDEX IF NOT EXISTS idx_research_v4_runs_created_at ON research_agent_v4_runs (created_at DESC)",
            "CREATE INDEX IF NOT EXISTS idx_research_v4_runs_status ON research_agent_v4_runs (status)",
            "CREATE INDEX IF NOT EXISTS idx_research_v4_subquestions_run_id ON research_agent_v4_subquestions (run_id)",
            "CREATE INDEX IF NOT EXISTS idx_research_v4_subquestions_subquestion_id ON research_agent_v4_subquestions (subquestion_id)",
            "CREATE INDEX IF NOT EXISTS idx_research_v4_sql_attempts_run_id ON research_agent_v4_sql_attempts (run_id)",
            "CREATE INDEX IF NOT EXISTS idx_research_v4_sql_attempts_subquestion_id ON research_agent_v4_sql_attempts (subquestion_id)",
            "CREATE INDEX IF NOT EXISTS idx_research_v4_followups_run_id ON research_agent_v4_followups (run_id)",
            "CREATE INDEX IF NOT EXISTS idx_research_v4_events_run_id ON research_agent_v4_events (run_id)",
            "CREATE INDEX IF NOT EXISTS idx_research_v4_events_subquestion_id ON research_agent_v4_events (subquestion_id)",
        ])

        logger.info("Migration complete: add_research_agent_v4_tables")


if __name__ == "__main__":
    run_migration()
