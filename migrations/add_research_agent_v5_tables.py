"""Migration: add research_agent_v5_* tables for Postgres-only Ralph loop runtime."""
import os
import sys

from sqlalchemy import text

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import app, db

import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def run_statements(statements: list[str]) -> None:
    for sql in statements:
        db.session.execute(text(sql))
    db.session.commit()


def run_migration() -> None:
    with app.app_context():
        logger.info("Starting migration: add_research_agent_v5_tables")
        db.session.execute(text("CREATE EXTENSION IF NOT EXISTS pgcrypto"))
        db.session.commit()

        run_statements([
            """
            CREATE TABLE IF NOT EXISTS research_agent_v5_runs (
                id SERIAL PRIMARY KEY,
                correlation_id UUID NOT NULL UNIQUE DEFAULT gen_random_uuid(),
                query_text TEXT NOT NULL,
                request_payload JSONB NOT NULL,
                report_mode VARCHAR(20) NOT NULL,
                status VARCHAR(30) NOT NULL DEFAULT 'completed',
                report_band VARCHAR(20) NOT NULL DEFAULT 'none',
                report_relevance_score DOUBLE PRECISION NOT NULL DEFAULT 0.0,
                overall_confidence DOUBLE PRECISION NOT NULL DEFAULT 0.0,
                report_markdown TEXT NOT NULL,
                report_markdown_public TEXT,
                report_appendix_markdown TEXT,
                observations_payload JSONB,
                matched_reports_payload JSONB,
                citations_payload JSONB,
                quotes_payload JSONB,
                claim_support_payload JSONB,
                learning_updates_payload JSONB,
                run_memory_paths_payload JSONB,
                limitations JSONB NOT NULL DEFAULT '[]'::jsonb,
                budget_limit_usd DOUBLE PRECISION NOT NULL DEFAULT 3.0,
                budget_estimated_usd DOUBLE PRECISION NOT NULL DEFAULT 0.0,
                budget_stop_reason VARCHAR(40),
                memory_root_path TEXT,
                latency_ms INTEGER,
                error_message TEXT,
                created_at TIMESTAMP NOT NULL DEFAULT NOW(),
                updated_at TIMESTAMP NOT NULL DEFAULT NOW()
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS research_agent_v5_questions (
                id SERIAL PRIMARY KEY,
                run_id INTEGER NOT NULL REFERENCES research_agent_v5_runs(id) ON DELETE CASCADE,
                question_id VARCHAR(64) NOT NULL,
                hypothesis TEXT NOT NULL,
                question TEXT NOT NULL,
                intended_signal TEXT,
                status VARCHAR(40) NOT NULL DEFAULT 'no_evidence',
                best_relevance_score DOUBLE PRECISION NOT NULL DEFAULT 0.0,
                observations JSONB NOT NULL DEFAULT '[]'::jsonb,
                limitations JSONB NOT NULL DEFAULT '[]'::jsonb,
                attempt_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
                matched_reports_payload JSONB NOT NULL DEFAULT '[]'::jsonb,
                created_at TIMESTAMP NOT NULL DEFAULT NOW(),
                updated_at TIMESTAMP NOT NULL DEFAULT NOW()
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS research_agent_v5_attempts (
                id SERIAL PRIMARY KEY,
                run_id INTEGER NOT NULL REFERENCES research_agent_v5_runs(id) ON DELETE CASCADE,
                question_row_id INTEGER NOT NULL REFERENCES research_agent_v5_questions(id) ON DELETE CASCADE,
                question_id VARCHAR(64) NOT NULL,
                attempt_id VARCHAR(80) NOT NULL UNIQUE,
                attempt_index INTEGER NOT NULL DEFAULT 1,
                query_variant TEXT NOT NULL,
                relevance_score DOUBLE PRECISION NOT NULL DEFAULT 0.0,
                matched_reports_payload JSONB NOT NULL DEFAULT '[]'::jsonb,
                evidence_payload JSONB NOT NULL DEFAULT '[]'::jsonb,
                duration_ms INTEGER,
                error TEXT,
                created_at TIMESTAMP NOT NULL DEFAULT NOW()
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS research_agent_v5_events (
                id SERIAL PRIMARY KEY,
                run_id INTEGER NOT NULL REFERENCES research_agent_v5_runs(id) ON DELETE CASCADE,
                question_id VARCHAR(64),
                event_type VARCHAR(80) NOT NULL,
                payload JSONB NOT NULL DEFAULT '{}'::jsonb,
                created_at TIMESTAMP NOT NULL DEFAULT NOW()
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS research_agent_v5_learning_updates (
                id SERIAL PRIMARY KEY,
                run_id INTEGER NOT NULL REFERENCES research_agent_v5_runs(id) ON DELETE CASCADE,
                update_type VARCHAR(40) NOT NULL,
                rule_id VARCHAR(120),
                payload JSONB NOT NULL DEFAULT '{}'::jsonb,
                created_at TIMESTAMP NOT NULL DEFAULT NOW()
            )
            """,
        ])

        run_statements([
            "CREATE INDEX IF NOT EXISTS idx_research_v5_runs_created_at ON research_agent_v5_runs (created_at DESC)",
            "CREATE INDEX IF NOT EXISTS idx_research_v5_runs_status ON research_agent_v5_runs (status)",
            "CREATE INDEX IF NOT EXISTS idx_research_v5_runs_band ON research_agent_v5_runs (report_band)",
            "CREATE INDEX IF NOT EXISTS idx_research_v5_questions_run_id ON research_agent_v5_questions (run_id)",
            "CREATE INDEX IF NOT EXISTS idx_research_v5_attempts_run_id ON research_agent_v5_attempts (run_id)",
            "CREATE INDEX IF NOT EXISTS idx_research_v5_attempts_qid_idx ON research_agent_v5_attempts (question_id, attempt_index)",
            "CREATE INDEX IF NOT EXISTS idx_research_v5_events_run_id ON research_agent_v5_events (run_id)",
            "CREATE INDEX IF NOT EXISTS idx_research_v5_learning_updates_run_id ON research_agent_v5_learning_updates (run_id)",
        ])

        logger.info("Migration complete: add_research_agent_v5_tables")


if __name__ == "__main__":
    run_migration()
