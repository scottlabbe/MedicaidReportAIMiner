"""Migration: add phase 2 section/claim-audit persistence for research_agent_v5."""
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
        logger.info("Starting migration: add_research_v5_phase2_reporting")

        run_statements(
            [
                "ALTER TABLE research_agent_v5_runs ADD COLUMN IF NOT EXISTS report_outline_payload JSONB",
                "ALTER TABLE research_agent_v5_runs ADD COLUMN IF NOT EXISTS report_sections_payload JSONB",
                "ALTER TABLE research_agent_v5_runs ADD COLUMN IF NOT EXISTS claim_audit_payload JSONB",
                "ALTER TABLE research_agent_v5_runs ADD COLUMN IF NOT EXISTS grounding_warnings_payload JSONB",
            ]
        )

        run_statements(
            [
                """
                CREATE TABLE IF NOT EXISTS research_agent_v5_sections (
                    id SERIAL PRIMARY KEY,
                    run_id INTEGER NOT NULL REFERENCES research_agent_v5_runs(id) ON DELETE CASCADE,
                    section_id VARCHAR(80) NOT NULL,
                    title TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    key_points JSONB NOT NULL DEFAULT '[]'::jsonb,
                    related_question_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
                    citation_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
                    quote_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
                    confidence DOUBLE PRECISION NOT NULL DEFAULT 0.0,
                    position INTEGER NOT NULL DEFAULT 1,
                    created_at TIMESTAMP NOT NULL DEFAULT NOW()
                )
                """,
                """
                CREATE TABLE IF NOT EXISTS research_agent_v5_claim_audit (
                    id SERIAL PRIMARY KEY,
                    run_id INTEGER NOT NULL REFERENCES research_agent_v5_runs(id) ON DELETE CASCADE,
                    section_row_id INTEGER REFERENCES research_agent_v5_sections(id) ON DELETE SET NULL,
                    claim_id VARCHAR(120) NOT NULL,
                    claim_text TEXT NOT NULL,
                    citation_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
                    quote_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
                    supported BOOLEAN NOT NULL DEFAULT false,
                    support_score DOUBLE PRECISION NOT NULL DEFAULT 0.0,
                    rationale TEXT,
                    created_at TIMESTAMP NOT NULL DEFAULT NOW()
                )
                """,
            ]
        )

        run_statements(
            [
                "CREATE INDEX IF NOT EXISTS idx_research_v5_sections_run_id ON research_agent_v5_sections (run_id)",
                "CREATE INDEX IF NOT EXISTS idx_research_v5_sections_pos ON research_agent_v5_sections (run_id, position)",
                "CREATE INDEX IF NOT EXISTS idx_research_v5_claim_audit_run_id ON research_agent_v5_claim_audit (run_id)",
                "CREATE INDEX IF NOT EXISTS idx_research_v5_claim_audit_section_id ON research_agent_v5_claim_audit (section_row_id)",
            ]
        )

        logger.info("Migration complete: add_research_v5_phase2_reporting")


if __name__ == "__main__":
    run_migration()
