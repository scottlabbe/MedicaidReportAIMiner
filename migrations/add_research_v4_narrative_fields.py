"""Migration: add narrative report fields for research_agent_v4_runs."""
import os
import sys

from sqlalchemy import text

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import app, db

import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def run_migration() -> None:
    statements = [
        "ALTER TABLE research_agent_v4_runs ADD COLUMN IF NOT EXISTS report_markdown_public TEXT",
        "ALTER TABLE research_agent_v4_runs ADD COLUMN IF NOT EXISTS report_appendix_markdown TEXT",
        "ALTER TABLE research_agent_v4_runs ADD COLUMN IF NOT EXISTS citations_payload JSONB",
        "ALTER TABLE research_agent_v4_runs ADD COLUMN IF NOT EXISTS quotes_payload JSONB",
        "ALTER TABLE research_agent_v4_runs ADD COLUMN IF NOT EXISTS claim_support_payload JSONB",
    ]
    with app.app_context():
        logger.info("Starting migration: add_research_v4_narrative_fields")
        for sql in statements:
            db.session.execute(text(sql))
        db.session.commit()
        logger.info("Migration complete: add_research_v4_narrative_fields")


if __name__ == "__main__":
    run_migration()
