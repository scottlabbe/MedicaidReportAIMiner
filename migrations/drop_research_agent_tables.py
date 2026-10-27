"""Migration: drop all research agent tables (v3/v4/v5).

The research agent feature no longer persists to the database; its output
lives in exported files. Table data was backed up to CSV under backups/
before this migration was run (2026-07-08).
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import app, db
from sqlalchemy import text
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Child tables first, then parents (FK order).
TABLES = [
    "research_agent_v5_claim_audit",
    "research_agent_v5_sections",
    "research_agent_v5_learning_updates",
    "research_agent_v5_events",
    "research_agent_v5_attempts",
    "research_agent_v5_questions",
    "research_agent_v5_runs",
    "research_agent_v4_events",
    "research_agent_v4_followups",
    "research_agent_v4_sql_attempts",
    "research_agent_v4_subquestions",
    "research_agent_v4_runs",
    "research_agent_runs",
]


def drop_tables() -> None:
    for table in TABLES:
        logger.info("Dropping table %s", table)
        db.session.execute(text(f"DROP TABLE IF EXISTS {table} CASCADE"))
    db.session.commit()
    logger.info("Dropped %d research agent tables", len(TABLES))


if __name__ == "__main__":
    with app.app_context():
        drop_tables()
