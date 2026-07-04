"""Add and backfill durable source UUIDs for reports and extracted entities."""

from __future__ import annotations

import os
import sys
import uuid
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sqlalchemy import text

from app import app, db
from utils.source_identity import entity_source_uid, entity_text_sha256


ENTITY_TABLES = (
    ("findings", "finding", "finding_text"),
    ("recommendations", "recommendation", "recommendation_text"),
    ("objectives", "objective", "objective_text"),
)


def add_columns() -> None:
    db.session.execute(text("ALTER TABLE reports ADD COLUMN IF NOT EXISTS source_uid UUID"))
    for table_name, _, _ in ENTITY_TABLES:
        db.session.execute(
            text(f"ALTER TABLE {table_name} ADD COLUMN IF NOT EXISTS source_uid UUID")
        )
    db.session.commit()


def backfill_reports() -> None:
    report_ids = db.session.execute(
        text("SELECT id FROM reports WHERE source_uid IS NULL ORDER BY id")
    ).scalars()
    for report_id in report_ids:
        db.session.execute(
            text("UPDATE reports SET source_uid = :source_uid WHERE id = :report_id"),
            {"source_uid": uuid.uuid4(), "report_id": report_id},
        )
    db.session.commit()


def backfill_entities() -> None:
    for table_name, entity_type, text_column in ENTITY_TABLES:
        rows = db.session.execute(
            text(
                f"""
                SELECT entity.id, entity.report_id, entity.{text_column}, reports.source_uid
                FROM {table_name} AS entity
                JOIN reports ON reports.id = entity.report_id
                WHERE entity.source_uid IS NULL
                ORDER BY entity.report_id, entity.id
                """
            )
        ).mappings()
        occurrence_counts: dict[tuple[int, str], int] = defaultdict(int)
        for row in rows:
            text_hash = entity_text_sha256(row[text_column])
            occurrence_key = (row["report_id"], text_hash)
            occurrence_index = occurrence_counts[occurrence_key]
            occurrence_counts[occurrence_key] += 1
            source_uid = entity_source_uid(
                row["source_uid"],
                entity_type,
                row[text_column],
                occurrence_index,
            )
            db.session.execute(
                text(
                    f"UPDATE {table_name} SET source_uid = :source_uid WHERE id = :entity_id"
                ),
                {"source_uid": source_uid, "entity_id": row["id"]},
            )
        db.session.commit()


def add_constraints_and_indexes() -> None:
    db.session.execute(text("ALTER TABLE reports ALTER COLUMN source_uid SET NOT NULL"))
    db.session.execute(
        text(
            "CREATE UNIQUE INDEX IF NOT EXISTS uq_reports_source_uid "
            "ON reports (source_uid)"
        )
    )
    for table_name, _, _ in ENTITY_TABLES:
        db.session.execute(
            text(f"ALTER TABLE {table_name} ALTER COLUMN source_uid SET NOT NULL")
        )
        db.session.execute(
            text(
                f"CREATE UNIQUE INDEX IF NOT EXISTS uq_{table_name}_source_uid "
                f"ON {table_name} (source_uid)"
            )
        )
    db.session.commit()


def run_migration() -> None:
    with app.app_context():
        add_columns()
        backfill_reports()
        backfill_entities()
        add_constraints_and_indexes()


if __name__ == "__main__":
    run_migration()
