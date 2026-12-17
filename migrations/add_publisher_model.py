"""Add canonical publishers without changing reports.audit_organization."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sqlalchemy import text

from app import app, db
from services.publisher.registry import (
    load_publisher_registry,
    normalize_publisher_name,
)


DDL = (
    """
    CREATE TABLE IF NOT EXISTS publishers (
        key VARCHAR(120) PRIMARY KEY,
        display_name VARCHAR(255) NOT NULL UNIQUE,
        jurisdiction_code VARCHAR(2)
            REFERENCES jurisdictions(code) ON DELETE RESTRICT,
        active BOOLEAN NOT NULL DEFAULT TRUE,
        created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
        updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS publisher_aliases (
        normalized_alias VARCHAR(255) PRIMARY KEY,
        raw_alias VARCHAR(255) NOT NULL,
        publisher_key VARCHAR(120) NOT NULL
            REFERENCES publishers(key) ON DELETE RESTRICT,
        created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
    )
    """,
    "ALTER TABLE publishers ALTER COLUMN jurisdiction_code DROP NOT NULL",
    "ALTER TABLE reports ADD COLUMN IF NOT EXISTS publisher_name_raw VARCHAR(255)",
    "ALTER TABLE reports ADD COLUMN IF NOT EXISTS publisher_key VARCHAR(120)",
    "ALTER TABLE reports ADD COLUMN IF NOT EXISTS publisher_resolution_method VARCHAR(40)",
    "ALTER TABLE reports ADD COLUMN IF NOT EXISTS publisher_rule_version VARCHAR(80)",
    "ALTER TABLE reports ADD COLUMN IF NOT EXISTS publisher_reviewed_at TIMESTAMPTZ",
    "ALTER TABLE reports ADD COLUMN IF NOT EXISTS publisher_reviewed_by VARCHAR(120)",
    """
    DO $$ BEGIN
        ALTER TABLE reports ADD CONSTRAINT fk_reports_publisher
            FOREIGN KEY (publisher_key)
            REFERENCES publishers(key) ON DELETE RESTRICT;
    EXCEPTION WHEN duplicate_object THEN NULL;
    END $$
    """,
    """
    CREATE INDEX IF NOT EXISTS ix_reports_publisher_key
        ON reports(publisher_key)
    """,
)


def seed_registry(connection) -> None:
    registry = load_publisher_registry()
    connection.execute(
        text(
            """
            INSERT INTO publishers (key, display_name, jurisdiction_code, active)
            VALUES (:key, :display_name, :jurisdiction_code, TRUE)
            ON CONFLICT (key) DO UPDATE SET
                display_name = EXCLUDED.display_name,
                jurisdiction_code = EXCLUDED.jurisdiction_code,
                active = TRUE,
                updated_at = CURRENT_TIMESTAMP
            """
        ),
        [
            {
                "key": publisher.key,
                "display_name": publisher.display_name,
                "jurisdiction_code": publisher.jurisdiction_code,
            }
            for publisher in registry.publishers
        ],
    )
    connection.execute(
        text(
            """
            INSERT INTO publisher_aliases (
                normalized_alias, raw_alias, publisher_key
            )
            VALUES (:normalized_alias, :raw_alias, :publisher_key)
            ON CONFLICT (normalized_alias) DO UPDATE SET
                raw_alias = EXCLUDED.raw_alias,
                publisher_key = EXCLUDED.publisher_key
            """
        ),
        [
            {
                "normalized_alias": normalize_publisher_name(alias),
                "raw_alias": alias,
                "publisher_key": publisher.key,
            }
            for publisher in registry.publishers
            for alias in publisher.aliases
        ],
    )


def run_migration() -> None:
    with app.app_context():
        with db.engine.begin() as connection:
            for statement in DDL:
                connection.execute(text(statement))
            seed_registry(connection)


if __name__ == "__main__":
    run_migration()
