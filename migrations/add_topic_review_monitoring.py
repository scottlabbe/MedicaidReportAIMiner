"""Add agent-review provenance and audit-monitoring columns to topic reviews."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sqlalchemy import text

from app import app, db


DDL = """
ALTER TABLE topic_report_reviews
    ADD COLUMN IF NOT EXISTS review_origin VARCHAR(20) NOT NULL DEFAULT 'human';

ALTER TABLE topic_report_reviews
    ADD COLUMN IF NOT EXISTS auto_flags JSONB NOT NULL DEFAULT '[]'::jsonb;

ALTER TABLE topic_report_reviews
    ADD COLUMN IF NOT EXISTS audit_status VARCHAR(20) NOT NULL DEFAULT 'not_required';

ALTER TABLE topic_report_reviews
    ADD COLUMN IF NOT EXISTS audited_by VARCHAR(120);

ALTER TABLE topic_report_reviews
    ADD COLUMN IF NOT EXISTS audited_at TIMESTAMP;

ALTER TABLE topic_report_reviews
    DROP CONSTRAINT IF EXISTS ck_topic_report_reviews_origin;

ALTER TABLE topic_report_reviews
    ADD CONSTRAINT ck_topic_report_reviews_origin
    CHECK (review_origin IN ('human', 'agent'));

ALTER TABLE topic_report_reviews
    DROP CONSTRAINT IF EXISTS ck_topic_report_reviews_audit_status;

ALTER TABLE topic_report_reviews
    ADD CONSTRAINT ck_topic_report_reviews_audit_status
    CHECK (audit_status IN ('not_required', 'unaudited', 'endorsed', 'corrected'));

CREATE INDEX IF NOT EXISTS ix_topic_report_reviews_origin_audit
    ON topic_report_reviews(review_origin, audit_status);
"""


def run_migration() -> None:
    with app.app_context():
        with db.engine.begin() as connection:
            for statement in DDL.split(";"):
                if statement.strip():
                    connection.execute(text(statement))


if __name__ == "__main__":
    run_migration()
