"""Add the parse ledger, link derivatives to parses, and the parse inventory view.

This migration is additive and idempotent. It does not parse, enqueue, or read
any file, and it does not change report, RAG, embedding, or visibility data.
Requires migrations/add_pdf_asset_model.py.
"""

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


STATEMENTS = [
    """
    CREATE TABLE IF NOT EXISTS asset_parses (
        id UUID PRIMARY KEY,
        asset_id UUID NOT NULL REFERENCES document_assets(id) ON DELETE RESTRICT,
        source_raw_sha256 VARCHAR(64) NOT NULL,
        recipe_name VARCHAR(120) NOT NULL,
        recipe_version VARCHAR(80) NOT NULL,
        configuration_sha256 VARCHAR(64) NOT NULL,
        quality_recipe VARCHAR(80),
        block_schema_version VARCHAR(80),
        document_sha256 VARCHAR(64),
        status VARCHAR(20) NOT NULL DEFAULT 'pending',
        grade VARCHAR(10),
        grade_reasons JSONB,
        quality_summary JSONB,
        table_grade_counts JSONB,
        image_only_pages JSONB,
        fail_decision VARCHAR(20),
        fail_decided_by VARCHAR(120),
        fail_decided_at TIMESTAMPTZ,
        fail_decision_note TEXT,
        converter_version VARCHAR(40),
        converter_core_version VARCHAR(40),
        environment_lock_sha256 VARCHAR(64),
        model_manifest_sha256 VARCHAR(64),
        device VARCHAR(20),
        code_revision VARCHAR(80),
        bundle_storage_key TEXT UNIQUE,
        manifest_sha256 VARCHAR(64),
        page_count INTEGER,
        block_count INTEGER,
        table_count INTEGER,
        figure_count INTEGER,
        char_count BIGINT,
        request_run_uid UUID,
        requested_by VARCHAR(120) NOT NULL,
        requested_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        locked_by VARCHAR(160),
        lease_expires_at TIMESTAMPTZ,
        attempt_count INTEGER NOT NULL DEFAULT 0,
        max_attempts INTEGER NOT NULL DEFAULT 3,
        started_at TIMESTAMPTZ,
        completed_at TIMESTAMPTZ,
        duration_seconds DOUBLE PRECISION,
        error_class VARCHAR(40),
        error_message TEXT,
        CONSTRAINT uq_asset_parses_recipe UNIQUE (asset_id, recipe_version),
        CONSTRAINT ck_asset_parses_status
            CHECK (status IN ('pending', 'running', 'completed', 'failed', 'superseded')),
        CONSTRAINT ck_asset_parses_grade
            CHECK (grade IN ('pass', 'review', 'fail')),
        CONSTRAINT ck_asset_parses_grade_when_completed
            CHECK (status = 'superseded' OR (status = 'completed') = (grade IS NOT NULL)),
        CONSTRAINT ck_asset_parses_bundle_when_completed
            CHECK (status <> 'completed' OR
                (bundle_storage_key IS NOT NULL AND manifest_sha256 IS NOT NULL
                 AND document_sha256 IS NOT NULL)),
        CONSTRAINT ck_asset_parses_lease_when_running
            CHECK ((status = 'running') =
                (locked_by IS NOT NULL AND lease_expires_at IS NOT NULL)),
        CONSTRAINT ck_asset_parses_fail_decision
            CHECK (fail_decision IN ('accepted', 'rejected')),
        CONSTRAINT ck_asset_parses_fail_decision_complete
            CHECK (fail_decision IS NULL OR
                (grade = 'fail' AND fail_decided_by IS NOT NULL
                 AND fail_decided_at IS NOT NULL))
    )
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS uq_asset_parses_current
    ON asset_parses (asset_id, recipe_name)
    WHERE status <> 'superseded'
    """,
    """
    CREATE INDEX IF NOT EXISTS ix_asset_parses_queue
    ON asset_parses (status, requested_at)
    """,
    """
    ALTER TABLE asset_derivatives
        ADD COLUMN IF NOT EXISTS parse_id UUID REFERENCES asset_parses(id) ON DELETE RESTRICT,
        ADD COLUMN IF NOT EXISTS file_count INTEGER
    """,
    """
    CREATE INDEX IF NOT EXISTS ix_asset_derivatives_parse
    ON asset_derivatives (parse_id)
    """,
    """
    ALTER TABLE asset_derivatives
        DROP CONSTRAINT IF EXISTS ck_asset_derivatives_kind
    """,
    """
    ALTER TABLE asset_derivatives
        ADD CONSTRAINT ck_asset_derivatives_kind
        CHECK (kind IN ('structured_document', 'normalized_markdown',
            'plain_text', 'retrieval_chunks', 'page_images', 'manifest',
            'block_index', 'table_set', 'figure_set', 'page_markdown',
            'quality_report'))
    """,
    """
    CREATE OR REPLACE VIEW report_parse_inventory_v AS
    SELECT
        r.id AS report_id,
        r.source_uid AS report_source_uid,
        r.report_title,
        r.hidden,
        r.lifecycle_status,
        a.id AS asset_id,
        a.raw_sha256,
        a.storage_key AS asset_storage_key,
        p.id AS parse_id,
        p.recipe_version,
        p.status AS parse_status,
        p.grade,
        p.table_grade_counts,
        p.image_only_pages,
        p.bundle_storage_key,
        p.manifest_sha256,
        p.document_sha256,
        p.error_class,
        p.error_message,
        p.completed_at,
        CASE
            WHEN a.id IS NULL THEN 'no_asset'
            WHEN p.id IS NULL THEN 'not_enqueued'
            WHEN p.status IN ('pending', 'running') THEN 'parse_pending'
            WHEN p.status = 'failed' THEN 'parse_failed'
            WHEN p.grade = 'fail' AND p.fail_decision IS NULL THEN 'parse_review'
            ELSE 'ok'
        END AS parse_inventory_status
    FROM reports r
    LEFT JOIN report_asset_links l
      ON l.report_id = r.id
     AND l.is_primary
     AND l.superseded_at IS NULL
     AND l.review_status = 'verified'
    LEFT JOIN document_assets a
      ON a.id = l.asset_id
     AND a.validation_status = 'verified_pdf'
    LEFT JOIN asset_parses p
      ON p.asset_id = a.id
     AND p.recipe_name = 'accurate-layout-text'
     AND p.status <> 'superseded'
    """,
]


def main() -> None:
    from sqlalchemy import text

    from app import app, db

    with app.app_context():
        try:
            for statement in STATEMENTS:
                db.session.execute(text(statement))
            db.session.commit()
        except Exception:
            db.session.rollback()
            raise
    print("Report parsing migration complete")


if __name__ == "__main__":
    main()
