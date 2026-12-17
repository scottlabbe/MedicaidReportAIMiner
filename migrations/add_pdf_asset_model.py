"""Add the immutable PDF asset ledger and report-to-asset inventory view.

This migration is additive and idempotent. It does not scan, move, copy, or delete
files and it does not populate links. Run the reconciliation CLI separately after
reviewing a dry-run manifest.
"""

from pathlib import Path
import sys

from sqlalchemy import text


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import app, db


STATEMENTS = [
    """
    CREATE TABLE IF NOT EXISTS asset_reconciliation_runs (
        id UUID PRIMARY KEY,
        mode VARCHAR(20) NOT NULL,
        status VARCHAR(20) NOT NULL DEFAULT 'running',
        actor VARCHAR(120) NOT NULL,
        host VARCHAR(255),
        code_revision VARCHAR(80),
        validator_version VARCHAR(80) NOT NULL,
        selection_scope JSONB NOT NULL DEFAULT '{}'::jsonb,
        summary JSONB NOT NULL DEFAULT '{}'::jsonb,
        inventory_path TEXT,
        proposals_path TEXT,
        results_path TEXT,
        manifest_sha256 VARCHAR(64),
        started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        completed_at TIMESTAMPTZ,
        CONSTRAINT ck_asset_reconciliation_runs_mode
            CHECK (mode IN ('inventory', 'dry_run', 'apply', 'verify')),
        CONSTRAINT ck_asset_reconciliation_runs_status
            CHECK (status IN ('running', 'completed', 'partial', 'failed'))
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS ix_asset_reconciliation_runs_started
    ON asset_reconciliation_runs (started_at)
    """,
    """
    CREATE TABLE IF NOT EXISTS document_assets (
        id UUID PRIMARY KEY,
        raw_sha256 VARCHAR(64) NOT NULL UNIQUE,
        byte_size BIGINT NOT NULL,
        media_type VARCHAR(120) NOT NULL,
        extension VARCHAR(20) NOT NULL,
        storage_key TEXT NOT NULL UNIQUE,
        validation_status VARCHAR(24) NOT NULL,
        page_count INTEGER,
        text_sha256 VARCHAR(64),
        extractable_text_chars BIGINT,
        first_seen_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        first_seen_path TEXT,
        first_seen_run_id UUID REFERENCES asset_reconciliation_runs(id) ON DELETE SET NULL,
        validated_at TIMESTAMPTZ,
        validator_name VARCHAR(120),
        validator_version VARCHAR(80),
        CONSTRAINT ck_document_assets_validation_status
            CHECK (validation_status IN
                ('verified_pdf', 'invalid_format', 'corrupt', 'quarantined'))
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS ix_document_assets_text_sha256
    ON document_assets (text_sha256)
    """,
    """
    CREATE TABLE IF NOT EXISTS report_asset_links (
        id UUID PRIMARY KEY,
        report_id INTEGER NOT NULL REFERENCES reports(id) ON DELETE RESTRICT,
        asset_id UUID NOT NULL REFERENCES document_assets(id) ON DELETE RESTRICT,
        role VARCHAR(24) NOT NULL DEFAULT 'primary_report',
        is_primary BOOLEAN NOT NULL DEFAULT TRUE,
        link_basis VARCHAR(24) NOT NULL,
        review_status VARCHAR(20) NOT NULL DEFAULT 'verified',
        source_url TEXT,
        linked_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        linked_by VARCHAR(120) NOT NULL,
        run_id UUID REFERENCES asset_reconciliation_runs(id) ON DELETE SET NULL,
        superseded_at TIMESTAMPTZ,
        superseded_by_asset_id UUID REFERENCES document_assets(id) ON DELETE RESTRICT,
        superseded_by_run_id UUID REFERENCES asset_reconciliation_runs(id) ON DELETE SET NULL,
        CONSTRAINT uq_report_asset_link UNIQUE (report_id, asset_id, role),
        CONSTRAINT ck_report_asset_links_role
            CHECK (role IN
                ('primary_report', 'revised_report', 'appendix', 'supplement')),
        CONSTRAINT ck_report_asset_links_basis
            CHECK (link_basis IN
                ('raw_sha256', 'text_sha256', 'legacy_path', 'source_url', 'manual')),
        CONSTRAINT ck_report_asset_links_review_status
            CHECK (review_status IN
                ('verified', 'provisional', 'rejected', 'superseded'))
    )
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS uq_report_asset_one_active_primary
    ON report_asset_links (report_id)
    WHERE is_primary
      AND review_status IN ('verified', 'provisional')
      AND superseded_at IS NULL
    """,
    """
    CREATE INDEX IF NOT EXISTS ix_report_asset_links_asset
    ON report_asset_links (asset_id)
    """,
    """
    CREATE TABLE IF NOT EXISTS asset_derivatives (
        id UUID PRIMARY KEY,
        source_asset_id UUID NOT NULL REFERENCES document_assets(id) ON DELETE RESTRICT,
        kind VARCHAR(32) NOT NULL,
        format VARCHAR(40) NOT NULL,
        storage_key TEXT NOT NULL UNIQUE,
        raw_sha256 VARCHAR(64),
        byte_size BIGINT,
        recipe_name VARCHAR(120) NOT NULL,
        recipe_version VARCHAR(80) NOT NULL,
        configuration_sha256 VARCHAR(64) NOT NULL,
        schema_version VARCHAR(80),
        status VARCHAR(20) NOT NULL DEFAULT 'pending',
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        error_message TEXT,
        CONSTRAINT uq_asset_derivative_recipe UNIQUE
            (source_asset_id, kind, recipe_version, configuration_sha256),
        CONSTRAINT ck_asset_derivatives_kind
            CHECK (kind IN ('structured_document', 'normalized_markdown',
                'plain_text', 'retrieval_chunks', 'page_images')),
        CONSTRAINT ck_asset_derivatives_status
            CHECK (status IN ('pending', 'completed', 'failed', 'superseded'))
    )
    """,
    """
    CREATE OR REPLACE VIEW report_pdf_inventory_v AS
    SELECT
        r.id AS report_id,
        r.source_uid AS report_source_uid,
        r.report_title,
        r.hidden,
        r.lifecycle_status,
        r.file_hash AS legacy_raw_sha256,
        r.content_sha256 AS legacy_text_sha256,
        r.pdf_storage_path AS legacy_storage_path,
        l.id AS link_id,
        l.asset_id,
        l.role,
        l.review_status,
        l.link_basis,
        l.linked_at,
        a.raw_sha256,
        a.text_sha256,
        a.storage_key,
        a.validation_status,
        a.byte_size,
        a.page_count,
        CASE
            WHEN l.id IS NULL THEN 'missing_asset_link'
            WHEN l.review_status = 'superseded' THEN 'superseded'
            WHEN a.validation_status <> 'verified_pdf' THEN 'invalid_asset'
            WHEN l.review_status = 'verified' THEN 'verified'
            ELSE 'needs_review'
        END AS inventory_status
    FROM reports r
    LEFT JOIN report_asset_links l
      ON l.report_id = r.id
     AND l.is_primary
     AND l.superseded_at IS NULL
     AND l.review_status IN ('verified', 'provisional')
    LEFT JOIN document_assets a ON a.id = l.asset_id
    """,
]


def main() -> None:
    with app.app_context():
        try:
            for statement in STATEMENTS:
                db.session.execute(text(statement))
            db.session.commit()
        except Exception:
            db.session.rollback()
            raise
    print("PDF asset model migration complete")


if __name__ == "__main__":
    main()
