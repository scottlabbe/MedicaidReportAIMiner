"""Extend entity_anchors with parsed-source references.

Additive and idempotent. It writes no anchor and does not change findings,
recommendations, objectives, reports, RAG, or embedding data.
Requires migrations/add_report_parsing.py.
"""

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


STATEMENTS = [
    """
    ALTER TABLE entity_anchors
        ADD COLUMN IF NOT EXISTS asset_id UUID REFERENCES document_assets(id) ON DELETE RESTRICT,
        ADD COLUMN IF NOT EXISTS parse_id UUID REFERENCES asset_parses(id) ON DELETE RESTRICT,
        ADD COLUMN IF NOT EXISTS block_ref VARCHAR(100),
        ADD COLUMN IF NOT EXISTS page_end INTEGER,
        ADD COLUMN IF NOT EXISTS bbox JSONB,
        ADD COLUMN IF NOT EXISTS anchor_status VARCHAR(20),
        ADD COLUMN IF NOT EXISTS supporting JSONB,
        ADD COLUMN IF NOT EXISTS candidates JSONB,
        ADD COLUMN IF NOT EXISTS quantities JSONB,
        ADD COLUMN IF NOT EXISTS numbers_supported BOOLEAN,
        ADD COLUMN IF NOT EXISTS entity_text_sha256 VARCHAR(64),
        ADD COLUMN IF NOT EXISTS anchor_recipe VARCHAR(80),
        ADD COLUMN IF NOT EXISTS anchor_run_uid UUID,
        ADD COLUMN IF NOT EXISTS anchored_at TIMESTAMPTZ
    """,
    """
    ALTER TABLE entity_anchors
        DROP CONSTRAINT IF EXISTS ck_entity_anchors_status
    """,
    """
    ALTER TABLE entity_anchors
        ADD CONSTRAINT ck_entity_anchors_status
        CHECK (anchor_status IN ('strong', 'likely', 'unanchored')
               AND (anchor_status = 'unanchored') = (block_ref IS NULL)
               AND parse_id IS NOT NULL AND asset_id IS NOT NULL
               OR anchor_status IS NULL)
    """,
    """
    CREATE INDEX IF NOT EXISTS ix_entity_anchors_report
    ON entity_anchors (report_pk)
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
    print("Source anchor migration complete")


if __name__ == "__main__":
    main()
