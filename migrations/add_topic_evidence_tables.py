"""Create extraction-side topic classification, review, and export tables."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sqlalchemy import text

from app import app, db


DDL = """
CREATE TABLE IF NOT EXISTS topic_taxonomy_revisions (
    id UUID PRIMARY KEY,
    version VARCHAR(80) NOT NULL UNIQUE,
    schema_version VARCHAR(80) NOT NULL,
    definition_sha256 VARCHAR(64) NOT NULL UNIQUE,
    definitions JSONB NOT NULL,
    imported_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    superseded_at TIMESTAMP
);

CREATE TABLE IF NOT EXISTS topic_prompt_revisions (
    id UUID PRIMARY KEY,
    version VARCHAR(80) NOT NULL UNIQUE,
    template TEXT NOT NULL,
    template_sha256 VARCHAR(64) NOT NULL UNIQUE,
    output_schema_version VARCHAR(80) NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    retired_at TIMESTAMP
);

CREATE TABLE IF NOT EXISTS topic_classification_runs (
    id UUID PRIMARY KEY,
    taxonomy_revision_id UUID NOT NULL REFERENCES topic_taxonomy_revisions(id) ON DELETE RESTRICT,
    prompt_revision_id UUID NOT NULL REFERENCES topic_prompt_revisions(id) ON DELETE RESTRICT,
    provider VARCHAR(40) NOT NULL,
    model VARCHAR(120) NOT NULL,
    model_revision VARCHAR(120),
    parameters JSONB NOT NULL DEFAULT '{}'::jsonb,
    code_revision VARCHAR(80) NOT NULL,
    status VARCHAR(20) NOT NULL DEFAULT 'queued'
        CHECK (status IN ('queued', 'running', 'completed', 'partial', 'failed', 'cancelled')),
    initiated_by VARCHAR(120) NOT NULL,
    started_at TIMESTAMP,
    completed_at TIMESTAMP,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    estimated_cost DOUBLE PRECISION NOT NULL DEFAULT 0,
    error_summary TEXT
);

CREATE TABLE IF NOT EXISTS topic_classification_inputs (
    id UUID PRIMARY KEY,
    run_id UUID NOT NULL REFERENCES topic_classification_runs(id) ON DELETE CASCADE,
    report_id INTEGER NOT NULL REFERENCES reports(id) ON DELETE RESTRICT,
    report_source_uid UUID NOT NULL,
    report_content_sha256 VARCHAR(64) NOT NULL,
    classifier_input_sha256 VARCHAR(64) NOT NULL,
    payload JSONB NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT uq_topic_input_run_report UNIQUE (run_id, report_source_uid)
);

CREATE TABLE IF NOT EXISTS topic_proposals (
    id UUID PRIMARY KEY,
    input_id UUID NOT NULL REFERENCES topic_classification_inputs(id) ON DELETE CASCADE,
    topic_key VARCHAR(80) NOT NULL,
    proposed_state VARCHAR(20) NOT NULL
        CHECK (proposed_state IN ('include', 'exclude', 'uncertain', 'invalid')),
    model_rationale TEXT,
    model_confidence DOUBLE PRECISION
        CHECK (model_confidence IS NULL OR (model_confidence >= 0 AND model_confidence <= 1)),
    raw_output_fragment JSONB,
    validation_errors JSONB NOT NULL DEFAULT '[]'::jsonb,
    origin VARCHAR(20) NOT NULL DEFAULT 'model' CHECK (origin IN ('model', 'manual')),
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT uq_topic_proposal_input_key UNIQUE (input_id, topic_key)
);

CREATE TABLE IF NOT EXISTS topic_classification_attempts (
    id UUID PRIMARY KEY,
    input_id UUID NOT NULL REFERENCES topic_classification_inputs(id) ON DELETE CASCADE,
    attempt_number INTEGER NOT NULL,
    status VARCHAR(20) NOT NULL DEFAULT 'running'
        CHECK (status IN ('running', 'completed', 'failed')),
    raw_response JSONB,
    error_details TEXT,
    started_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    completed_at TIMESTAMP,
    CONSTRAINT uq_topic_classification_attempt_input_number
        UNIQUE (input_id, attempt_number)
);

CREATE TABLE IF NOT EXISTS topic_proposal_finding_evidence (
    proposal_id UUID NOT NULL REFERENCES topic_proposals(id) ON DELETE CASCADE,
    finding_source_uid UUID NOT NULL,
    finding_id INTEGER NOT NULL REFERENCES findings(id) ON DELETE RESTRICT,
    text_sha256 VARCHAR(64) NOT NULL,
    snapshot TEXT NOT NULL,
    rank INTEGER NOT NULL CHECK (rank > 0),
    model_explanation TEXT,
    PRIMARY KEY (proposal_id, finding_source_uid)
);

CREATE TABLE IF NOT EXISTS topic_proposal_recommendation_evidence (
    proposal_id UUID NOT NULL REFERENCES topic_proposals(id) ON DELETE CASCADE,
    recommendation_source_uid UUID NOT NULL,
    recommendation_id INTEGER NOT NULL REFERENCES recommendations(id) ON DELETE RESTRICT,
    text_sha256 VARCHAR(64) NOT NULL,
    snapshot TEXT NOT NULL,
    rank INTEGER NOT NULL CHECK (rank > 0),
    model_explanation TEXT,
    PRIMARY KEY (proposal_id, recommendation_source_uid)
);

CREATE TABLE IF NOT EXISTS topic_proposal_report_evidence (
    proposal_id UUID NOT NULL REFERENCES topic_proposals(id) ON DELETE CASCADE,
    field_name VARCHAR(80) NOT NULL
        CHECK (field_name IN (
            'report_title', 'audit_organization', 'audit_scope',
            'overall_conclusion', 'potential_objective_summary'
        )),
    value_sha256 VARCHAR(64) NOT NULL,
    snapshot TEXT NOT NULL,
    rank INTEGER NOT NULL CHECK (rank > 0),
    model_explanation TEXT,
    PRIMARY KEY (proposal_id, field_name)
);

CREATE TABLE IF NOT EXISTS topic_report_reviews (
    id UUID PRIMARY KEY,
    input_id UUID NOT NULL REFERENCES topic_classification_inputs(id) ON DELETE RESTRICT,
    state VARCHAR(20) NOT NULL DEFAULT 'in_progress'
        CHECK (state IN ('in_progress', 'complete', 'reopened', 'superseded')),
    reviewer_id VARCHAR(120) NOT NULL,
    reviewed_at TIMESTAMP,
    final_assignment_sha256 VARCHAR(64),
    notes TEXT,
    supersedes_review_id UUID REFERENCES topic_report_reviews(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS topic_review_decisions (
    id UUID PRIMARY KEY,
    review_id UUID NOT NULL REFERENCES topic_report_reviews(id) ON DELETE CASCADE,
    proposal_id UUID NOT NULL REFERENCES topic_proposals(id) ON DELETE RESTRICT,
    decision VARCHAR(20) NOT NULL
        CHECK (decision IN ('approve', 'reject', 'ambiguous', 'corrected')),
    final_state VARCHAR(20) NOT NULL
        CHECK (final_state IN ('include', 'exclude', 'ambiguous')),
    final_rationale TEXT NOT NULL,
    final_evidence JSONB NOT NULL DEFAULT '[]'::jsonb,
    reason TEXT,
    reviewer_id VARCHAR(120) NOT NULL,
    decided_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    supersedes_decision_id UUID REFERENCES topic_review_decisions(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS topic_export_records (
    id UUID PRIMARY KEY,
    bundle_id UUID NOT NULL UNIQUE,
    schema_version VARCHAR(80) NOT NULL,
    payload_sha256 VARCHAR(64) NOT NULL UNIQUE,
    taxonomy_revision_id UUID NOT NULL REFERENCES topic_taxonomy_revisions(id) ON DELETE RESTRICT,
    created_by VARCHAR(120) NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    report_count INTEGER NOT NULL,
    assignment_count INTEGER NOT NULL,
    path TEXT NOT NULL,
    signature_key_id VARCHAR(120) NOT NULL,
    status VARCHAR(20) NOT NULL DEFAULT 'created'
        CHECK (status IN ('created', 'delivered', 'accepted', 'rejected')),
    website_receipt JSONB
);

CREATE INDEX IF NOT EXISTS ix_topic_classification_runs_status_started
    ON topic_classification_runs(status, started_at);
CREATE INDEX IF NOT EXISTS ix_topic_inputs_report_digest
    ON topic_classification_inputs(report_source_uid, classifier_input_sha256);
CREATE INDEX IF NOT EXISTS ix_topic_proposals_state_created
    ON topic_proposals(proposed_state, created_at);
CREATE INDEX IF NOT EXISTS ix_topic_classification_attempts_input_started
    ON topic_classification_attempts(input_id, started_at);
CREATE INDEX IF NOT EXISTS ix_topic_report_reviews_state_reviewed
    ON topic_report_reviews(state, reviewed_at);
CREATE UNIQUE INDEX IF NOT EXISTS uq_topic_report_reviews_current_input
    ON topic_report_reviews(input_id) WHERE state <> 'superseded';
CREATE INDEX IF NOT EXISTS ix_topic_review_decisions_proposal_decided
    ON topic_review_decisions(proposal_id, decided_at DESC);
CREATE INDEX IF NOT EXISTS ix_topic_export_records_status_created
    ON topic_export_records(status, created_at);
"""


def run_migration() -> None:
    with app.app_context():
        with db.engine.begin() as connection:
            for statement in DDL.split(";"):
                if statement.strip():
                    connection.execute(text(statement))


if __name__ == "__main__":
    run_migration()
