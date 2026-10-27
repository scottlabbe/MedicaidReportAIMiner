from datetime import datetime
from app import db
from sqlalchemy import Column, Integer, String, Text, Boolean, Float, Date, ForeignKey, DateTime, Table, BigInteger, CheckConstraint, Computed, Index, UniqueConstraint
from sqlalchemy.orm import relationship
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.ext.mutable import MutableDict
from pgvector.sqlalchemy import Vector
import uuid

# Association table for the many-to-many relationship between Report and Keyword
report_keywords_association = Table(
    'report_keywords_association',
    db.Model.metadata,
    Column('report_id', Integer, ForeignKey('reports.id'), primary_key=True),
    Column('keyword_id', Integer, ForeignKey('keywords.id'), primary_key=True)
)

class Report(db.Model):
    __tablename__ = 'reports'
    __table_args__ = (
        CheckConstraint(
            "(status <> 'ready') OR (COALESCE(has_summary, FALSE) AND COALESCE(has_embeddings, FALSE))",
            name='ck_reports_ready_requires_complete_pipelines',
        ),
        Index('ix_reports_content_sha256', 'content_sha256'),
        Index('ix_reports_original_report_source_url', 'original_report_source_url'),
    )
    
    id = Column(Integer, primary_key=True)
    source_uid = Column(UUID(as_uuid=True), default=uuid.uuid4, nullable=False, unique=True)
    report_title = Column(String(255), nullable=False)
    audit_organization = Column(String(255), nullable=False)
    publication_year = Column(Integer, nullable=False)
    publication_month = Column(Integer, nullable=False)
    publication_day = Column(Integer)
    # GENERATED ALWAYS in Postgres; Computed keeps the ORM from writing to it.
    publication_date = Column(Date, Computed(
        "make_date(publication_year, COALESCE(publication_month, 1), COALESCE(publication_day, 1))",
        persisted=True,
    ))
    overall_conclusion = Column(Text)
    llm_insight = Column(Text)
    potential_objective_summary = Column(Text)
    original_report_source_url = Column(String(255))
    state = Column(String(2))
    audit_scope = Column(Text)
    
    # File metadata (no PDF storage)
    original_filename = Column(String(255), nullable=False)
    file_hash = Column(String(64), nullable=False, unique=True)
    # Keeping this for backwards compatibility with existing DB records, but marking as nullable
    pdf_storage_path = Column(String(255), nullable=True, default="")
    file_size_bytes = Column(Integer, nullable=False)
    
    # RAG-related fields
    content_sha256 = Column(String(64), unique=True)  # Content-based hash for deduplication
    pages = Column(Integer)  # Number of pages in the PDF
    featured = Column(Boolean, default=False)
    hidden = Column(Boolean, default=False, nullable=False)
    lifecycle_status = Column(String(20), default='quarantined', nullable=False)
    exclusion_reason = Column(Text)
    exclusion_note = Column(Text)
    excluded_by = Column(String(100))
    excluded_at = Column(DateTime)
    status = Column(String(50), default='processing')
    processing_status = Column(String(50), default='pending')
    error_message = Column(Text)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Unified ingestion tracking fields
    has_summary = Column(Boolean, default=False)  # True if AI extraction completed successfully
    has_embeddings = Column(Boolean, default=False)  # True if chunks/embeddings exist
    summary_status = Column(String(20), default='pending')  # pending, processing, completed, failed
    embedding_status = Column(String(20), default='pending')  # pending, processing, completed, failed
    summary_error = Column(Text)  # Error message if summary extraction failed
    embedding_error = Column(Text)  # Error message if embedding generation failed
    
    # Relationships
    findings = relationship("Finding", back_populates="report", cascade="all, delete-orphan")
    recommendations = relationship("Recommendation", back_populates="report", cascade="all, delete-orphan")
    objectives = relationship("Objective", back_populates="report", cascade="all, delete-orphan")
    glossary_terms = relationship(
        "GlossaryTerm", back_populates="report",
        cascade="all, delete-orphan", order_by="GlossaryTerm.acronym")
    keywords = relationship("Keyword", 
                           secondary=report_keywords_association,
                           back_populates="reports")
    ai_logs = relationship("AIProcessingLog", back_populates="report", cascade="all, delete-orphan")
    
    def __repr__(self):
        return f"<Report {self.report_title}>"


class Finding(db.Model):
    __tablename__ = 'findings'
    
    id = Column(Integer, primary_key=True)
    source_uid = Column(UUID(as_uuid=True), nullable=False, unique=True)
    report_id = Column(Integer, ForeignKey('reports.id'), nullable=False)
    finding_text = Column(Text, nullable=False)
    financial_impact = Column(Float)
    extracted_amount_cents = Column(BigInteger)
    amount_qualifier = Column(Text)
    severity_score = Column(Integer)
    severity_label = Column(String(64))
    severity_reason = Column(Text)
    severity_confidence = Column(Float)
    severity_method = Column(String(20))
    severity_model = Column(String(100))
    severity_needs_review = Column(Boolean, default=False, nullable=False)
    severity_scored_at = Column(DateTime)
    severity_version = Column(Integer, default=1)
    
    # Relationships
    report = relationship("Report", back_populates="findings")
    
    def __repr__(self):
        return f"<Finding {self.id} for Report {self.report_id}>"


class Recommendation(db.Model):
    __tablename__ = 'recommendations'
    
    id = Column(Integer, primary_key=True)
    source_uid = Column(UUID(as_uuid=True), nullable=False, unique=True)
    report_id = Column(Integer, ForeignKey('reports.id'), nullable=False)
    recommendation_text = Column(Text, nullable=False)
    related_finding_id = Column(Integer, ForeignKey('findings.id'))
    category = Column(Text)
    subcategory = Column(Text)
    
    # Relationships
    report = relationship("Report", back_populates="recommendations")
    
    def __repr__(self):
        return f"<Recommendation {self.id} for Report {self.report_id}>"


class Objective(db.Model):
    __tablename__ = 'objectives'
    
    id = Column(Integer, primary_key=True)
    source_uid = Column(UUID(as_uuid=True), nullable=False, unique=True)
    report_id = Column(Integer, ForeignKey('reports.id'), nullable=False)
    objective_text = Column(Text, nullable=False)
    
    # Relationships
    report = relationship("Report", back_populates="objectives")

    def __repr__(self):
        return f"<Objective {self.id} for Report {self.report_id}>"


class GlossaryTerm(db.Model):
    __tablename__ = 'glossary_terms'
    __table_args__ = (
        UniqueConstraint('report_id', 'acronym', name='uq_glossary_report_acronym'),
    )

    id = Column(Integer, primary_key=True)
    source_uid = Column(UUID(as_uuid=True), nullable=False, unique=True)
    report_id = Column(Integer, ForeignKey('reports.id'), nullable=False)
    acronym = Column(String(50), nullable=False)
    definition = Column(Text, nullable=False)
    # 'document' = expansion found in the report text; 'inferred' = model
    # knowledge; 'manual' = edited by a human in the report edit page.
    source = Column(String(20), nullable=False, default='document')
    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    report = relationship("Report", back_populates="glossary_terms")

    def __repr__(self):
        return f"<GlossaryTerm {self.acronym} for Report {self.report_id}>"


class Keyword(db.Model):
    __tablename__ = 'keywords'
    
    id = Column(Integer, primary_key=True)
    keyword_text = Column(String(100), nullable=False, unique=True)
    
    # Relationships - many-to-many with Report
    reports = relationship("Report", 
                         secondary=report_keywords_association,
                         back_populates="keywords")
    
    def __repr__(self):
        return f"<Keyword {self.keyword_text}>"


class AIProcessingLog(db.Model):
    __tablename__ = 'ai_processing_logs'
    
    id = Column(Integer, primary_key=True)
    report_id = Column(Integer, ForeignKey('reports.id'), nullable=False)
    model_name = Column(String(100), nullable=False)
    input_tokens = Column(Integer)
    output_tokens = Column(Integer)
    total_tokens = Column(Integer)
    input_cost = Column(Float)
    output_cost = Column(Float)
    total_cost = Column(Float)
    processing_time_ms = Column(Integer)
    extraction_status = Column(String(50))
    error_details = Column(Text)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    report = relationship("Report", back_populates="ai_logs")
    
    def __repr__(self):
        return f"<AIProcessingLog {self.id} for Report {self.report_id}>"


class TopicTaxonomyRevision(db.Model):
    __tablename__ = 'topic_taxonomy_revisions'

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    version = Column(String(80), nullable=False, unique=True)
    schema_version = Column(String(80), nullable=False)
    definition_sha256 = Column(String(64), nullable=False, unique=True)
    definitions = Column(JSONB, nullable=False)
    imported_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    superseded_at = Column(DateTime)


class TopicPromptRevision(db.Model):
    __tablename__ = 'topic_prompt_revisions'

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    version = Column(String(80), nullable=False, unique=True)
    template = Column(Text, nullable=False)
    template_sha256 = Column(String(64), nullable=False, unique=True)
    output_schema_version = Column(String(80), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    retired_at = Column(DateTime)


class TopicClassificationRun(db.Model):
    __tablename__ = 'topic_classification_runs'
    __table_args__ = (
        CheckConstraint(
            "status IN ('queued', 'running', 'completed', 'partial', 'failed', 'cancelled')",
            name='ck_topic_classification_runs_status',
        ),
        Index('ix_topic_classification_runs_status_started', 'status', 'started_at'),
    )

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    taxonomy_revision_id = Column(
        UUID(as_uuid=True),
        ForeignKey('topic_taxonomy_revisions.id', ondelete='RESTRICT'),
        nullable=False,
    )
    prompt_revision_id = Column(
        UUID(as_uuid=True),
        ForeignKey('topic_prompt_revisions.id', ondelete='RESTRICT'),
        nullable=False,
    )
    provider = Column(String(40), nullable=False)
    model = Column(String(120), nullable=False)
    model_revision = Column(String(120))
    parameters = Column(JSONB, nullable=False, default=dict)
    code_revision = Column(String(80), nullable=False)
    status = Column(String(20), nullable=False, default='queued')
    initiated_by = Column(String(120), nullable=False)
    started_at = Column(DateTime)
    completed_at = Column(DateTime)
    input_tokens = Column(Integer, nullable=False, default=0)
    output_tokens = Column(Integer, nullable=False, default=0)
    estimated_cost = Column(Float, nullable=False, default=0.0)
    error_summary = Column(Text)
    prompt_revision = relationship("TopicPromptRevision")


class TopicClassificationInput(db.Model):
    __tablename__ = 'topic_classification_inputs'
    __table_args__ = (
        UniqueConstraint('run_id', 'report_source_uid', name='uq_topic_input_run_report'),
        Index(
            'ix_topic_inputs_report_digest',
            'report_source_uid',
            'classifier_input_sha256',
        ),
    )

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    run_id = Column(
        UUID(as_uuid=True),
        ForeignKey('topic_classification_runs.id', ondelete='CASCADE'),
        nullable=False,
    )
    report_id = Column(
        Integer,
        ForeignKey('reports.id', ondelete='RESTRICT'),
        nullable=False,
    )
    report_source_uid = Column(UUID(as_uuid=True), nullable=False)
    report_content_sha256 = Column(String(64), nullable=False)
    classifier_input_sha256 = Column(String(64), nullable=False)
    payload = Column(JSONB, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class TopicClassificationAttempt(db.Model):
    __tablename__ = 'topic_classification_attempts'
    __table_args__ = (
        UniqueConstraint(
            'input_id',
            'attempt_number',
            name='uq_topic_classification_attempt_input_number',
        ),
        CheckConstraint(
            "status IN ('running', 'completed', 'failed')",
            name='ck_topic_classification_attempts_status',
        ),
        Index('ix_topic_classification_attempts_input_started', 'input_id', 'started_at'),
    )

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    input_id = Column(
        UUID(as_uuid=True),
        ForeignKey('topic_classification_inputs.id', ondelete='CASCADE'),
        nullable=False,
    )
    attempt_number = Column(Integer, nullable=False)
    status = Column(String(20), nullable=False, default='running')
    raw_response = Column(JSONB)
    error_details = Column(Text)
    started_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    completed_at = Column(DateTime)


class TopicProposal(db.Model):
    __tablename__ = 'topic_proposals'
    __table_args__ = (
        UniqueConstraint('input_id', 'topic_key', name='uq_topic_proposal_input_key'),
        CheckConstraint(
            "proposed_state IN ('include', 'exclude', 'uncertain', 'invalid')",
            name='ck_topic_proposals_state',
        ),
        CheckConstraint(
            "model_confidence IS NULL OR "
            "(model_confidence >= 0 AND model_confidence <= 1)",
            name='ck_topic_proposals_confidence',
        ),
        CheckConstraint(
            "origin IN ('model', 'manual')",
            name='ck_topic_proposals_origin',
        ),
        Index('ix_topic_proposals_state_created', 'proposed_state', 'created_at'),
    )

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    input_id = Column(
        UUID(as_uuid=True),
        ForeignKey('topic_classification_inputs.id', ondelete='CASCADE'),
        nullable=False,
    )
    topic_key = Column(String(80), nullable=False)
    proposed_state = Column(String(20), nullable=False)
    model_rationale = Column(Text)
    model_confidence = Column(Float)
    raw_output_fragment = Column(JSONB)
    validation_errors = Column(JSONB, nullable=False, default=list)
    origin = Column(String(20), nullable=False, default='model')
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class TopicProposalFindingEvidence(db.Model):
    __tablename__ = 'topic_proposal_finding_evidence'
    __table_args__ = (
        CheckConstraint('rank > 0', name='ck_topic_finding_evidence_rank'),
    )

    proposal_id = Column(
        UUID(as_uuid=True),
        ForeignKey('topic_proposals.id', ondelete='CASCADE'),
        primary_key=True,
    )
    finding_source_uid = Column(UUID(as_uuid=True), primary_key=True)
    finding_id = Column(
        Integer,
        ForeignKey('findings.id', ondelete='RESTRICT'),
        nullable=False,
    )
    text_sha256 = Column(String(64), nullable=False)
    snapshot = Column(Text, nullable=False)
    rank = Column(Integer, nullable=False)
    model_explanation = Column(Text)


class TopicProposalRecommendationEvidence(db.Model):
    __tablename__ = 'topic_proposal_recommendation_evidence'
    __table_args__ = (
        CheckConstraint('rank > 0', name='ck_topic_recommendation_evidence_rank'),
    )

    proposal_id = Column(
        UUID(as_uuid=True),
        ForeignKey('topic_proposals.id', ondelete='CASCADE'),
        primary_key=True,
    )
    recommendation_source_uid = Column(UUID(as_uuid=True), primary_key=True)
    recommendation_id = Column(
        Integer,
        ForeignKey('recommendations.id', ondelete='RESTRICT'),
        nullable=False,
    )
    text_sha256 = Column(String(64), nullable=False)
    snapshot = Column(Text, nullable=False)
    rank = Column(Integer, nullable=False)
    model_explanation = Column(Text)


class TopicProposalReportEvidence(db.Model):
    __tablename__ = 'topic_proposal_report_evidence'
    __table_args__ = (
        CheckConstraint(
            "field_name IN ('report_title', 'audit_organization', 'audit_scope', "
            "'overall_conclusion', 'potential_objective_summary')",
            name='ck_topic_report_evidence_field',
        ),
        CheckConstraint('rank > 0', name='ck_topic_report_evidence_rank'),
    )

    proposal_id = Column(
        UUID(as_uuid=True),
        ForeignKey('topic_proposals.id', ondelete='CASCADE'),
        primary_key=True,
    )
    field_name = Column(String(80), primary_key=True)
    value_sha256 = Column(String(64), nullable=False)
    snapshot = Column(Text, nullable=False)
    rank = Column(Integer, nullable=False)
    model_explanation = Column(Text)


class TopicReportReview(db.Model):
    __tablename__ = 'topic_report_reviews'
    __table_args__ = (
        CheckConstraint(
            "state IN ('in_progress', 'complete', 'reopened', 'superseded')",
            name='ck_topic_report_reviews_state',
        ),
        CheckConstraint(
            "review_origin IN ('human', 'agent')",
            name='ck_topic_report_reviews_origin',
        ),
        CheckConstraint(
            "audit_status IN ('not_required', 'unaudited', 'endorsed', 'corrected')",
            name='ck_topic_report_reviews_audit_status',
        ),
        Index('ix_topic_report_reviews_state_reviewed', 'state', 'reviewed_at'),
        Index('ix_topic_report_reviews_origin_audit', 'review_origin', 'audit_status'),
    )

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    input_id = Column(
        UUID(as_uuid=True),
        ForeignKey('topic_classification_inputs.id', ondelete='RESTRICT'),
        nullable=False,
    )
    state = Column(String(20), nullable=False, default='in_progress')
    reviewer_id = Column(String(120), nullable=False)
    review_origin = Column(String(20), nullable=False, default='human')
    auto_flags = Column(JSONB, nullable=False, default=list)
    audit_status = Column(String(20), nullable=False, default='not_required')
    audited_by = Column(String(120))
    audited_at = Column(DateTime)
    reviewed_at = Column(DateTime)
    final_assignment_sha256 = Column(String(64))
    notes = Column(Text)
    supersedes_review_id = Column(
        UUID(as_uuid=True),
        ForeignKey('topic_report_reviews.id', ondelete='SET NULL'),
    )


class TopicReviewDecision(db.Model):
    __tablename__ = 'topic_review_decisions'
    __table_args__ = (
        CheckConstraint(
            "decision IN ('approve', 'reject', 'ambiguous', 'corrected')",
            name='ck_topic_review_decisions_decision',
        ),
        CheckConstraint(
            "final_state IN ('include', 'exclude', 'ambiguous')",
            name='ck_topic_review_decisions_final_state',
        ),
        Index('ix_topic_review_decisions_proposal_decided', 'proposal_id', 'decided_at'),
    )

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    review_id = Column(
        UUID(as_uuid=True),
        ForeignKey('topic_report_reviews.id', ondelete='CASCADE'),
        nullable=False,
    )
    proposal_id = Column(
        UUID(as_uuid=True),
        ForeignKey('topic_proposals.id', ondelete='RESTRICT'),
        nullable=False,
    )
    decision = Column(String(20), nullable=False)
    final_state = Column(String(20), nullable=False)
    final_rationale = Column(Text, nullable=False)
    final_evidence = Column(JSONB, nullable=False, default=list)
    reason = Column(Text)
    reviewer_id = Column(String(120), nullable=False)
    decided_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    supersedes_decision_id = Column(
        UUID(as_uuid=True),
        ForeignKey('topic_review_decisions.id', ondelete='SET NULL'),
    )


class TopicExportRecord(db.Model):
    __tablename__ = 'topic_export_records'
    __table_args__ = (
        CheckConstraint(
            "status IN ('created', 'delivered', 'accepted', 'rejected')",
            name='ck_topic_export_records_status',
        ),
        Index('ix_topic_export_records_status_created', 'status', 'created_at'),
    )

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    bundle_id = Column(UUID(as_uuid=True), nullable=False, unique=True)
    schema_version = Column(String(80), nullable=False)
    payload_sha256 = Column(String(64), nullable=False, unique=True)
    taxonomy_revision_id = Column(
        UUID(as_uuid=True),
        ForeignKey('topic_taxonomy_revisions.id', ondelete='RESTRICT'),
        nullable=False,
    )
    created_by = Column(String(120), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    report_count = Column(Integer, nullable=False)
    assignment_count = Column(Integer, nullable=False)
    path = Column(Text, nullable=False)
    signature_key_id = Column(String(120), nullable=False)
    status = Column(String(20), nullable=False, default='created')
    website_receipt = Column(JSONB)


class ScrapingQueue(db.Model):
    __tablename__ = 'scraping_queue'
    
    id = Column(Integer, primary_key=True)
    url = Column(Text, nullable=False, unique=True)
    title = Column(Text, nullable=False)
    source_domain = Column(String(255))
    # MutableDict so in-place edits (e.g. metadata['ai_provider'] = ...) are
    # detected and persisted; plain JSONB columns silently drop them.
    document_metadata = Column(MutableDict.as_mutable(JSONB))
    ai_classification = Column(MutableDict.as_mutable(JSONB))
    status = Column(String(50), default='pending_review')  # pending_review, pending, downloading, processing, completed, failed, duplicate, skipped
    retry_count = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.utcnow)
    completed_at = Column(DateTime)
    error_message = Column(Text)
    report_id = Column(Integer, ForeignKey('reports.id'))
    user_override = Column(Boolean, default=False)
    
    # Relationships
    report = relationship("Report")
    
    def to_dict(self):
        return {
            'id': self.id,
            'url': self.url,
            'title': self.title,
            'source_domain': self.source_domain,
            'metadata': self.document_metadata,
            'ai_classification': self.ai_classification,
            'status': self.status,
            'retry_count': self.retry_count,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'completed_at': self.completed_at.isoformat() if self.completed_at else None,
            'error_message': self.error_message,
            'report_id': self.report_id,
            'user_override': self.user_override
        }
    
    def __repr__(self):
        return f"<ScrapingQueue {self.id}: {self.title[:50]}...>"


class SearchHistory(db.Model):
    __tablename__ = 'search_history'
    
    id = Column(Integer, primary_key=True)
    search_params = Column(JSONB)
    results_count = Column(Integer)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    def __repr__(self):
        return f"<SearchHistory {self.id}: {self.results_count} results>"


class DuplicateCheck(db.Model):
    __tablename__ = 'duplicate_checks'
    
    id = Column(Integer, primary_key=True)
    queue_item_id = Column(Integer, ForeignKey('scraping_queue.id'), nullable=False)
    existing_report_id = Column(Integer, ForeignKey('reports.id'), nullable=False)
    similarity_score = Column(Float)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    queue_item = relationship("ScrapingQueue")
    existing_report = relationship("Report")
    
    def __repr__(self):
        return f"<DuplicateCheck {self.id}: Queue {self.queue_item_id} -> Report {self.existing_report_id}>"


class KeywordMapping(db.Model):
    __tablename__ = 'keyword_mappings'
    
    id = Column(Integer, primary_key=True)
    canonical_keyword = Column(String(100), nullable=False)
    slug = Column(String(150), nullable=False, unique=True)
    variation = Column(String(100), nullable=False)
    report_count = Column(Integer, default=0)
    popularity_score = Column(Float, default=0.0)
    hidden = Column(Boolean, default=False, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    def to_dict(self):
        return {
            'id': self.id,
            'canonical_keyword': self.canonical_keyword,
            'slug': self.slug,
            'variation': self.variation,
            'report_count': self.report_count,
            'popularity_score': float(self.popularity_score) if self.popularity_score is not None else 0.0,
            'hidden': self.hidden,
            'created_at': self.created_at.isoformat() if self.created_at is not None else None,
            'updated_at': self.updated_at.isoformat() if self.updated_at is not None else None
        }
    
    def __repr__(self):
        return f"<KeywordMapping {self.canonical_keyword}: {self.variation}>"


# ===================== RAG MODELS =====================

class Section(db.Model):
    """Represents document sections/outline structure"""
    __tablename__ = 'sections'
    
    section_id = Column(String(100), primary_key=True)
    report_pk = Column(BigInteger, ForeignKey('reports.id', ondelete='CASCADE'), nullable=False)
    section_path = Column(String(100), nullable=False)  # e.g., "2.1.3" or "1"
    heading_text = Column(Text)
    page_start = Column(Integer)
    page_end = Column(Integer)
    
    # Relationships
    report = relationship("Report", backref="sections")
    blocks = relationship("Block", back_populates="section", cascade="all, delete-orphan")
    chunks = relationship("Chunk", back_populates="section", cascade="all, delete-orphan")
    
    def __repr__(self):
        return f"<Section {self.section_id}: {self.heading_text[:50] if self.heading_text else 'No heading'}>"


class Block(db.Model):
    """Represents document blocks (paragraphs, tables, figures)"""
    __tablename__ = 'blocks'
    
    block_id = Column(String(100), primary_key=True)
    report_pk = Column(BigInteger, ForeignKey('reports.id', ondelete='CASCADE'), nullable=False)
    section_id = Column(String(100), ForeignKey('sections.section_id'))
    block_index = Column(Integer)
    block_type = Column(String(10), CheckConstraint("block_type IN ('para', 'table', 'figure')"))
    page = Column(Integer)
    bbox = Column(Text)  # "x1,y1,x2,y2"
    char_start = Column(Integer)
    char_end = Column(Integer)
    text = Column(Text)
    table_html = Column(Text)
    table_csv = Column(Text)
    
    # Relationships
    report = relationship("Report", backref="blocks")
    section = relationship("Section", back_populates="blocks")
    chunks = relationship("Chunk", back_populates="block", cascade="all, delete-orphan")
    
    def __repr__(self):
        return f"<Block {self.block_id}: {self.block_type} on page {self.page}>"


class Chunk(db.Model):
    """Represents text chunks with embeddings for retrieval"""
    __tablename__ = 'chunks'
    
    chunk_id = Column(String(100), primary_key=True)
    report_pk = Column(BigInteger, ForeignKey('reports.id', ondelete='CASCADE'), nullable=False)
    block_id = Column(String(100), ForeignKey('blocks.block_id'))
    section_id = Column(String(100), ForeignKey('sections.section_id'))
    page = Column(Integer)
    text = Column(Text, nullable=False)
    is_table = Column(Boolean, default=False)
    chunking_version = Column(Integer, default=1)
    embedding_model = Column(String(100), nullable=False)
    embedding_version = Column(Integer, default=1)
    index_version = Column(Integer, default=1)
    embedding = Column(Vector(1536))  # Adjust dimension based on model
    
    # Relationships
    report = relationship("Report", backref="chunks")
    block = relationship("Block", back_populates="chunks")
    section = relationship("Section", back_populates="chunks")
    entity_anchors = relationship("EntityAnchor", back_populates="chunk", cascade="all, delete-orphan")
    
    def __repr__(self):
        return f"<Chunk {self.chunk_id}: {self.text[:50] if self.text else ''}...>"


class EntityAnchor(db.Model):
    """Links existing findings/recommendations/objectives to specific chunks/pages"""
    __tablename__ = 'entity_anchors'
    
    entity_type = Column(String(20), CheckConstraint("entity_type IN ('finding', 'recommendation', 'objective')"), primary_key=True)
    entity_id = Column(String(100), primary_key=True)  # ID from existing tables
    report_pk = Column(BigInteger, ForeignKey('reports.id', ondelete='CASCADE'), nullable=False)
    block_id = Column(String(100), ForeignKey('blocks.block_id'))
    chunk_id = Column(String(100), ForeignKey('chunks.chunk_id'))
    page = Column(Integer)
    anchor_text = Column(Text)
    match_confidence = Column(Float)  # 0.0 to 1.0
    match_method = Column(String(20))  # 'exact', 'lexical', 'fuzzy'
    
    # Relationships
    report = relationship("Report", backref="entity_anchors")
    block = relationship("Block")
    chunk = relationship("Chunk", back_populates="entity_anchors")
    
    def __repr__(self):
        return f"<EntityAnchor {self.entity_type}:{self.entity_id} -> {self.chunk_id}>"


class RetrievalResult(db.Model):
    """Logs retrieval operations for evaluation and observability"""
    __tablename__ = 'retrieval_results'
    
    retrieval_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    query_text = Column(Text)
    filters = Column(JSONB)
    candidate_ids = Column(JSONB)  # Array of chunk IDs
    reranked_ids = Column(JSONB)   # Array of reranked chunk IDs
    topk = Column(Integer)
    vector_ms = Column(Integer)
    lexical_ms = Column(Integer)
    rerank_ms = Column(Integer)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    feedback = relationship("ChatFeedback", back_populates="retrieval", cascade="all, delete-orphan")
    
    def __repr__(self):
        return f"<RetrievalResult {self.retrieval_id}: {self.query_text[:50] if self.query_text else ''}>"


class ChatFeedback(db.Model):
    """Stores user feedback on chat responses"""
    __tablename__ = 'chat_feedback'
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    retrieval_id = Column(UUID(as_uuid=True), ForeignKey('retrieval_results.retrieval_id'))
    rating = Column(String(10), CheckConstraint("rating IN ('up', 'down')"))
    notes = Column(Text)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    retrieval = relationship("RetrievalResult", back_populates="feedback")
    
    def __repr__(self):
        return f"<ChatFeedback {self.id}: {self.rating}>"


class RAGConfig(db.Model):
    """Stores RAG configuration and versioning"""
    __tablename__ = 'rag_config'
    
    id = Column(Integer, primary_key=True, default=1)
    index_version = Column(Integer)
    chunking_version = Column(Integer)
    embedding_version = Column(Integer)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    __table_args__ = (
        CheckConstraint('id = 1', name='single_row_constraint'),
    )
    
    def __repr__(self):
        return f"<RAGConfig v{self.index_version}>"
