from datetime import datetime
from app import db
from sqlalchemy import Column, Integer, String, Text, Boolean, Float, Date, ForeignKey, DateTime, Table, BigInteger, CheckConstraint, Index
from sqlalchemy.orm import relationship
from sqlalchemy.dialects.postgresql import JSONB, UUID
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
    report_title = Column(String(255), nullable=False)
    audit_organization = Column(String(255), nullable=False)
    publication_year = Column(Integer, nullable=False)
    publication_month = Column(Integer, nullable=False)
    publication_day = Column(Integer)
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
    keywords = relationship("Keyword", 
                           secondary=report_keywords_association,
                           back_populates="reports")
    ai_logs = relationship("AIProcessingLog", back_populates="report", cascade="all, delete-orphan")
    
    def __repr__(self):
        return f"<Report {self.report_title}>"


class Finding(db.Model):
    __tablename__ = 'findings'
    
    id = Column(Integer, primary_key=True)
    report_id = Column(Integer, ForeignKey('reports.id'), nullable=False)
    finding_text = Column(Text, nullable=False)
    financial_impact = Column(Float)
    
    # Relationships
    report = relationship("Report", back_populates="findings")
    
    def __repr__(self):
        return f"<Finding {self.id} for Report {self.report_id}>"


class Recommendation(db.Model):
    __tablename__ = 'recommendations'
    
    id = Column(Integer, primary_key=True)
    report_id = Column(Integer, ForeignKey('reports.id'), nullable=False)
    recommendation_text = Column(Text, nullable=False)
    related_finding_id = Column(Integer, ForeignKey('findings.id'))
    
    # Relationships
    report = relationship("Report", back_populates="recommendations")
    
    def __repr__(self):
        return f"<Recommendation {self.id} for Report {self.report_id}>"


class Objective(db.Model):
    __tablename__ = 'objectives'
    
    id = Column(Integer, primary_key=True)
    report_id = Column(Integer, ForeignKey('reports.id'), nullable=False)
    objective_text = Column(Text, nullable=False)
    
    # Relationships
    report = relationship("Report", back_populates="objectives")
    
    def __repr__(self):
        return f"<Objective {self.id} for Report {self.report_id}>"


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


class ScrapingQueue(db.Model):
    __tablename__ = 'scraping_queue'
    
    id = Column(Integer, primary_key=True)
    url = Column(Text, nullable=False, unique=True)
    title = Column(Text, nullable=False)
    source_domain = Column(String(255))
    document_metadata = Column(JSONB)
    ai_classification = Column(JSONB)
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
