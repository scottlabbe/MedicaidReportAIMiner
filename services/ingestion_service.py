"""
Unified Ingestion Service

Orchestrates both AI summary extraction and RAG embedding generation,
with smart duplicate detection using content hash as the authoritative key.
"""
import io
import hashlib
import logging
from typing import Tuple, Optional, Dict, Any
from dataclasses import dataclass
from enum import Enum

import fitz
from sqlalchemy.orm import Session

from app import db
from models import Report, Finding, Recommendation, Objective, Chunk

logger = logging.getLogger(__name__)


class IngestionAction(Enum):
    """Actions to take during ingestion"""
    RUN_BOTH = "run_both"
    RUN_SUMMARY_ONLY = "run_summary_only"
    RUN_EMBEDDINGS_ONLY = "run_embeddings_only"
    SKIP_DUPLICATE = "skip_duplicate"
    UPDATE_BOTH = "update_both"


@dataclass
class IngestionResult:
    """Result of an ingestion operation"""
    success: bool
    report_id: Optional[int]
    action_taken: IngestionAction
    summary_completed: bool = False
    embeddings_completed: bool = False
    error_message: Optional[str] = None
    was_duplicate: bool = False


@dataclass
class PDFMetadata:
    """Metadata extracted from a PDF file"""
    filename: str
    file_size: int
    file_hash: str
    content_hash: str
    page_count: int
    raw_text: str
    raw_bytes: bytes


class IngestionService:
    """
    Unified service for ingesting PDF reports.
    
    Handles:
    - PDF metadata extraction (hashes, page count, text)
    - Smart duplicate detection using content hash
    - Orchestration of summary extraction and embedding generation
    - Status tracking for both pipelines
    """
    
    def __init__(self, db_session: Session = None):
        self.db_session = db_session or db.session
    
    def extract_pdf_metadata(self, file_obj, filename: str = "unknown.pdf") -> PDFMetadata:
        """
        Extract all metadata from a PDF file.
        
        Args:
            file_obj: File object or BytesIO containing PDF
            filename: Original filename
            
        Returns:
            PDFMetadata with all extracted information
        """
        if hasattr(file_obj, 'read'):
            file_obj.seek(0)
            raw_bytes = file_obj.read()
            file_obj.seek(0)
        else:
            raw_bytes = file_obj
        
        file_hash = hashlib.sha256(raw_bytes).hexdigest()
        
        pdf_io = io.BytesIO(raw_bytes)
        doc = fitz.open(stream=pdf_io, filetype="pdf")
        
        raw_text = ""
        for page in doc:
            raw_text += page.get_text()
        
        page_count = len(doc)
        doc.close()
        
        content_hash = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
        
        return PDFMetadata(
            filename=filename,
            file_size=len(raw_bytes),
            file_hash=file_hash,
            content_hash=content_hash,
            page_count=page_count,
            raw_text=raw_text,
            raw_bytes=raw_bytes
        )
    
    def find_existing_report(self, metadata: PDFMetadata, source_url: Optional[str] = None) -> Optional[Report]:
        """
        Find an existing report by content hash, file hash, or source URL.
        Content hash is the primary/authoritative method.
        
        Args:
            metadata: PDF metadata containing hashes
            source_url: Optional source URL to match
            
        Returns:
            Existing Report or None
        """
        existing = self.db_session.query(Report).filter(
            (Report.content_sha256 == metadata.content_hash) |
            (Report.file_hash == metadata.file_hash)
        ).first()
        
        if existing:
            return existing
        
        if source_url:
            existing = self.db_session.query(Report).filter(
                Report.original_report_source_url == source_url
            ).first()
            if existing:
                return existing
        
        return None
    
    def determine_action(
        self, 
        existing_report: Optional[Report],
        run_summary: bool = True,
        run_embeddings: bool = True,
        force_update: bool = False,
        allow_missing_only: bool = False
    ) -> Tuple[IngestionAction, Dict[str, bool]]:
        """
        Determine what ingestion actions are needed.
        
        Args:
            existing_report: Existing report if found
            run_summary: Whether to run summary extraction
            run_embeddings: Whether to run embedding generation
            force_update: Whether to force full re-processing (overwrites existing data)
            allow_missing_only: Whether to allow running only missing pipelines on existing reports
            
        Returns:
            Tuple of (action, needs_dict) where needs_dict has 'summary' and 'embeddings' keys
            
        Note:
            - New reports: always process requested pipelines
            - Existing reports with force_update: re-run requested pipelines (overwrites)
            - Existing reports with allow_missing_only: run only missing pipelines
            - Existing reports with neither flag: skip entirely (duplicate protection)
        """
        if existing_report is None:
            if run_summary and run_embeddings:
                return IngestionAction.RUN_BOTH, {"summary": True, "embeddings": True}
            elif run_summary:
                return IngestionAction.RUN_SUMMARY_ONLY, {"summary": True, "embeddings": False}
            elif run_embeddings:
                return IngestionAction.RUN_EMBEDDINGS_ONLY, {"summary": False, "embeddings": True}
            else:
                return IngestionAction.SKIP_DUPLICATE, {"summary": False, "embeddings": False}
        
        has_summary = existing_report.has_summary or False
        has_embeddings = existing_report.has_embeddings or False
        
        if force_update:
            return IngestionAction.UPDATE_BOTH, {"summary": run_summary, "embeddings": run_embeddings}
        
        if allow_missing_only:
            needs_summary = run_summary and not has_summary
            needs_embeddings = run_embeddings and not has_embeddings
            
            if not needs_summary and not needs_embeddings:
                return IngestionAction.SKIP_DUPLICATE, {"summary": False, "embeddings": False}
            elif needs_summary and needs_embeddings:
                return IngestionAction.RUN_BOTH, {"summary": True, "embeddings": True}
            elif needs_summary:
                return IngestionAction.RUN_SUMMARY_ONLY, {"summary": True, "embeddings": False}
            else:
                return IngestionAction.RUN_EMBEDDINGS_ONLY, {"summary": False, "embeddings": True}
        
        return IngestionAction.SKIP_DUPLICATE, {"summary": False, "embeddings": False}
    
    def get_or_create_report(
        self,
        metadata: PDFMetadata,
        source_url: Optional[str] = None
    ) -> Tuple[Report, bool]:
        """
        Get an existing report or create a new one.
        
        Args:
            metadata: PDF metadata
            source_url: Optional source URL
            
        Returns:
            Tuple of (Report, is_new)
        """
        existing = self.find_existing_report(metadata, source_url)
        
        if existing:
            updated = False
            if existing.content_sha256 is None:
                existing.content_sha256 = metadata.content_hash
                updated = True
            if existing.pages is None:
                existing.pages = metadata.page_count
                updated = True
            if existing.file_size_bytes is None or existing.file_size_bytes == 0:
                existing.file_size_bytes = metadata.file_size
                updated = True
            if updated:
                self.db_session.commit()
            return existing, False
        
        new_report = Report(
            report_title=f"Report {metadata.content_hash[:8]}",
            audit_organization="Unknown",
            publication_year=2024,
            publication_month=1,
            original_filename=metadata.filename,
            file_hash=metadata.file_hash,
            content_sha256=metadata.content_hash,
            pages=metadata.page_count,
            file_size_bytes=metadata.file_size,
            original_report_source_url=source_url,
            status='ingesting',
            has_summary=False,
            has_embeddings=False,
            summary_status='pending',
            embedding_status='pending'
        )
        
        self.db_session.add(new_report)
        self.db_session.commit()
        
        return new_report, True
    
    def run_summary_extraction(
        self,
        report: Report,
        raw_text: str,
        ai_provider: str = "openai",
        ai_model: Optional[str] = None
    ) -> bool:
        """
        Run AI summary extraction on a report.
        
        Args:
            report: Report to update
            raw_text: Extracted PDF text
            ai_provider: AI provider to use ('openai' or 'gemini')
            ai_model: Specific model to use
            
        Returns:
            True if successful
        """
        try:
            report.summary_status = 'processing'
            self.db_session.commit()
            
            from utils.ai_extraction import extract_data_with_ai
            
            report_data, ai_log = extract_data_with_ai(raw_text, provider=ai_provider, model=ai_model)
            
            if report_data:
                report.report_title = report_data.get('report_title', report.report_title)
                report.audit_organization = report_data.get('audit_organization', report.audit_organization)
                report.publication_year = report_data.get('publication_year', report.publication_year)
                report.publication_month = report_data.get('publication_month', report.publication_month)
                report.publication_day = report_data.get('publication_day')
                report.overall_conclusion = report_data.get('overall_conclusion')
                report.state = report_data.get('state')
                report.audit_scope = report_data.get('audit_scope')
                report.llm_insight = report_data.get('llm_insight')
                report.potential_objective_summary = report_data.get('potential_objective_summary')
                
                self.db_session.query(Finding).filter_by(report_id=report.id).delete()
                self.db_session.query(Recommendation).filter_by(report_id=report.id).delete()
                self.db_session.query(Objective).filter_by(report_id=report.id).delete()
                
                for finding_text in report_data.get('findings', []):
                    if isinstance(finding_text, dict):
                        finding_text = finding_text.get('finding_text', '')
                    if finding_text:
                        finding = Finding(report_id=report.id, finding_text=finding_text)
                        self.db_session.add(finding)
                
                for rec_text in report_data.get('recommendations', []):
                    if isinstance(rec_text, dict):
                        rec_text = rec_text.get('recommendation_text', '')
                    if rec_text:
                        rec = Recommendation(report_id=report.id, recommendation_text=rec_text)
                        self.db_session.add(rec)
                
                for obj_text in report_data.get('objectives', []):
                    if isinstance(obj_text, dict):
                        obj_text = obj_text.get('objective_text', '')
                    if obj_text:
                        obj = Objective(report_id=report.id, objective_text=obj_text)
                        self.db_session.add(obj)
                
                report.has_summary = True
                report.summary_status = 'completed'
                report.summary_error = None
                report.status = 'ready' if report.has_embeddings else 'processing'
                
                self.db_session.commit()
                logger.info(f"Summary extraction completed for report {report.id}")
                return True
            else:
                report.summary_status = 'failed'
                report.summary_error = "AI extraction returned no data"
                self.db_session.commit()
                return False
                
        except Exception as e:
            logger.error(f"Summary extraction failed for report {report.id}: {e}")
            report.summary_status = 'failed'
            report.summary_error = str(e)
            self.db_session.commit()
            return False
    
    def run_embedding_generation(
        self,
        report: Report,
        raw_bytes: bytes
    ) -> bool:
        """
        Run embedding generation (blocks, chunks, embeddings) on a report.
        
        Args:
            report: Report to process
            raw_bytes: Raw PDF bytes
            
        Returns:
            True if successful
        """
        try:
            report.embedding_status = 'processing'
            self.db_session.commit()
            
            from ingest.structure import extract_blocks_from_pdf, upsert_blocks, create_default_section
            from ingest.chunker import merge_and_chunk_blocks
            from ingest.embedder import upsert_chunks_with_embeddings
            from models import Block, Chunk
            
            existing_chunks = self.db_session.query(Chunk).filter(Chunk.report_pk == report.id).count()
            if existing_chunks > 0:
                self.db_session.query(Chunk).filter(Chunk.report_pk == report.id).delete()
                self.db_session.commit()
                logger.info(f"Deleted {existing_chunks} existing chunks for report {report.id}")
            
            section_id = create_default_section(self.db_session, report.id)
            
            blocks = extract_blocks_from_pdf(raw_bytes, report.id)
            logger.info(f"Extracted {len(blocks)} blocks for report {report.id}")
            
            for block in blocks:
                block['section_id'] = section_id
            
            upsert_blocks(self.db_session, blocks)
            
            all_chunks = list(merge_and_chunk_blocks(blocks, target_tokens=400, overlap_tokens=100))
            
            logger.info(f"Created {len(all_chunks)} chunks for report {report.id} (merged from {len(blocks)} blocks)")
            
            if all_chunks:
                upsert_chunks_with_embeddings(self.db_session, all_chunks)
            
            report.has_embeddings = True
            report.embedding_status = 'completed'
            report.embedding_error = None
            report.status = 'ready' if report.has_summary else 'processing'
            
            self.db_session.commit()
            logger.info(f"Embedding generation completed for report {report.id}")
            return True
            
        except Exception as e:
            logger.error(f"Embedding generation failed for report {report.id}: {e}")
            report.embedding_status = 'failed'
            report.embedding_error = str(e)
            self.db_session.commit()
            return False
    
    def ingest_pdf(
        self,
        file_obj,
        filename: str = "unknown.pdf",
        source_url: Optional[str] = None,
        run_summary: bool = True,
        run_embeddings: bool = True,
        ai_provider: str = "openai",
        ai_model: Optional[str] = None,
        force_update: bool = False,
        allow_missing_only: bool = False
    ) -> IngestionResult:
        """
        Main entry point for unified PDF ingestion.
        
        Args:
            file_obj: File object or BytesIO containing PDF
            filename: Original filename
            source_url: Optional source URL
            run_summary: Whether to run summary extraction
            run_embeddings: Whether to run embedding generation
            ai_provider: AI provider for summary extraction
            ai_model: Specific AI model to use
            force_update: Whether to force re-processing (overwrites existing)
            allow_missing_only: Whether to allow running only missing pipelines on existing reports
            
        Returns:
            IngestionResult with details of what was done
        """
        try:
            metadata = self.extract_pdf_metadata(file_obj, filename)
            logger.info(f"Extracted metadata for {filename}: file_hash={metadata.file_hash[:8]}, content_hash={metadata.content_hash[:8]}, pages={metadata.page_count}")
            
            existing_report = self.find_existing_report(metadata, source_url)
            
            action, needs = self.determine_action(
                existing_report,
                run_summary=run_summary,
                run_embeddings=run_embeddings,
                force_update=force_update,
                allow_missing_only=allow_missing_only
            )
            
            logger.info(f"Determined action: {action.value}, needs_summary={needs['summary']}, needs_embeddings={needs['embeddings']}")
            
            if action == IngestionAction.SKIP_DUPLICATE:
                return IngestionResult(
                    success=True,
                    report_id=existing_report.id if existing_report else None,
                    action_taken=action,
                    was_duplicate=True,
                    summary_completed=existing_report.has_summary if existing_report else False,
                    embeddings_completed=existing_report.has_embeddings if existing_report else False
                )
            
            report, is_new = self.get_or_create_report(metadata, source_url)
            
            summary_completed = report.has_summary
            embeddings_completed = report.has_embeddings
            
            if needs['summary']:
                summary_completed = self.run_summary_extraction(
                    report, metadata.raw_text, ai_provider, ai_model
                )
            
            if needs['embeddings']:
                embeddings_completed = self.run_embedding_generation(
                    report, metadata.raw_bytes
                )
            
            return IngestionResult(
                success=True,
                report_id=report.id,
                action_taken=action,
                summary_completed=summary_completed,
                embeddings_completed=embeddings_completed,
                was_duplicate=not is_new
            )
            
        except Exception as e:
            logger.error(f"Ingestion failed for {filename}: {e}")
            return IngestionResult(
                success=False,
                report_id=None,
                action_taken=IngestionAction.RUN_BOTH,
                error_message=str(e)
            )
    
    def complete_missing_pipelines(
        self,
        report_id: int,
        raw_bytes: bytes,
        raw_text: Optional[str] = None,
        ai_provider: str = "openai",
        ai_model: Optional[str] = None
    ) -> IngestionResult:
        """
        Complete any missing pipelines for an existing report.
        Useful for upgrading reports that only have summary or only have embeddings.
        
        Args:
            report_id: ID of the report to complete
            raw_bytes: Raw PDF bytes
            raw_text: Pre-extracted text (optional, will extract if not provided)
            ai_provider: AI provider for summary extraction
            ai_model: Specific AI model to use
            
        Returns:
            IngestionResult with details of what was done
        """
        report = self.db_session.query(Report).get(report_id)
        if not report:
            return IngestionResult(
                success=False,
                report_id=report_id,
                action_taken=IngestionAction.SKIP_DUPLICATE,
                error_message=f"Report {report_id} not found"
            )
        
        needs_summary = not report.has_summary
        needs_embeddings = not report.has_embeddings
        
        if not needs_summary and not needs_embeddings:
            return IngestionResult(
                success=True,
                report_id=report_id,
                action_taken=IngestionAction.SKIP_DUPLICATE,
                summary_completed=True,
                embeddings_completed=True,
                was_duplicate=True
            )
        
        summary_completed = report.has_summary
        embeddings_completed = report.has_embeddings
        
        if needs_summary:
            if raw_text is None:
                pdf_io = io.BytesIO(raw_bytes)
                doc = fitz.open(stream=pdf_io, filetype="pdf")
                raw_text = ""
                for page in doc:
                    raw_text += page.get_text()
                doc.close()
            
            summary_completed = self.run_summary_extraction(
                report, raw_text, ai_provider, ai_model
            )
        
        if needs_embeddings:
            embeddings_completed = self.run_embedding_generation(
                report, raw_bytes
            )
        
        if needs_summary and needs_embeddings:
            action = IngestionAction.RUN_BOTH
        elif needs_summary:
            action = IngestionAction.RUN_SUMMARY_ONLY
        else:
            action = IngestionAction.RUN_EMBEDDINGS_ONLY
        
        return IngestionResult(
            success=True,
            report_id=report_id,
            action_taken=action,
            summary_completed=summary_completed,
            embeddings_completed=embeddings_completed,
            was_duplicate=True
        )


def get_ingestion_service() -> IngestionService:
    """Factory function to get an IngestionService instance"""
    return IngestionService(db.session)
