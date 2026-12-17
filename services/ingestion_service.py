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
from datetime import datetime

from app import db
from models import Report, Finding, Recommendation, Objective, GlossaryTerm, Chunk, Block, Section
from utils.report_visibility import LIFECYCLE_ACTIVE, LIFECYCLE_EXCLUDED, LIFECYCLE_QUARANTINED
from utils.source_identity import assign_entity_source_uids
from services.pdf_assets.registration import AssetVersionConflict

logger = logging.getLogger(__name__)

# PDFs whose extracted text is shorter than this are rejected as scanned/image-only.
# The content hash is derived from extracted text, so empty-text PDFs would all
# collide on the same hash and be silently skipped as duplicates of each other.
MIN_EXTRACTABLE_TEXT_CHARS = 100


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
    warning: Optional[str] = None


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

    def _record_ai_processing_log(self, report_id: int, ai_log) -> None:
        """Persist success or failure usage emitted by an AI provider."""
        from models import AIProcessingLog

        log_data = ai_log.model_dump() if hasattr(ai_log, 'model_dump') else ai_log
        if not isinstance(log_data, dict):
            return
        self.db_session.add(
            AIProcessingLog(
                report_id=report_id,
                model_name=log_data.get('model_name', 'unknown'),
                input_tokens=log_data.get('input_tokens', 0),
                output_tokens=log_data.get('output_tokens', 0),
                total_tokens=log_data.get('total_tokens', 0),
                input_cost=log_data.get('input_cost', 0.0),
                output_cost=log_data.get('output_cost', 0.0),
                total_cost=log_data.get('total_cost', 0.0),
                processing_time_ms=log_data.get('processing_time_ms', 0),
                extraction_status=self._normalize_extraction_status(
                    log_data.get('extraction_status')
                ),
                error_details=log_data.get('error_details'),
            )
        )

    @staticmethod
    def _compute_final_success(
        run_summary: bool,
        run_embeddings: bool,
        needs: Dict[str, bool],
        summary_completed: bool,
        embeddings_completed: bool,
    ) -> bool:
        requested_summary = run_summary and needs["summary"]
        requested_embeddings = run_embeddings and needs["embeddings"]
        return (not requested_summary or summary_completed) and (
            not requested_embeddings or embeddings_completed
        )

    @staticmethod
    def _build_error_message(
        run_summary: bool,
        run_embeddings: bool,
        needs: Dict[str, bool],
        summary_completed: bool,
        embeddings_completed: bool,
    ) -> Optional[str]:
        failed_parts = []
        if run_summary and needs["summary"] and not summary_completed:
            failed_parts.append("summary extraction")
        if run_embeddings and needs["embeddings"] and not embeddings_completed:
            failed_parts.append("embedding generation")
        if not failed_parts:
            return None
        completed_parts = []
        if run_summary and needs["summary"] and summary_completed:
            completed_parts.append("summary extraction")
        if run_embeddings and needs["embeddings"] and embeddings_completed:
            completed_parts.append("embedding generation")
        if completed_parts:
            return (
                f"Partial ingestion: {', '.join(completed_parts)} completed; "
                f"{', '.join(failed_parts)} failed"
            )
        return f"Pipeline failure: {', '.join(failed_parts)}"

    @staticmethod
    def _set_publish_state(report: Report) -> None:
        if report.lifecycle_status == LIFECYCLE_EXCLUDED:
            report.hidden = True
            return
        jurisdiction_ready = (
            report.jurisdiction_contract_version is None
            or (
                report.source_jurisdiction_code is not None
                and report.source_jurisdiction_review_status == "reviewed"
                and report.jurisdiction_review_status == "reviewed"
                and report.jurisdiction_scope_type != "unknown"
            )
        )
        if report.has_summary and report.has_embeddings and jurisdiction_ready:
            report.status = "ready"
            report.hidden = False
            report.lifecycle_status = LIFECYCLE_ACTIVE
            report.exclusion_reason = None
            report.exclusion_note = None
            report.excluded_by = None
            report.excluded_at = None
            return

        report.hidden = True
        if report.lifecycle_status != LIFECYCLE_EXCLUDED:
            report.lifecycle_status = LIFECYCLE_QUARANTINED
        if (
            report.has_summary
            and report.has_embeddings
            and not jurisdiction_ready
        ):
            report.status = "jurisdiction_review"
        elif report.summary_status == "failed" or report.embedding_status == "failed":
            report.status = "failed"
        else:
            report.status = "processing"

    @staticmethod
    def _normalize_extraction_status(status: Optional[str]) -> str:
        normalized = (status or "").strip().lower()
        if normalized in {"completed", "success", "succeeded"}:
            return "completed"
        return "failed"

    def _ensure_pdf_stored(
        self,
        report: Report,
        metadata: "PDFMetadata",
        *,
        actor: str = "ingestion-service",
        source_path: Optional[str] = None,
    ) -> None:
        """
        Register the exact bytes being ingested as the report's primary asset.

        Every path that uses a PDF goes through here before any pipeline runs.
        Registration is idempotent for the report's existing asset, so there is
        no early return for reports that already have a stored file. Ingestion
        fails when canonical storage or the asset ledger is unavailable:
        summaries and embeddings must never become the only retained
        representation, nor be built from bytes the ledger does not record.

        Raises ``AssetVersionConflict`` without writing anything when the bytes
        differ from the report's active primary asset or, if it has none, from
        the raw SHA-256 recorded on the report.
        """
        from services.pdf_assets.registration import register_report_pdf
        from services.pdf_assets.resolution import active_primary_link

        link = active_primary_link(report, self.db_session)
        if link is not None:
            if link.asset.raw_sha256 != metadata.file_hash:
                raise AssetVersionConflict(report.id, link.asset.raw_sha256, metadata.file_hash)
        elif report.file_hash != metadata.file_hash:
            # No asset yet: link automatically only on an exact raw-hash match
            # with the report's own record. Same-text or same-URL matches are
            # held for review, as in reconciliation.
            raise AssetVersionConflict(
                report.id,
                report.file_hash,
                metadata.file_hash,
                reason="has no asset and its recorded raw SHA-256 differs",
            )

        asset, _, storage_key = register_report_pdf(
            self.db_session,
            report,
            metadata.raw_bytes,
            actor=actor,
            source_path=source_path or metadata.filename,
        )
        if asset is None:
            raise RuntimeError(
                "PDF asset ledger tables are missing; run migrations/add_pdf_asset_model.py "
                "before ingesting"
            )
        report.pdf_storage_path = storage_key

    def _acquire_ingestion_lock(self, content_hash: str) -> None:
        """
        Acquire a transaction-scoped advisory lock for this content hash.

        This prevents concurrent workers from ingesting the same document at the same time.
        Lock is released automatically on commit/rollback.
        """
        lock_key = int(content_hash[:16], 16)
        if lock_key >= 2**63:
            lock_key -= 2**64
        self.db_session.execute(
            db.text("SELECT pg_advisory_xact_lock(:key)"),
            {"key": lock_key},
        )
    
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

        # Only trust URL matching for real URLs. Pseudo-URLs like
        # "Manual Upload: report.pdf" are filename-based, and different
        # documents can share a filename.
        if source_url and source_url.lower().startswith(("http://", "https://")):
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
                self.db_session.flush()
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
            hidden=True,
            has_summary=False,
            has_embeddings=False,
            summary_status='pending',
            embedding_status='pending',
            lifecycle_status=LIFECYCLE_QUARANTINED,
            jurisdiction_contract_version="jurisdiction-v1",
            source_jurisdiction_review_status="unresolved",
            jurisdiction_scope_type="unknown",
            jurisdiction_review_status="unresolved",
        )

        self.db_session.add(new_report)
        self.db_session.flush()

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
            
            from utils.ai_extraction import extract_data_with_ai
            from models import Keyword
            from services.enrichment import EnrichmentService

            report_data, ai_log = extract_data_with_ai(raw_text, provider=ai_provider, model=ai_model)

            if report_data:
                # Convert Pydantic model to dict for .get() access
                data = report_data.model_dump() if hasattr(report_data, 'model_dump') else report_data

                report.report_title = data.get('report_title', report.report_title)
                report.audit_organization = data.get('audit_organization', report.audit_organization)
                publisher_name = data.get('publisher_organization')
                from services.publisher.service import stage_publisher_resolution
                stage_publisher_resolution(
                    report,
                    raw_name=publisher_name,
                    source_url=report.original_report_source_url,
                )
                report.publication_year = data.get('publication_year', report.publication_year)
                report.publication_month = data.get('publication_month', report.publication_month)
                report.publication_day = data.get('publication_day')
                report.overall_conclusion = data.get('overall_conclusion')
                report.audit_scope = data.get('audit_scope')
                report.llm_insight = data.get('llm_insight')
                report.potential_objective_summary = data.get('potential_objective_summary')

                from services.jurisdiction.service import stage_extracted_jurisdictions
                stage_extracted_jurisdictions(
                    self.db_session,
                    report,
                    data,
                    source_url=report.original_report_source_url,
                    source_content_sha256=report.content_sha256,
                )

                # Recommendations reference findings via related_finding_id
                # (FK without ON DELETE), so they must be deleted first.
                self.db_session.query(Recommendation).filter_by(report_id=report.id).delete()
                self.db_session.query(Finding).filter_by(report_id=report.id).delete()
                self.db_session.query(Objective).filter_by(report_id=report.id).delete()
                self.db_session.query(GlossaryTerm).filter_by(report_id=report.id).delete()

                finding_texts = []
                for finding_text in data.get('findings', []):
                    if isinstance(finding_text, dict):
                        finding_text = finding_text.get('finding_text', '')
                    if finding_text:
                        finding_texts.append(finding_text)
                finding_source_uids = assign_entity_source_uids(
                    report.source_uid, "finding", finding_texts
                )
                created_findings = []
                for finding_text, source_uid in zip(finding_texts, finding_source_uids):
                    finding = Finding(
                        report_id=report.id,
                        source_uid=source_uid,
                        finding_text=finding_text,
                    )
                    self.db_session.add(finding)
                    created_findings.append(finding)

                recommendation_texts = []
                for rec_text in data.get('recommendations', []):
                    if isinstance(rec_text, dict):
                        rec_text = rec_text.get('recommendation_text', '')
                    if rec_text:
                        recommendation_texts.append(rec_text)
                recommendation_source_uids = assign_entity_source_uids(
                    report.source_uid, "recommendation", recommendation_texts
                )
                created_recommendations = []
                for rec_text, source_uid in zip(
                    recommendation_texts, recommendation_source_uids
                ):
                    rec = Recommendation(
                        report_id=report.id,
                        source_uid=source_uid,
                        recommendation_text=rec_text,
                    )
                    self.db_session.add(rec)
                    created_recommendations.append(rec)

                objective_texts = []
                for obj_text in data.get('objectives', []):
                    if isinstance(obj_text, dict):
                        obj_text = obj_text.get('objective_text', '')
                    if obj_text:
                        objective_texts.append(obj_text)
                objective_source_uids = assign_entity_source_uids(
                    report.source_uid, "objective", objective_texts
                )
                for obj_text, source_uid in zip(objective_texts, objective_source_uids):
                    obj = Objective(
                        report_id=report.id,
                        source_uid=source_uid,
                        objective_text=obj_text,
                    )
                    self.db_session.add(obj)

                # Glossary: keep only entries whose acronym actually appears in
                # the extracted fields; log dropped and uncovered acronyms.
                from utils.glossary import validate_glossary
                glossary_validation = validate_glossary(
                    data.get('glossary', []) or [],
                    [
                        report.report_title or "",
                        report.overall_conclusion or "",
                        report.audit_scope or "",
                        *objective_texts,
                        *finding_texts,
                        *recommendation_texts,
                    ],
                )
                if glossary_validation.dropped:
                    logger.info(
                        "Report %s glossary: dropped %d entries not present in extracted fields: %s",
                        report.id, len(glossary_validation.dropped),
                        ", ".join(glossary_validation.dropped),
                    )
                if glossary_validation.missing:
                    logger.info(
                        "Report %s glossary: %d acronyms in extracted fields without definitions: %s",
                        report.id, len(glossary_validation.missing),
                        ", ".join(glossary_validation.missing),
                    )
                glossary_source_uids = assign_entity_source_uids(
                    report.source_uid,
                    "glossary_term",
                    [entry["acronym"] for entry in glossary_validation.kept],
                )
                for entry, source_uid in zip(glossary_validation.kept, glossary_source_uids):
                    self.db_session.add(
                        GlossaryTerm(
                            report_id=report.id,
                            source_uid=source_uid,
                            acronym=entry["acronym"],
                            definition=entry["definition"],
                            source=entry["source"],
                        )
                    )

                # Enrich the extracted entities: dollar amounts, LLM severity
                # scores, recommendation categories and finding links.
                if created_findings or created_recommendations:
                    self.db_session.flush()
                    enrichment_result = EnrichmentService().enrich_report(
                        db_session=self.db_session,
                        report=report,
                        findings=created_findings,
                        recommendations=created_recommendations,
                    )
                    if enrichment_result.errors:
                        logger.warning(
                            "Enrichment for report %s completed with errors: %s",
                            report.id,
                            "; ".join(enrichment_result.errors),
                        )

                # Replace keyword associations with the latest extracted set.
                raw_keywords = data.get('extracted_keywords', []) or []
                normalized_keywords = []
                seen = set()
                for keyword_text in raw_keywords:
                    if isinstance(keyword_text, dict):
                        keyword_text = keyword_text.get('keyword_text', '')
                    if not keyword_text:
                        continue
                    cleaned = " ".join(str(keyword_text).strip().split())
                    if not cleaned:
                        continue
                    dedupe_key = cleaned.casefold()
                    if dedupe_key in seen:
                        continue
                    seen.add(dedupe_key)
                    normalized_keywords.append(cleaned)

                report.keywords = []
                for keyword_text in normalized_keywords:
                    keyword = self.db_session.query(Keyword).filter_by(
                        keyword_text=keyword_text
                    ).first()
                    if not keyword:
                        keyword = Keyword(keyword_text=keyword_text)
                        self.db_session.add(keyword)
                        self.db_session.flush()
                    report.keywords.append(keyword)

                self._record_ai_processing_log(report.id, ai_log)

                report.has_summary = True
                report.summary_status = 'completed'
                report.summary_error = None
                self._set_publish_state(report)

                logger.info(f"Summary extraction completed for report {report.id}")
                return True
            else:
                report.has_summary = False
                report.summary_status = 'failed'
                report.summary_error = "AI extraction returned no data"
                self._set_publish_state(report)
                return False
                
        except Exception as e:
            logger.error(f"Summary extraction failed for report {report.id}: {e}")
            failed_log = getattr(e, "ai_log", None)
            if failed_log is not None:
                self._record_ai_processing_log(report.id, failed_log)
            report.has_summary = False
            report.summary_status = 'failed'
            report.summary_error = str(e)
            self._set_publish_state(report)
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
            
            from ingest.structure import extract_blocks_from_pdf, upsert_blocks, create_default_section
            from ingest.chunker import merge_and_chunk_blocks
            from ingest.embedder import upsert_chunks_with_embeddings

            existing_chunks = self.db_session.query(Chunk).filter(Chunk.report_pk == report.id).count()
            existing_blocks = self.db_session.query(Block).filter(Block.report_pk == report.id).count()
            existing_sections = self.db_session.query(Section).filter(Section.report_pk == report.id).count()

            if existing_chunks > 0:
                self.db_session.query(Chunk).filter(Chunk.report_pk == report.id).delete()
            if existing_blocks > 0:
                self.db_session.query(Block).filter(Block.report_pk == report.id).delete()
            if existing_sections > 0:
                self.db_session.query(Section).filter(Section.report_pk == report.id).delete()
            if existing_chunks or existing_blocks or existing_sections:
                logger.info(
                    "Deleted existing RAG rows for report %s: chunks=%s blocks=%s sections=%s",
                    report.id,
                    existing_chunks,
                    existing_blocks,
                    existing_sections,
                )
            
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
            
            report.has_embeddings = bool(all_chunks)
            report.embedding_status = 'completed' if all_chunks else 'failed'
            report.embedding_error = None if all_chunks else "No chunks generated for embedding pipeline"
            self._set_publish_state(report)

            logger.info(f"Embedding generation completed for report {report.id}")
            return bool(all_chunks)
            
        except Exception as e:
            logger.error(f"Embedding generation failed for report {report.id}: {e}")
            report.has_embeddings = False
            report.embedding_status = 'failed'
            report.embedding_error = str(e)
            self._set_publish_state(report)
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
        allow_missing_only: bool = False,
        target_report_id: Optional[int] = None,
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
            target_report_id: Reprocess this report instead of matching by hash or URL.
                Reprocessing reads the report's registered asset, whose bytes can
                differ from the hashes recorded at first ingestion.
            
        Returns:
            IngestionResult with details of what was done
        """
        report = None
        is_new = False
        try:
            metadata = self.extract_pdf_metadata(file_obj, filename)
            logger.info(f"Extracted metadata for {filename}: file_hash={metadata.file_hash[:8]}, content_hash={metadata.content_hash[:8]}, pages={metadata.page_count}")

            if len(metadata.raw_text.strip()) < MIN_EXTRACTABLE_TEXT_CHARS:
                logger.warning(
                    "Rejecting %s: only %d characters of extractable text (likely a scanned image)",
                    filename,
                    len(metadata.raw_text.strip()),
                )
                return IngestionResult(
                    success=False,
                    report_id=None,
                    action_taken=IngestionAction.SKIP_DUPLICATE,
                    error_message=(
                        "PDF contains no extractable text (likely a scanned image). "
                        "Run OCR on the file before ingesting."
                    ),
                )

            self._acquire_ingestion_lock(metadata.content_hash)
            
            if target_report_id is not None:
                existing_report = self.db_session.get(Report, target_report_id)
                if existing_report is None:
                    return IngestionResult(
                        success=False,
                        report_id=target_report_id,
                        action_taken=IngestionAction.SKIP_DUPLICATE,
                        error_message=f"Report {target_report_id} not found",
                    )
            else:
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
                # Nothing is processed, but still register the PDF when the
                # report has no asset yet.
                warning = None
                if existing_report is not None:
                    try:
                        self._ensure_pdf_stored(existing_report, metadata)
                    except AssetVersionConflict as conflict:
                        warning = str(conflict)
                        logger.warning("Duplicate %s not registered: %s", filename, conflict)
                self.db_session.commit()
                return IngestionResult(
                    success=True,
                    report_id=existing_report.id if existing_report else None,
                    action_taken=action,
                    was_duplicate=True,
                    summary_completed=existing_report.has_summary if existing_report else False,
                    embeddings_completed=existing_report.has_embeddings if existing_report else False,
                    warning=warning,
                )
            
            if target_report_id is not None:
                report, is_new = existing_report, False
            else:
                report, is_new = self.get_or_create_report(metadata, source_url)
            try:
                self._ensure_pdf_stored(report, metadata)
            except AssetVersionConflict as conflict:
                # The report already exists and keeps its verified asset; no
                # pipeline runs on unregistered bytes and its state is unchanged.
                logger.warning("Refusing to process %s: %s", filename, conflict)
                self.db_session.rollback()
                return IngestionResult(
                    success=False,
                    report_id=report.id,
                    action_taken=action,
                    error_message=str(conflict),
                    was_duplicate=True,
                    summary_completed=bool(report.has_summary),
                    embeddings_completed=bool(report.has_embeddings),
                )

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

            final_success = self._compute_final_success(
                run_summary=run_summary,
                run_embeddings=run_embeddings,
                needs=needs,
                summary_completed=summary_completed,
                embeddings_completed=embeddings_completed,
            )
            error_message = self._build_error_message(
                run_summary=run_summary,
                run_embeddings=run_embeddings,
                needs=needs,
                summary_completed=summary_completed,
                embeddings_completed=embeddings_completed,
            )
            self._set_publish_state(report)
            self.db_session.commit()
            
            return IngestionResult(
                success=final_success,
                report_id=report.id,
                action_taken=action,
                summary_completed=summary_completed,
                embeddings_completed=embeddings_completed,
                error_message=error_message,
                was_duplicate=not is_new
            )
            
        except Exception as e:
            logger.error(f"Ingestion failed for {filename}: {e}")
            self.db_session.rollback()

            if report is not None:
                try:
                    report = self.db_session.query(Report).get(report.id)
                    if report is not None:
                        report.status = 'failed'
                        report.hidden = True
                        if report.lifecycle_status != LIFECYCLE_EXCLUDED:
                            report.lifecycle_status = LIFECYCLE_QUARANTINED
                        if run_summary and not report.has_summary:
                            report.summary_status = 'failed'
                            report.summary_error = str(e)
                        if run_embeddings and not report.has_embeddings:
                            report.embedding_status = 'failed'
                            report.embedding_error = str(e)
                        self.db_session.commit()
                except Exception:
                    self.db_session.rollback()

            return IngestionResult(
                success=False,
                report_id=report.id if report is not None else None,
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

        try:
            self._ensure_pdf_stored(
                report,
                PDFMetadata(
                    filename=report.original_filename or "unknown.pdf",
                    file_size=len(raw_bytes),
                    file_hash=hashlib.sha256(raw_bytes).hexdigest(),
                    content_hash=report.content_sha256 or "",
                    page_count=report.pages or 0,
                    raw_text=raw_text or "",
                    raw_bytes=raw_bytes,
                ),
                actor="complete-existing-report",
                source_path=report.original_filename,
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

            needs = {"summary": needs_summary, "embeddings": needs_embeddings}
            final_success = self._compute_final_success(
                run_summary=True,
                run_embeddings=True,
                needs=needs,
                summary_completed=summary_completed,
                embeddings_completed=embeddings_completed,
            )
            error_message = self._build_error_message(
                run_summary=True,
                run_embeddings=True,
                needs=needs,
                summary_completed=summary_completed,
                embeddings_completed=embeddings_completed,
            )
            self._set_publish_state(report)
            self.db_session.commit()

            return IngestionResult(
                success=final_success,
                report_id=report_id,
                action_taken=action,
                summary_completed=summary_completed,
                embeddings_completed=embeddings_completed,
                error_message=error_message,
                was_duplicate=True
            )
        except Exception as e:
            self.db_session.rollback()
            return IngestionResult(
                success=False,
                report_id=report_id,
                action_taken=IngestionAction.RUN_BOTH,
                error_message=str(e),
                was_duplicate=True,
            )


def get_ingestion_service() -> IngestionService:
    """Factory function to get an IngestionService instance"""
    return IngestionService(db.session)
