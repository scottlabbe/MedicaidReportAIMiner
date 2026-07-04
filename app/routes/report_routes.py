"""Report routes blueprint for report management."""
import os
import io
import json
import hashlib
import logging
import time
import uuid
from pathlib import Path
from datetime import datetime
from flask import Blueprint, render_template, request, redirect, url_for, flash, jsonify, current_app
from werkzeug.utils import secure_filename
from app import db
import models as models_module
from models import (Report, Finding, Recommendation, Objective, Keyword,
                    AIProcessingLog, KeywordMapping,
                    report_keywords_association, ScrapingQueue, Chunk, Block, ResearchAgentRun,
                    ResearchAgentV4Run, ResearchAgentV4SubQuestion, ResearchAgentV4SQLAttempt,
                    ResearchAgentV4Followup, ResearchAgentV4Event,
                    ResearchAgentV5Run, ResearchAgentV5Question, ResearchAgentV5Attempt,
                    ResearchAgentV5Event, ResearchAgentV5LearningUpdate,
                    ResearchAgentV5Section, ResearchAgentV5ClaimAudit)
from utils.pdf_utils import (extract_text_from_pdf_memory,
                             extract_keywords_from_pdf_metadata_memory,
                             process_keywords, process_uploaded_file_memory)
from utils.ai_extraction import extract_data_with_openai
from utils.db_utils import check_duplicate_report, update_report_in_db
from sqlalchemy import asc, desc, func, or_, select
from utils.report_visibility import (
    non_excluded_report_filter,
    LIFECYCLE_ACTIVE,
    LIFECYCLE_EXCLUDED,
    LIFECYCLE_QUARANTINED,
)
from services.research import ResearchAgentOrchestrator, is_research_agent_v3_enabled
from services.research.types import ResearchRequest
from services.research_v4 import (
    ResearchAgentV4Orchestrator,
    ResearchV4Request,
    is_research_agent_v4_enabled,
)
from services.research_v4.json_utils import to_json_safe
from services.research_v4.persistence import ResearchV4Persistence
from services.research_v5 import (
    ResearchAgentV5Orchestrator,
    ResearchV5Request,
    is_research_agent_v5_enabled,
)
from services.research_v5.learning import LearningMemoryManager
from services.research_v5.memory import RunMemoryStore
from services.research_v5.persistence import ResearchV5Persistence
from services.research_v6 import ResearchAgentV6Orchestrator
from services.research_v6.api import handle_research_v6_request
from sqlalchemy.exc import OperationalError

report_bp = Blueprint('report', __name__)

SEVERITY_LABEL_OPTIONS = [
    "informational",
    "area_for_improvement",
    "deficiency",
    "noncompliance",
    "questioned_costs",
    "significant_deficiency",
    "material_noncompliance",
    "material_weakness",
    "adverse_opinion",
]


def _safe_severity_next_url(next_url: str | None) -> str:
    if next_url and next_url.startswith("/severity-review"):
        return next_url
    return url_for("report.severity_review")


def _safe_eval_result_filename(filename: str | None) -> str | None:
    if not filename:
        return None
    candidate = Path(filename).name
    if candidate != filename:
        return None
    if not candidate.startswith("eval_") or not candidate.endswith(".json"):
        return None
    return candidate


def _safe_agent_eval_result_filename(filename: str | None) -> str | None:
    if not filename:
        return None
    candidate = Path(filename).name
    if candidate != filename:
        return None
    if not candidate.startswith("agent_eval_") or not candidate.endswith(".json"):
        return None
    return candidate


_research_orchestrator: ResearchAgentOrchestrator | None = None
_research_v4_orchestrator: ResearchAgentV4Orchestrator | None = None
_research_v5_orchestrator: ResearchAgentV5Orchestrator | None = None
_research_v6_orchestrator: ResearchAgentV6Orchestrator | None = None


def _get_research_orchestrator() -> ResearchAgentOrchestrator:
    global _research_orchestrator
    if _research_orchestrator is None:
        _research_orchestrator = ResearchAgentOrchestrator()
    return _research_orchestrator


def _get_research_v4_orchestrator() -> ResearchAgentV4Orchestrator:
    global _research_v4_orchestrator
    if _research_v4_orchestrator is None:
        _research_v4_orchestrator = ResearchAgentV4Orchestrator()
    return _research_v4_orchestrator


def _get_research_v5_orchestrator() -> ResearchAgentV5Orchestrator:
    global _research_v5_orchestrator
    if _research_v5_orchestrator is None:
        _research_v5_orchestrator = ResearchAgentV5Orchestrator()
    return _research_v5_orchestrator


def _get_research_v6_orchestrator() -> ResearchAgentV6Orchestrator:
    global _research_v6_orchestrator
    if _research_v6_orchestrator is None:
        _research_v6_orchestrator = ResearchAgentV6Orchestrator()
    return _research_v6_orchestrator


def _persist_research_agent_run(
    *,
    correlation_id: str | None,
    query_text: str,
    request_payload: dict,
    plan_payload: dict | None,
    evidence_payload: list | None,
    answer_payload: dict | None,
    verifier_payload: dict | None,
    needs_clarification: bool,
    verifier_approved: bool,
    status: str,
    error_message: str | None,
    latency_ms: int | None,
) -> int | None:
    try:
        correlation_uuid = None
        if correlation_id:
            correlation_uuid = uuid.UUID(str(correlation_id))

        request_payload = _to_json_safe(request_payload)
        plan_payload = _to_json_safe(plan_payload)
        evidence_payload = _to_json_safe(evidence_payload)
        answer_payload = _to_json_safe(answer_payload)
        verifier_payload = _to_json_safe(verifier_payload)
        run = ResearchAgentRun(
            correlation_id=correlation_uuid,
            query_text=query_text,
            request_payload=request_payload,
            plan_payload=plan_payload,
            evidence_payload=evidence_payload,
            answer_payload=answer_payload,
            verifier_payload=verifier_payload,
            step_count=len((plan_payload or {}).get("steps", [])),
            citation_count=len((answer_payload or {}).get("citations", [])),
            needs_clarification=needs_clarification,
            verifier_approved=verifier_approved,
            status=status,
            error_message=error_message,
            latency_ms=latency_ms,
        )
        db.session.add(run)
        db.session.commit()
        return run.id
    except Exception:
        db.session.rollback()
        logging.exception("Failed to persist research agent run")
        return None


def _to_json_safe(value):
    if value is None:
        return None
    return json.loads(json.dumps(value, default=str))


def _coerce_bool(value, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _model_row_to_dict(row) -> dict:
    return {
        column.name: getattr(row, column.name)
        for column in row.__table__.columns
    }


def _persist_research_agent_v4_run(
    *,
    correlation_id: str,
    request_payload: dict,
    report_markdown: str,
    report_markdown_public: str,
    report_appendix_markdown: str,
    citations: list[dict],
    quotes: list[dict],
    claim_support: list[dict],
    subquestion_results: list[dict],
    outcomes: list,
    events: list,
    overall_confidence: float,
    limitations: list[str],
    latency_ms: int,
    status: str,
    error_message: str | None,
) -> int | None:
    persistence = ResearchV4Persistence(db)
    try:
        run = persistence.persist_run(
            models=models_module,
            correlation_id=correlation_id,
            query_text=request_payload.get("query", ""),
            request_payload=request_payload,
            report_mode=request_payload.get("report_mode", "brief"),
            status=status,
            overall_confidence=overall_confidence,
            report_markdown=report_markdown,
            report_markdown_public=report_markdown_public,
            report_appendix_markdown=report_appendix_markdown,
            citations_payload=citations,
            quotes_payload=quotes,
            claim_support_payload=claim_support,
            limitations=limitations,
            latency_ms=latency_ms,
            error_message=error_message,
        )

        subq_by_id: dict[str, ResearchAgentV4SubQuestion] = {}
        for subq in subquestion_results:
            row = persistence.persist_subquestion(
                models=models_module,
                run_id=run.id,
                subquestion={
                    **subq,
                    "trace_payload": {
                        "attempt_ids": subq.get("attempt_ids", []),
                    },
                },
            )
            subq_by_id[subq["subquestion_id"]] = row

        for outcome in outcomes:
            subq_id = outcome.subresult.subquestion_id
            subq_row = subq_by_id.get(subq_id)
            if not subq_row:
                continue
            for attempt in outcome.attempts:
                persistence.persist_sql_attempt(
                    models=models_module,
                    run_id=run.id,
                    subquestion_row_id=subq_row.id,
                    payload=attempt.model_dump(),
                )
            for followup in outcome.followups:
                persistence.persist_followup(
                    models=models_module,
                    run_id=run.id,
                    subquestion_row_id=subq_row.id,
                    payload=followup.model_dump(),
                )

        for event in events:
            persistence.persist_event(
                models=models_module,
                run_id=run.id,
                subquestion_id=event.payload.get("subquestion_id"),
                event_type=event.event_type,
                payload=event.model_dump(),
            )

        db.session.commit()
        return run.id
    except Exception:
        db.session.rollback()
        logging.exception("Failed to persist research agent v4 run")
        return None


def _persist_research_agent_v5_run(
    *,
    correlation_id: str,
    request_payload: dict,
    report_markdown: str,
    report_markdown_public: str,
    report_appendix_markdown: str,
    report_band: str,
    report_relevance_score: float,
    observations: list[str],
    matched_reports: list[dict],
    citations: list[dict],
    quotes: list[dict],
    claim_support: list[dict],
    report_outline: list[str],
    report_sections: list[dict],
    claim_audit: list[dict],
    grounding_warnings: list[str],
    question_results: list[dict],
    attempts: list[dict],
    events: list,
    learning_updates: dict,
    run_memory_paths: dict,
    overall_confidence: float,
    limitations: list[str],
    budget_limit_usd: float,
    budget_estimated_usd: float,
    budget_stop_reason: str | None,
    latency_ms: int,
    status: str,
    error_message: str | None,
) -> int | None:
    persistence = ResearchV5Persistence(db)
    def _persist_once() -> int:
        run = persistence.persist_run(
            models=models_module,
            correlation_id=uuid.UUID(correlation_id),
            query_text=request_payload.get("query", ""),
            request_payload=request_payload,
            report_mode=request_payload.get("report_mode", "brief"),
            status=status,
            report_band=report_band,
            report_relevance_score=report_relevance_score,
            overall_confidence=overall_confidence,
            report_markdown=report_markdown,
            report_markdown_public=report_markdown_public,
            report_appendix_markdown=report_appendix_markdown,
            observations_payload=observations,
            matched_reports_payload=matched_reports,
            citations_payload=citations,
            quotes_payload=quotes,
            claim_support_payload=claim_support,
            report_outline_payload=report_outline,
            report_sections_payload=report_sections,
            claim_audit_payload=claim_audit,
            grounding_warnings_payload=grounding_warnings,
            learning_updates_payload=learning_updates,
            run_memory_paths_payload=run_memory_paths,
            limitations=limitations,
            budget_limit_usd=budget_limit_usd,
            budget_estimated_usd=budget_estimated_usd,
            budget_stop_reason=budget_stop_reason,
            memory_root_path=run_memory_paths.get("memory_root"),
            latency_ms=latency_ms,
            error_message=error_message,
        )

        question_by_id: dict[str, ResearchAgentV5Question] = {}
        for question in question_results:
            row = persistence.persist_question(
                models=models_module,
                run_id=run.id,
                payload=question,
            )
            question_by_id[question["question_id"]] = row

        section_by_id: dict[str, ResearchAgentV5Section] = {}
        for position, section in enumerate(report_sections, start=1):
            section_row = persistence.persist_section(
                models=models_module,
                run_id=run.id,
                payload=section,
                position=position,
            )
            section_by_id[section.get("section_id") or ""] = section_row

        for claim in claim_audit:
            section_id = claim.get("section_id")
            linked_section = section_by_id.get(section_id or "")
            persistence.persist_claim_audit(
                models=models_module,
                run_id=run.id,
                section_row_id=(linked_section.id if linked_section else None),
                payload=claim,
            )

        for attempt in attempts:
            q_id = attempt.get("question_id")
            q_row = question_by_id.get(q_id)
            if not q_row:
                continue
            persistence.persist_attempt(
                models=models_module,
                run_id=run.id,
                question_row_id=q_row.id,
                payload=attempt,
            )

        for event in events:
            event_payload = event.model_dump() if hasattr(event, "model_dump") else _to_json_safe(event)
            persistence.persist_event(
                models=models_module,
                run_id=run.id,
                question_id=(event_payload.get("payload", {}) or {}).get("question_id"),
                event_type=event_payload.get("event_type", "event"),
                payload=event_payload,
            )

        for rule_id in learning_updates.get("new_candidates", []):
            persistence.persist_learning_update(
                models=models_module,
                run_id=run.id,
                update_type="new_candidate",
                rule_id=rule_id,
                payload={"rule_id": rule_id},
            )
        for rule_id in learning_updates.get("promoted_rules", []):
            persistence.persist_learning_update(
                models=models_module,
                run_id=run.id,
                update_type="promoted_rule",
                rule_id=rule_id,
                payload={"rule_id": rule_id},
            )

        db.session.commit()
        return run.id

    try:
        return _persist_once()
    except OperationalError:
        db.session.rollback()
        logging.exception("Failed to persist research agent v5 run (attempt 1). Retrying once.")
        try:
            db.session.get_bind().dispose()
        except Exception:
            pass
        try:
            return _persist_once()
        except Exception:
            db.session.rollback()
            logging.exception("Failed to persist research agent v5 run")
            return None
    except Exception:
        db.session.rollback()
        logging.exception("Failed to persist research agent v5 run")
        return None


def _parse_ai_selection(form_data):
    """
    Parse provider/model selection from forms.

    Supports:
    - New combined field: ai_provider_model (e.g. openai_gpt5, openai_gpt41, gemini)
    - Legacy fields: ai_provider, ai_model
    """
    selection = form_data.get('ai_provider_model')
    if selection == 'openai_gpt41':
        return ('openai', 'gpt-4.1-nano')
    if selection == 'gemini':
        return ('gemini', None)
    if selection == 'openai_gpt5':
        return ('openai', 'gpt-5-nano')

    ai_provider = form_data.get('ai_provider')
    ai_model = form_data.get('ai_model')

    # Legacy compatibility: ui previously used ai_model=openai|gemini as provider selector.
    if ai_provider is None and ai_model in ('openai', 'gemini'):
        ai_provider = ai_model
        ai_model = None

    ai_provider = ai_provider or 'openai'
    if ai_provider == 'openai':
        ai_model = ai_model or 'gpt-5-nano'
    else:
        ai_model = None

    return (ai_provider, ai_model)


@report_bp.route('/parse-review', methods=['GET', 'POST'])
def parse_review():
    """Page for reviewing raw PDF text extraction"""
    extracted_text = None

    if request.method == 'POST' and 'pdf_file' in request.files:
        pdf_file = request.files['pdf_file']

        if pdf_file.filename == '':
            flash('No file selected', 'error')
            return redirect(request.url)

        if pdf_file:
            try:
                # Process the uploaded file in memory
                pdf_io = io.BytesIO(pdf_file.read())

                # Extract text using PyMuPDF
                extracted_text = extract_text_from_pdf_memory(pdf_io)

                # Get file metadata for display
                filename = secure_filename(
                    pdf_file.filename) if pdf_file.filename else "unknown.pdf"
                file_size = len(pdf_io.getvalue())

                flash(
                    f'Successfully extracted text from {filename} ({file_size/1024:.1f} KB)',
                    'success')

            except Exception as e:
                flash(f'Error extracting text: {str(e)}', 'error')
                logging.error(f"PDF extraction error: {str(e)}")

    return render_template('parse_review.html', extracted_text=extracted_text)


@report_bp.route('/upload', methods=['GET', 'POST'])
def upload():
    """Unified upload page for PDF reports - handles both summary extraction and embeddings"""
    if request.method == 'POST':
        if 'files' not in request.files:
            flash('No files selected', 'danger')
            return redirect(request.url)

        files = request.files.getlist('files')

        if len(files) == 0 or files[0].filename == '':
            flash('No files selected', 'danger')
            return redirect(request.url)

        ai_provider, ai_model = _parse_ai_selection(request.form)
        run_summary = request.form.get('run_summary', 'true') == 'true'
        run_embeddings = request.form.get('run_embeddings', 'true') == 'true'
        force_update = request.form.get('force_update', 'false') == 'true'
        allow_missing_only = request.form.get('allow_missing_only', 'false') == 'true'
        
        if not run_summary and not run_embeddings:
            flash('Please select at least one processing option', 'danger')
            return redirect(request.url)

        from services.ingestion_service import get_ingestion_service, IngestionAction
        ingestion_service = get_ingestion_service()

        upload_results = []

        for file in files:
            if file.filename == '':
                continue

            if not file.filename.lower().endswith('.pdf'):
                upload_results.append({
                    'filename': file.filename,
                    'status': 'error',
                    'message': 'Only PDF files are allowed'
                })
                continue

            try:
                result = ingestion_service.ingest_pdf(
                    file_obj=file,
                    filename=file.filename,
                    run_summary=run_summary,
                    run_embeddings=run_embeddings,
                    ai_provider=ai_provider,
                    ai_model=ai_model,
                    force_update=force_update,
                    allow_missing_only=allow_missing_only
                )

                if result.success:
                    if result.action_taken == IngestionAction.SKIP_DUPLICATE:
                        if allow_missing_only:
                            message = f'Report fully processed (ID: {result.report_id}) - no missing pipelines to add.'
                        else:
                            message = f'Report exists (ID: {result.report_id}). Check "Add Missing Pipelines" or "Force Reprocess" to update.'
                        upload_results.append({
                            'filename': file.filename,
                            'status': 'duplicate',
                            'message': message,
                            'report_id': result.report_id,
                            'has_summary': result.summary_completed,
                            'has_embeddings': result.embeddings_completed
                        })
                    else:
                        actions = []
                        if result.summary_completed:
                            actions.append('summary extracted')
                        if result.embeddings_completed:
                            actions.append('embeddings generated')
                        action_str = ' and '.join(actions) if actions else 'processed'
                        
                        upload_results.append({
                            'filename': file.filename,
                            'status': 'success',
                            'message': f'Successfully {action_str}',
                            'report_id': result.report_id,
                            'has_summary': result.summary_completed,
                            'has_embeddings': result.embeddings_completed,
                            'was_duplicate': result.was_duplicate
                        })
                else:
                    upload_results.append({
                        'filename': file.filename,
                        'status': 'error',
                        'message': result.error_message or 'Unknown error'
                    })

            except Exception as e:
                logging.error(f"Error processing file {file.filename}: {e}")
                upload_results.append({
                    'filename': file.filename,
                    'status': 'error',
                    'message': str(e)
                })

        success_count = len([r for r in upload_results if r['status'] == 'success'])
        duplicate_count = len([r for r in upload_results if r['status'] == 'duplicate'])
        error_count = len([r for r in upload_results if r['status'] == 'error'])

        if success_count > 0:
            flash(f'Successfully processed {success_count} file{"s" if success_count != 1 else ""}', 'success')
        if duplicate_count > 0:
            flash(f'{duplicate_count} file{"s" if duplicate_count != 1 else ""} already fully processed', 'info')
        if error_count > 0:
            flash(f'{error_count} file{"s" if error_count != 1 else ""} had errors', 'warning')

        return render_template('upload.html', results=upload_results)

    return render_template('upload.html')


@report_bp.route('/upload/precheck', methods=['POST'])
def upload_precheck():
    """
    Pre-check uploaded files against database before processing.
    Returns status for each file (new, existing with summary, existing with embeddings, etc.)
    """
    if 'files' not in request.files:
        return jsonify({'error': 'No files provided'}), 400
    
    files = request.files.getlist('files')
    
    if len(files) == 0 or files[0].filename == '':
        return jsonify({'error': 'No files selected'}), 400
    
    from services.ingestion_service import get_ingestion_service
    ingestion_service = get_ingestion_service()
    
    file_statuses = []
    
    for file in files:
        if file.filename == '':
            continue
            
        if not file.filename.lower().endswith('.pdf'):
            file_statuses.append({
                'filename': file.filename,
                'status': 'invalid',
                'message': 'Only PDF files are allowed',
                'is_new': False,
                'has_summary': False,
                'has_embeddings': False,
                'report_id': None
            })
            continue
        
        try:
            metadata = ingestion_service.extract_pdf_metadata(file, file.filename)
            existing_report = ingestion_service.find_existing_report(metadata)
            
            if existing_report:
                file_statuses.append({
                    'filename': file.filename,
                    'status': 'existing',
                    'message': 'Report found in database',
                    'is_new': False,
                    'has_summary': existing_report.has_summary or False,
                    'has_embeddings': existing_report.has_embeddings or False,
                    'report_id': existing_report.id,
                    'report_title': existing_report.report_title,
                    'content_hash': metadata.content_hash
                })
            else:
                file_statuses.append({
                    'filename': file.filename,
                    'status': 'new',
                    'message': 'New report - will be processed',
                    'is_new': True,
                    'has_summary': False,
                    'has_embeddings': False,
                    'report_id': None,
                    'content_hash': metadata.content_hash
                })
                
        except Exception as e:
            logging.error(f"Error checking file {file.filename}: {e}")
            file_statuses.append({
                'filename': file.filename,
                'status': 'error',
                'message': str(e),
                'is_new': False,
                'has_summary': False,
                'has_embeddings': False,
                'report_id': None
            })
    
    return jsonify({'files': file_statuses})


@report_bp.route('/upload-queue', methods=['GET', 'POST'])
def upload_queue():
    """Legacy upload page that adds to review queue (for manual review before processing)"""
    if request.method == 'POST':
        if 'files' not in request.files:
            flash('No files selected', 'danger')
            return redirect(request.url)

        files = request.files.getlist('files')

        if len(files) == 0 or files[0].filename == '':
            flash('No files selected', 'danger')
            return redirect(request.url)

        ai_provider, ai_model = _parse_ai_selection(request.form)

        upload_results = []

        for file in files:
            if file.filename == '':
                continue

            if not file.filename.lower().endswith('.pdf'):
                upload_results.append({
                    'filename': file.filename,
                    'status': 'error',
                    'message': 'Only PDF files are allowed'
                })
                continue

            try:
                filename, file_size, file_hash, file_content = process_uploaded_file_memory(file)

                is_duplicate, existing_report, reason, is_hidden = check_duplicate_report(file_hash, filename)

                if is_duplicate:
                    if reason == 'file_hash':
                        upload_results.append({
                            'filename': file.filename,
                            'status': 'hidden_duplicate' if is_hidden else 'duplicate',
                            'message': f'Report already exists (ID: {existing_report.id if existing_report else "N/A"})',
                            'report_id': existing_report.id if existing_report else None,
                            'can_restore': is_hidden
                        })
                    else:
                        upload_results.append({
                            'filename': file.filename,
                            'status': 'hidden_warning' if is_hidden else 'warning',
                            'message': f'Report with same filename exists (ID: {existing_report.id if existing_report else "N/A"})',
                            'report_id': existing_report.id if existing_report else None,
                            'can_restore': is_hidden
                        })
                    continue

                upload_url = f"upload://{file_hash}"
                existing_queue_item = ScrapingQueue.query.filter_by(url=upload_url).first()

                if existing_queue_item:
                    upload_results.append({
                        'filename': file.filename,
                        'status': 'duplicate',
                        'message': f'File already in queue (ID: {existing_queue_item.id})',
                        'queue_id': existing_queue_item.id
                    })
                    continue

                queue_item = ScrapingQueue(
                    url=upload_url,
                    title=filename,
                    source_domain="manual_upload",
                    document_metadata={
                        'filename': filename,
                        'file_size': file_size,
                        'file_hash': file_hash,
                        'upload_source': 'manual_upload',
                        'original_filename': file.filename,
                        'file_content': file_content.hex(),
                        'ai_provider': ai_provider,
                        'ai_model': ai_model
                    },
                    ai_classification={
                        'is_medicaid_audit': True,
                        'confidence': 1.0,
                        'source': 'manual_upload',
                        'reasoning': 'File manually uploaded by user'
                    },
                    status='pending_review',
                    user_override=True
                )

                db.session.add(queue_item)
                db.session.commit()

                upload_results.append({
                    'filename': file.filename,
                    'status': 'queued',
                    'message': 'File added to review queue successfully',
                    'queue_id': queue_item.id
                })

            except Exception as e:
                logging.error(f"Error processing file {file.filename}: {e}")
                upload_results.append({
                    'filename': file.filename,
                    'status': 'error',
                    'message': str(e)
                })

        queued_count = len([r for r in upload_results if r['status'] == 'queued'])
        duplicate_count = len([r for r in upload_results if r['status'] in ['duplicate', 'hidden_duplicate']])
        error_count = len([r for r in upload_results if r['status'] == 'error'])

        if queued_count > 0:
            flash(f'Successfully added {queued_count} file{"s" if queued_count != 1 else ""} to review queue', 'success')
            return redirect(url_for('scraping.queue_review'))
        else:
            if duplicate_count > 0:
                flash(f'All {duplicate_count} file{"s" if duplicate_count != 1 else ""} were duplicates', 'info')
            if error_count > 0:
                flash(f'All {error_count} file{"s" if error_count != 1 else ""} had errors', 'danger')
            return render_template('upload_queue.html', results=upload_results)

    return render_template('upload_queue.html')


@report_bp.route('/review/<temp_id>', methods=['GET', 'POST'])
def review(temp_id):
    """Legacy review route kept for backwards compatibility (ingestion disabled)."""
    # Get extraction data from session
    extraction_data = current_app.config.get(f'temp_extraction_{temp_id}')

    if not extraction_data:
        flash('Extraction data not found or expired', 'danger')
        return redirect(url_for('report.upload'))

    report_data = extraction_data['report_data']
    ai_log = extraction_data['ai_log']
    file_metadata = extraction_data['file_metadata']

    if request.method == 'POST':
        message = (
            "Legacy review ingestion is disabled. "
            "Use /upload so all writes go through the unified ingestion pipeline."
        )
        if request.headers.get('X-Requested-With') == 'XMLHttpRequest':
            return jsonify({'error': message}), 410
        flash(message, 'warning')
        return redirect(url_for('report.upload'))

    # GET request - show review form
    return render_template('review.html',
                           report_data=report_data,
                           ai_log=ai_log,
                           file_metadata=file_metadata,
                           temp_id=temp_id)


@report_bp.route('/reports')
def reports():
    """Page listing all reports"""

    # ---- filters & search ----
    show_hidden = request.args.get('show_hidden', 'false').lower() == 'true'
    featured_only = request.args.get('featured_only',
                                     'false').lower() == 'true'
    search_query = (request.args.get('search') or "").strip()

    # Pagination (defaults are sane)
    page = request.args.get('page', 1, type=int)
    per_page = request.args.get('per_page', 25, type=int)

    # ---- sort parsing (supports both styles) ----
    # Style A: ?sort=title_asc
    sort_token = request.args.get('sort')

    # Style B: ?sort_by=title&sort_dir=asc
    sort_by_arg = request.args.get('sort_by')
    sort_dir_arg = request.args.get('sort_dir')

    if not sort_token and sort_by_arg:
        sort_token = f"{sort_by_arg}_{(sort_dir_arg or 'asc').lower()}"

    # default if nothing provided
    if not sort_token:
        sort_token = "created_at_desc"

    # normalize and validate
    try:
        sort_key, sort_dir = sort_token.rsplit("_", 1)
    except ValueError:
        sort_key, sort_dir = "created_at", "desc"

    sort_key = (sort_key or "created_at").lower()
    sort_dir = "desc" if (sort_dir or "desc").lower() not in (
        "asc", "desc") else sort_dir.lower()

    # ---- build safe sort expressions ----
    # publication date as YYYYMM (year may be NULL on some rows; treat as 0)
    pub_ym = (func.coalesce(Report.publication_year, 0) * 100 +
              func.coalesce(Report.publication_month, 1))

    # Map friendly keys -> actual columns/expressions
    sort_map = {
        "title": Report.report_title,
        "organization": Report.audit_organization,
        "state": Report.state,
        "featured": Report.featured,
        "publication_date": pub_ym,
        "created_at": Report.created_at,
        # add more here if you add columns to the UI
    }

    order_expr = sort_map.get(sort_key, Report.created_at)
    direction = desc if sort_dir == "desc" else asc

    # ---- base query ----
    query = Report.query

    if not show_hidden:
        query = query.filter(non_excluded_report_filter(Report))

    if featured_only:
        query = query.filter(Report.featured == True)

    if search_query:
        # tweak these fields as you see fit
        like = f"%{search_query}%"
        query = query.filter(
            or_(
                Report.report_title.ilike(like),
                Report.audit_organization.ilike(like),
                Report.state.ilike(like),
                # Report.summary.ilike(like),  # uncomment if you have this field
            ))

    # ---- apply sort (with stable tiebreaker) ----
    query = query.order_by(direction(order_expr), desc(Report.id))

    # ---- paginate ----
    reports = query.paginate(page=page, per_page=per_page, error_out=False)

    # ---- counts for UI ----
    total_reports = Report.query.filter(non_excluded_report_filter(Report)).count()
    hidden_count = Report.query.filter(Report.lifecycle_status == LIFECYCLE_EXCLUDED).count()
    featured_count = Report.query.filter(
        non_excluded_report_filter(Report),
        Report.featured.is_(True)
    ).count()

    # expose both styles so your current template links keep working
    return render_template(
        "reports.html",
        reports=reports,
        pagination=reports,
        total_reports=total_reports,
        hidden_count=hidden_count,
        featured_count=featured_count,
        show_hidden=show_hidden,
        featured_only=featured_only,
        search_query=search_query,
        # unified sort token and split parts
        sort=f"{sort_key}_{sort_dir}",
        sort_by=sort_key,
        sort_dir=sort_dir,
        per_page=per_page,
    )


@report_bp.route('/report/<int:report_id>')
def report_detail(report_id):
    """Page showing detailed view of a single report"""
    report = Report.query.get_or_404(report_id)
    return render_template('report_detail.html', report=report)


@report_bp.route('/severity-review')
def severity_review():
    """Review and triage LLM-assigned finding severities."""
    page = request.args.get('page', 1, type=int)
    per_page = request.args.get('per_page', 30, type=int)
    per_page = max(10, min(per_page, 200))

    needs_review = (request.args.get('needs_review') or 'all').lower()
    search_query = (request.args.get('search') or '').strip()
    state = (request.args.get('state') or '').strip().upper()
    report_id = request.args.get('report_id', type=int)
    max_confidence = request.args.get('max_confidence', type=float)
    min_score = request.args.get('min_score', type=int)
    sort_by = (request.args.get('sort_by') or 'triage').lower()
    report_visibility = (request.args.get('report_visibility') or 'active').lower()
    if report_visibility not in {"active", "hidden", "all"}:
        report_visibility = "active"

    stmt = (
        select(Finding, Report)
        .join(Report, Finding.report_id == Report.id)
        .where(Finding.severity_score.isnot(None))
    )

    if needs_review == 'yes':
        stmt = stmt.where(Finding.severity_needs_review.is_(True))
    elif needs_review == 'no':
        stmt = stmt.where(Finding.severity_needs_review.is_(False))

    if report_visibility == "active":
        stmt = stmt.where(
            Report.hidden.is_(False),
            Report.lifecycle_status != LIFECYCLE_EXCLUDED,
        )
    elif report_visibility == "hidden":
        stmt = stmt.where(
            or_(
                Report.hidden.is_(True),
                Report.lifecycle_status == LIFECYCLE_EXCLUDED,
            )
        )

    if state:
        stmt = stmt.where(func.upper(Report.state) == state)

    if report_id:
        stmt = stmt.where(Finding.report_id == report_id)

    if max_confidence is not None:
        stmt = stmt.where(
            or_(Finding.severity_confidence.is_(None), Finding.severity_confidence <= max_confidence)
        )

    if min_score is not None:
        stmt = stmt.where(Finding.severity_score >= min_score)

    if search_query:
        like = f"%{search_query}%"
        stmt = stmt.where(
            or_(
                Finding.finding_text.ilike(like),
                Finding.severity_reason.ilike(like),
                Report.report_title.ilike(like),
                Report.audit_organization.ilike(like),
            )
        )

    if sort_by == 'confidence_asc':
        stmt = stmt.order_by(
            Finding.severity_confidence.asc().nullsfirst(),
            Finding.severity_score.desc().nullslast(),
            Finding.severity_scored_at.desc().nullslast(),
            Finding.id.desc(),
        )
    elif sort_by == 'score_desc':
        stmt = stmt.order_by(
            Finding.severity_score.desc().nullslast(),
            Finding.severity_confidence.asc().nullsfirst(),
            Finding.id.desc(),
        )
    else:
        stmt = stmt.order_by(
            Finding.severity_needs_review.desc(),
            Finding.severity_confidence.asc().nullsfirst(),
            Finding.severity_score.desc().nullslast(),
            Finding.severity_scored_at.desc().nullslast(),
            Finding.id.desc(),
        )

    pagination = db.paginate(stmt, page=page, per_page=per_page, error_out=False)
    rows = []
    for item in pagination.items:
        finding = None
        report = None

        if isinstance(item, Finding):
            finding = item
            report = finding.report
        elif isinstance(item, tuple) and len(item) >= 2:
            finding, report = item[0], item[1]
        elif hasattr(item, "_mapping"):
            mapping = item._mapping
            finding = mapping.get(Finding) or mapping.get("Finding")
            report = mapping.get(Report) or mapping.get("Report")
            if finding is not None and report is None:
                report = finding.report

        if finding is None:
            continue
        if report is None:
            report = finding.report

        rows.append({"finding": finding, "report": report})

    total_scored = db.session.scalar(
        select(func.count()).select_from(Finding).where(Finding.severity_score.isnot(None))
    ) or 0
    needs_review_count = db.session.scalar(
        select(func.count()).select_from(Finding).where(
            Finding.severity_score.isnot(None),
            Finding.severity_needs_review.is_(True),
        )
    ) or 0
    low_confidence_count = db.session.scalar(
        select(func.count()).select_from(Finding).where(
            Finding.severity_score.isnot(None),
            Finding.severity_confidence.isnot(None),
            Finding.severity_confidence < 0.75,
        )
    ) or 0

    return render_template(
        'severity_review.html',
        rows=rows,
        pagination=pagination,
        total_scored=total_scored,
        needs_review_count=needs_review_count,
        low_confidence_count=low_confidence_count,
        severity_labels=SEVERITY_LABEL_OPTIONS,
        filters={
            "needs_review": needs_review,
            "search": search_query,
            "state": state,
            "report_id": report_id or "",
            "max_confidence": "" if max_confidence is None else max_confidence,
            "min_score": "" if min_score is None else min_score,
            "sort_by": sort_by,
            "report_visibility": report_visibility,
            "per_page": per_page,
        },
    )


@report_bp.route('/severity-review/finding/<int:finding_id>/approve', methods=['POST'])
def severity_approve_finding(finding_id):
    finding = Finding.query.get_or_404(finding_id)
    finding.severity_needs_review = False
    if not finding.severity_method:
        finding.severity_method = "manual"
    finding.severity_scored_at = datetime.utcnow()
    db.session.commit()
    flash(f'Finding {finding.id} marked as reviewed.', 'success')
    return redirect(_safe_severity_next_url(request.form.get('next')))


@report_bp.route('/severity-review/finding/<int:finding_id>/flag', methods=['POST'])
def severity_flag_finding(finding_id):
    finding = Finding.query.get_or_404(finding_id)
    finding.severity_needs_review = True
    finding.severity_method = "manual"
    finding.severity_scored_at = datetime.utcnow()
    db.session.commit()
    flash(f'Finding {finding.id} flagged for manual review.', 'warning')
    return redirect(_safe_severity_next_url(request.form.get('next')))


@report_bp.route('/severity-review/finding/<int:finding_id>/update', methods=['POST'])
def severity_update_finding(finding_id):
    finding = Finding.query.get_or_404(finding_id)
    try:
        severity_score = request.form.get('severity_score', type=int)
        severity_label = (request.form.get('severity_label') or '').strip().lower()
        severity_reason = (request.form.get('severity_reason') or '').strip()
        confidence = request.form.get('severity_confidence', type=float)
        keep_flagged = request.form.get('keep_flagged') == 'on'

        if severity_score is None or severity_score < 0 or severity_score > 10:
            raise ValueError("Severity score must be between 0 and 10.")
        if severity_label not in SEVERITY_LABEL_OPTIONS:
            raise ValueError("Invalid severity label.")
        if not severity_reason:
            raise ValueError("Severity reason is required.")
        if confidence is None or confidence < 0 or confidence > 1:
            raise ValueError("Confidence must be between 0 and 1.")

        finding.severity_score = severity_score
        finding.severity_label = severity_label
        finding.severity_reason = severity_reason
        finding.severity_confidence = confidence
        finding.severity_method = "manual"
        finding.severity_model = "manual_override"
        finding.severity_scored_at = datetime.utcnow()
        finding.severity_needs_review = keep_flagged
        db.session.commit()
        flash(f'Finding {finding.id} severity updated.', 'success')
    except Exception as exc:
        db.session.rollback()
        flash(f'Unable to update finding {finding.id}: {exc}', 'danger')
    return redirect(_safe_severity_next_url(request.form.get('next')))


@report_bp.route('/research-eval', methods=['GET', 'POST'])
def research_eval():
    """Run SQL query eval and review saved eval runs."""
    from services.research.eval.run_eval import RESULTS_DIR, load_test_set, run_eval_detailed

    test_set = load_test_set()
    cases = test_set.get("test_cases", [])
    categories = sorted({case.get("category") for case in cases if case.get("category")})
    case_ids = sorted([case.get("id") for case in cases if case.get("id")])

    if request.method == 'POST':
        selected_case = (request.form.get('case') or '').strip() or None
        selected_category = (request.form.get('category') or '').strip() or None

        if selected_case and selected_case not in case_ids:
            flash(f"Unknown case ID: {selected_case}", "warning")
            return redirect(url_for('report.research_eval'))

        if selected_category and selected_category not in categories:
            flash(f"Unknown category: {selected_category}", "warning")
            return redirect(url_for('report.research_eval'))

        try:
            summary = run_eval_detailed(
                db.session,
                case_filter=selected_case,
                category_filter=selected_category,
            )
            result_file = Path(summary["output_path"]).name
            flash(
                f"Eval completed: {summary['passed']}/{summary['total']} passed ({summary['failed']} failed).",
                "success" if summary["failed"] == 0 else "warning",
            )
            return redirect(
                url_for(
                    'report.research_eval',
                    result=result_file,
                    case=selected_case or "",
                    category=selected_category or "",
                )
            )
        except Exception as exc:
            logging.exception("Research eval run failed")
            flash(f"Eval run failed: {exc}", "danger")
            return redirect(url_for('report.research_eval'))

    selected_case = (request.args.get('case') or '').strip() or None
    selected_category = (request.args.get('category') or '').strip() or None

    result_files = sorted(RESULTS_DIR.glob("eval_*.json"), reverse=True) if RESULTS_DIR.exists() else []
    result_names = [path.name for path in result_files[:30]]
    selected_result = _safe_eval_result_filename(request.args.get('result')) or (result_names[0] if result_names else None)

    selected_summary = None
    if selected_result:
        result_path = RESULTS_DIR / selected_result
        try:
            if result_path.exists():
                with open(result_path, "r", encoding="utf-8") as f:
                    selected_summary = json.load(f)
                    selected_summary["file_name"] = selected_result
                    for result in selected_summary.get("results", []):
                        if not isinstance(result.get("sql_params"), dict):
                            result["sql_params"] = {}
                        if not isinstance(result.get("result_preview"), list):
                            result["result_preview"] = []
        except Exception as exc:
            flash(f"Unable to load result file {selected_result}: {exc}", "danger")

    return render_template(
        "research_eval.html",
        categories=categories,
        case_ids=case_ids,
        selected_case=selected_case or "",
        selected_category=selected_category or "",
        selected_summary=selected_summary,
        result_names=result_names,
        selected_result=selected_result or "",
    )


@report_bp.route('/research-agent-eval', methods=['GET', 'POST'])
def research_agent_eval():
    """Run and view Research Agent v3 eval outputs."""
    from services.research.eval.run_agent_eval import RESULTS_DIR, run_agent_eval

    if request.method == 'POST':
        selected_case = (request.form.get('case') or '').strip() or None
        selected_category = (request.form.get('category') or '').strip() or None
        try:
            summary = run_agent_eval(db.session, case_id=selected_case, category=selected_category)
            result_file = Path(summary["output_path"]).name
            result_summary = summary.get("summary", {})
            flash(
                f"Agent eval completed: {result_summary.get('passed', 0)}/{result_summary.get('total', 0)} passed.",
                "success" if result_summary.get("failed", 1) == 0 else "warning",
            )
            return redirect(
                url_for(
                    'report.research_agent_eval',
                    result=result_file,
                    case=selected_case or "",
                    category=selected_category or "",
                )
            )
        except Exception as exc:
            logging.exception("Research agent eval run failed")
            flash(f"Research agent eval failed: {exc}", "danger")
            return redirect(url_for('report.research_agent_eval'))

    result_files = sorted(RESULTS_DIR.glob("agent_eval_*.json"), reverse=True) if RESULTS_DIR.exists() else []
    result_names = [path.name for path in result_files[:30]]
    selected_result = _safe_agent_eval_result_filename(request.args.get('result')) or (result_names[0] if result_names else None)

    selected_summary = None
    if selected_result:
        result_path = RESULTS_DIR / selected_result
        try:
            if result_path.exists():
                with open(result_path, "r", encoding="utf-8") as f:
                    selected_summary = json.load(f)
                    selected_summary["file_name"] = selected_result
        except Exception as exc:
            flash(f"Unable to load result file {selected_result}: {exc}", "danger")

    categories = []
    case_ids = []
    try:
        with open(Path("services/research/eval/agent_eval_set.json"), "r", encoding="utf-8") as f:
            eval_set = json.load(f)
            cases = eval_set.get("cases", [])
            categories = sorted({case.get("category") for case in cases if case.get("category")})
            case_ids = sorted([case.get("id") for case in cases if case.get("id")])
    except Exception:
        pass

    return render_template(
        "research_agent_eval.html",
        categories=categories,
        case_ids=case_ids,
        selected_case=(request.args.get('case') or '').strip(),
        selected_category=(request.args.get('category') or '').strip(),
        selected_summary=selected_summary,
        result_names=result_names,
        selected_result=selected_result or "",
    )


@report_bp.route('/research-runs')
def research_runs():
    """Browse persisted Research Agent v3 execution runs."""
    status = (request.args.get("status") or "").strip().lower()
    page = request.args.get("page", 1, type=int)
    per_page = min(max(request.args.get("per_page", 25, type=int), 5), 100)

    query = ResearchAgentRun.query
    if status in {"completed", "needs_clarification", "failed"}:
        query = query.filter(ResearchAgentRun.status == status)

    pagination = query.order_by(ResearchAgentRun.created_at.desc()).paginate(
        page=page, per_page=per_page, error_out=False
    )

    return render_template(
        "research_runs.html",
        runs=pagination.items,
        pagination=pagination,
        selected_status=status,
        per_page=per_page,
    )


@report_bp.route('/research-runs/<int:run_id>')
def research_run_detail(run_id: int):
    """Inspect one Research Agent v3 execution trace."""
    run = ResearchAgentRun.query.get_or_404(run_id)
    return render_template("research_run_detail.html", run=run)


@report_bp.route('/research-v4-runs')
@report_bp.route('/research-v5-runs')
def research_v4_runs():
    """Browse persisted Research Agent v5 execution runs."""
    status = (request.args.get("status") or "").strip().lower()
    report_band = (request.args.get("report_band") or "").strip().lower()
    page = request.args.get("page", 1, type=int)
    per_page = min(max(request.args.get("per_page", 25, type=int), 5), 100)

    query = ResearchAgentV5Run.query
    if status in {"completed", "partial", "failed"}:
        query = query.filter(ResearchAgentV5Run.status == status)
    if report_band in {"none", "sparse", "adequate"}:
        query = query.filter(ResearchAgentV5Run.report_band == report_band)

    pagination = query.order_by(ResearchAgentV5Run.created_at.desc()).paginate(
        page=page, per_page=per_page, error_out=False
    )

    return render_template(
        "research_v4_runs.html",
        runs=pagination.items,
        pagination=pagination,
        selected_status=status,
        selected_report_band=report_band,
        per_page=per_page,
    )


@report_bp.route('/research-v4-runs/<int:run_id>')
@report_bp.route('/research-v5-runs/<int:run_id>')
def research_v4_run_detail(run_id: int):
    """Inspect one Research Agent v5 execution trace and output report."""
    run = ResearchAgentV5Run.query.get_or_404(run_id)
    subquestions = (
        ResearchAgentV5Question.query
        .filter(ResearchAgentV5Question.run_id == run.id)
        .order_by(ResearchAgentV5Question.id.asc())
        .all()
    )
    attempts = (
        ResearchAgentV5Attempt.query
        .filter(ResearchAgentV5Attempt.run_id == run.id)
        .order_by(
            ResearchAgentV5Attempt.question_id.asc(),
            ResearchAgentV5Attempt.attempt_index.asc(),
            ResearchAgentV5Attempt.id.asc(),
        )
        .all()
    )
    events = (
        ResearchAgentV5Event.query
        .filter(ResearchAgentV5Event.run_id == run.id)
        .order_by(ResearchAgentV5Event.created_at.asc(), ResearchAgentV5Event.id.asc())
        .all()
    )
    learning_updates = (
        ResearchAgentV5LearningUpdate.query
        .filter(ResearchAgentV5LearningUpdate.run_id == run.id)
        .order_by(ResearchAgentV5LearningUpdate.created_at.asc(), ResearchAgentV5LearningUpdate.id.asc())
        .all()
    )
    sections = (
        ResearchAgentV5Section.query
        .filter(ResearchAgentV5Section.run_id == run.id)
        .order_by(ResearchAgentV5Section.position.asc(), ResearchAgentV5Section.id.asc())
        .all()
    )
    claim_audit = (
        ResearchAgentV5ClaimAudit.query
        .filter(ResearchAgentV5ClaimAudit.run_id == run.id)
        .order_by(ResearchAgentV5ClaimAudit.id.asc())
        .all()
    )
    subquestions_payload = [_to_json_safe(_model_row_to_dict(item)) for item in subquestions]
    attempts_payload = [_to_json_safe(_model_row_to_dict(item)) for item in attempts]
    citations_payload = _to_json_safe(run.citations_payload or [])
    matched_reports_payload = _to_json_safe(run.matched_reports_payload or [])
    citation_count_by_qid: dict[str, int] = {}
    for item in citations_payload:
        qid = item.get("question_id")
        if not qid:
            continue
        citation_count_by_qid[qid] = citation_count_by_qid.get(qid, 0) + 1
    attempts_by_qid: dict[str, list[dict]] = {}
    for item in attempts_payload:
        attempts_by_qid.setdefault(item.get("question_id"), []).append(item)
    task_diagnostics_payload: list[dict] = []
    for question in subquestions_payload:
        qid = question.get("question_id")
        q_attempts = attempts_by_qid.get(qid, [])
        matched_count = max((len(item.get("matched_reports_payload") or []) for item in q_attempts), default=0)
        evidence_count = max((len(item.get("evidence_payload") or []) for item in q_attempts), default=0)
        errors = [item.get("error") for item in q_attempts if item.get("error")]
        status = question.get("status")
        task_diagnostics_payload.append(
            {
                "question_id": qid,
                "status": status,
                "row_count": evidence_count,
                "matched_report_count": matched_count,
                "citation_count": citation_count_by_qid.get(qid, 0),
                "grounding_ratio": round((matched_count / max(evidence_count, 1)) if evidence_count else 0.0, 4),
                "skip_reason": (
                    "dependency"
                    if status == "skipped_dependency"
                    else "budget"
                    if status == "skipped_budget"
                    else "time"
                    if status == "skipped_time"
                    else None
                ),
                "error_message": errors[-1] if errors else None,
            }
        )
    grounding_stats_payload = {
        "distinct_report_count": len({int(item.get("report_id")) for item in citations_payload if item.get("report_id") is not None}),
        "citation_count": len(citations_payload),
        "grounding_ratio": round(
            (len({int(item.get("report_id")) for item in citations_payload if item.get("report_id") is not None}) / max(len(matched_reports_payload or []), 1))
            if matched_reports_payload
            else 0.0,
            4,
        ),
    }

    return render_template(
        "research_v4_run_detail.html",
        run=run,
        report_markdown_public=run.report_markdown_public or run.report_markdown,
        report_appendix_markdown=run.report_appendix_markdown or "",
        report_outline_payload=_to_json_safe(run.report_outline_payload or []),
        report_sections_payload=_to_json_safe(run.report_sections_payload or []),
        claim_audit_payload=_to_json_safe(run.claim_audit_payload or []),
        grounding_warnings_payload=_to_json_safe(run.grounding_warnings_payload or []),
        citations_payload=citations_payload,
        quotes_payload=_to_json_safe(run.quotes_payload or []),
        claim_support_payload=_to_json_safe(run.claim_support_payload or []),
        subquestions=subquestions_payload,
        attempts=attempts_payload,
        followups=[],
        events=[_to_json_safe(_model_row_to_dict(item)) for item in events],
        learning_updates=[_to_json_safe(_model_row_to_dict(item)) for item in learning_updates],
        persisted_sections=[_to_json_safe(_model_row_to_dict(item)) for item in sections],
        persisted_claim_audit=[_to_json_safe(_model_row_to_dict(item)) for item in claim_audit],
        run_memory_paths=_to_json_safe(run.run_memory_paths_payload or {}),
        task_diagnostics_payload=task_diagnostics_payload,
        grounding_stats_payload=grounding_stats_payload,
    )


@report_bp.route('/api/research/ask', methods=['POST'])
def research_ask():
    """Research Agent v3 endpoint with plan/evidence/citation output."""
    if not is_research_agent_v3_enabled():
        return jsonify(
            {
                "error": "Research Agent v3 is disabled. Set RESEARCH_AGENT_V3_ENABLED=true to enable.",
                "feature_flag": "RESEARCH_AGENT_V3_ENABLED",
            }
        ), 403

    started = time.perf_counter()
    req = None
    payload = {}
    try:
        payload = request.get_json(silent=True) or {}
        query = (payload.get("query") or "").strip()
        if not query:
            return jsonify({"error": "Field 'query' is required."}), 400

        req = ResearchRequest(
            query=query,
            user_filters=payload.get("user_filters"),
            mode=payload.get("mode", "answer"),
            max_steps=payload.get("max_steps", 10),
            debug=(request.args.get("debug", "false").lower() == "true"),
        )

        orchestrator = _get_research_orchestrator()
        response = orchestrator.run(db.session, req)

        body = {
            "request": response.request.model_dump(),
            "plan": response.plan.model_dump(),
            "answer": response.answer.model_dump(),
            "verifier": response.verifier.model_dump(),
            "correlation_id": response.correlation_id,
        }
        if req.debug:
            body["evidence"] = [item.model_dump() for item in response.evidence]

        latency_ms = int((time.perf_counter() - started) * 1000)
        run_id = _persist_research_agent_run(
            correlation_id=response.correlation_id,
            query_text=query,
            request_payload=response.request.model_dump(),
            plan_payload=response.plan.model_dump(),
            evidence_payload=[item.model_dump() for item in response.evidence],
            answer_payload=response.answer.model_dump(),
            verifier_payload=response.verifier.model_dump(),
            needs_clarification=response.plan.needs_clarification,
            verifier_approved=response.verifier.approved,
            status="needs_clarification" if response.plan.needs_clarification else "completed",
            error_message=None,
            latency_ms=latency_ms,
        )
        body["run_id"] = run_id

        status_code = 200 if response.verifier.approved else 422
        return jsonify(_to_json_safe(body)), status_code
    except Exception as exc:
        logging.exception("Research Agent v3 request failed")
        latency_ms = int((time.perf_counter() - started) * 1000)
        _persist_research_agent_run(
            correlation_id=None,
            query_text=(req.query if req else payload.get("query", "")),
            request_payload=(req.model_dump() if req else payload),
            plan_payload=None,
            evidence_payload=None,
            answer_payload=None,
            verifier_payload=None,
            needs_clarification=False,
            verifier_approved=False,
            status="failed",
            error_message=str(exc),
            latency_ms=latency_ms,
        )
        return jsonify({"error": str(exc)}), 500


@report_bp.route('/api/research/v4/ask', methods=['POST'])
def research_v4_ask():
    """Research Agent v5 endpoint behind the existing /api/research/v4/ask path."""
    if not is_research_agent_v5_enabled():
        return jsonify(
            {
                "error": "Research Agent v5 is disabled. Set RESEARCH_AGENT_V5_ENABLED=true (or RESEARCH_AGENT_V4_ENABLED=true) to enable.",
                "feature_flag": "RESEARCH_AGENT_V5_ENABLED",
            }
        ), 403

    started = time.perf_counter()
    payload = {}
    req = None
    try:
        payload = request.get_json(silent=True) or {}
        query = (payload.get("query") or "").strip()
        report_mode = (payload.get("report_mode") or "").strip().lower()
        include_appendix = _coerce_bool(payload.get("include_appendix"), default=True)

        if not query:
            return jsonify({"error": "Field 'query' is required."}), 400
        if report_mode not in {"brief", "deep"}:
            return jsonify({"error": "Field 'report_mode' is required and must be one of: brief, deep."}), 400

        req = ResearchV5Request(
            query=query,
            report_mode=report_mode,
            include_appendix=include_appendix,
            user_filters=payload.get("user_filters"),
            debug=_coerce_bool(payload.get("debug", False)),
        )

        orchestrator = _get_research_v5_orchestrator()
        result = orchestrator.run(db.session, req)
        response = result["response"]
        plan = result["plan"]
        outcomes = result["outcomes"]  # list[WorkerOutcome]
        events = result["events"]
        attempts = result["attempts"]
        latency_ms = result["latency_ms"]
        budget_spent_estimated_usd = result["budget_spent_estimated_usd"]
        budget_stop_reason = result.get("budget_stop_reason")

        question_results_payload = [item.model_dump() for item in response.question_results]
        attempts_payload = [item.model_dump() for item in attempts]

        run_status = "completed"
        if budget_stop_reason or any(item.status in {"timeout", "failed", "skipped_dependency", "skipped_budget", "skipped_time"} for item in response.question_results):
            run_status = "partial"

        initial_learning_updates = response.learning_updates.model_dump()
        initial_run_memory_paths = {
            "manifest": "",
            "final_report_md": "",
            "final_report_json": "",
            "memory_root": "",
        }

        run_id = _persist_research_agent_v5_run(
            correlation_id=response.correlation_id,
            request_payload=req.model_dump(),
            report_markdown=response.report_markdown,
            report_markdown_public=response.report_markdown_public,
            report_appendix_markdown=response.report_appendix_markdown if req.include_appendix else "",
            report_band=response.report_band,
            report_relevance_score=response.report_relevance_score,
            observations=response.observations,
            matched_reports=[item.model_dump() for item in response.matched_reports],
            citations=[item.model_dump() for item in response.citations],
            quotes=[item.model_dump() for item in response.quotes],
            claim_support=[item.model_dump() for item in response.claim_support],
            report_outline=response.report_outline,
            report_sections=[item.model_dump() for item in response.report_sections],
            claim_audit=[item.model_dump() for item in response.claim_audit],
            grounding_warnings=response.grounding_warnings,
            question_results=question_results_payload,
            attempts=attempts_payload,
            events=events,
            learning_updates=initial_learning_updates,
            run_memory_paths=initial_run_memory_paths,
            overall_confidence=response.overall_confidence,
            limitations=response.limitations,
            budget_limit_usd=orchestrator.config.budget_limit_usd,
            budget_estimated_usd=budget_spent_estimated_usd,
            budget_stop_reason=budget_stop_reason,
            latency_ms=latency_ms,
            status=run_status,
            error_message=None,
        )

        final_memory_paths = initial_run_memory_paths
        final_learning_updates = initial_learning_updates
        try:
            memory_store = RunMemoryStore(orchestrator.config.memory_root)
            artifact_run_key = run_id if run_id is not None else response.correlation_id
            final_memory_paths = memory_store.write_run_artifacts(
                run_id=artifact_run_key,
                payload={
                    "query": req.query,
                    "manifest": {
                        "run_id": run_id,
                        "correlation_id": response.correlation_id,
                        "status": run_status,
                        "report_band": response.report_band,
                        "report_relevance_score": response.report_relevance_score,
                        "created_at": datetime.utcnow().isoformat(),
                        "db_persisted": run_id is not None,
                    },
                    "plan": plan.model_dump(),
                    "researchers": [
                        {
                            "question_result": outcome.question_result.model_dump(),
                            "attempts": [item.model_dump() for item in outcome.attempts],
                        }
                        for outcome in outcomes
                    ],
                    "evidence_ledger": {
                        "citations": [item.model_dump() for item in response.citations],
                        "quotes": [item.model_dump() for item in response.quotes],
                        "claim_support": [item.model_dump() for item in response.claim_support],
                        "claim_audit": [item.model_dump() for item in response.claim_audit],
                    },
                    "final_report_json": {
                        "report_band": response.report_band,
                        "report_relevance_score": response.report_relevance_score,
                        "observations": response.observations,
                        "matched_reports": [item.model_dump() for item in response.matched_reports],
                        "report_outline": response.report_outline,
                        "report_sections": [item.model_dump() for item in response.report_sections],
                        "claim_audit": [item.model_dump() for item in response.claim_audit],
                        "grounding_warnings": response.grounding_warnings,
                        "grounding_stats": response.grounding_stats.model_dump(),
                        "task_diagnostics": [item.model_dump() for item in response.task_diagnostics],
                    },
                },
                report_markdown=response.report_markdown_public,
            )
        except Exception:
            logging.exception(
                "Failed to write v5 run artifacts for run_id=%s correlation_id=%s",
                run_id,
                response.correlation_id,
            )

        if run_id is not None:
            try:
                learning_manager = LearningMemoryManager(orchestrator.config.memory_root)
                applied = learning_manager.apply_run_learning(
                    run_id=run_id,
                    query=req.query,
                    report_band=response.report_band,
                    report_relevance_score=response.report_relevance_score,
                )
                final_learning_updates = {
                    **initial_learning_updates,
                    "new_candidates": applied.new_candidates,
                    "promoted_rules": applied.promoted_rules,
                }

                run_row = ResearchAgentV5Run.query.get(run_id)
                if run_row is not None:
                    run_row.run_memory_paths_payload = _to_json_safe(final_memory_paths)
                    run_row.memory_root_path = final_memory_paths.get("memory_root")
                    run_row.learning_updates_payload = _to_json_safe(final_learning_updates)
                    for rule_id in applied.new_candidates:
                        db.session.add(
                            ResearchAgentV5LearningUpdate(
                                run_id=run_id,
                                update_type="new_candidate",
                                rule_id=rule_id,
                                payload={"rule_id": rule_id},
                            )
                        )
                    for rule_id in applied.promoted_rules:
                        db.session.add(
                            ResearchAgentV5LearningUpdate(
                                run_id=run_id,
                                update_type="promoted_rule",
                                rule_id=rule_id,
                                payload={"rule_id": rule_id},
                            )
                        )
                    db.session.commit()
            except Exception:
                db.session.rollback()
                logging.exception("Failed to finalize v5 learning updates for run_id=%s", run_id)

        body = {
            "run_id": run_id,
            "correlation_id": response.correlation_id,
            "report_markdown": response.report_markdown,
            "report_markdown_public": response.report_markdown_public,
            "report_appendix_markdown": response.report_appendix_markdown if req.include_appendix else "",
            "subquestion_results": response.subquestion_results,
            "question_results": question_results_payload,
            "report_band": response.report_band,
            "report_relevance_score": response.report_relevance_score,
            "observations": response.observations,
            "matched_reports": [item.model_dump() for item in response.matched_reports],
            "run_memory_paths": final_memory_paths,
            "learning_updates": final_learning_updates,
            "overall_confidence": response.overall_confidence,
            "limitations": response.limitations,
            "citations": [item.model_dump() for item in response.citations],
            "quotes": [item.model_dump() for item in response.quotes],
            "claim_support": [item.model_dump() for item in response.claim_support],
            "report_outline": response.report_outline,
            "report_sections": [item.model_dump() for item in response.report_sections],
            "claim_audit": [item.model_dump() for item in response.claim_audit],
            "grounding_warnings": response.grounding_warnings,
            "grounding_stats": response.grounding_stats.model_dump(),
            "task_diagnostics": [item.model_dump() for item in response.task_diagnostics],
            "trace_summary": {
                **response.trace_summary,
                "budget_limit_usd": orchestrator.config.budget_limit_usd,
                "budget_spent_estimated_usd": budget_spent_estimated_usd,
                "budget_stop_reason": budget_stop_reason,
                "plan_intent": plan.intent,
            },
        }
        if req.debug:
            body["debug"] = {
                "plan": plan.model_dump(),
                "events": [item.model_dump() for item in events],
                "attempts": attempts_payload,
                "task_diagnostics": [item.model_dump() for item in response.task_diagnostics],
            }

        status_code = 200 if run_status == "completed" else 206
        return jsonify(to_json_safe(body)), status_code
    except Exception as exc:
        logging.exception("Research Agent v5 request failed")
        latency_ms = int((time.perf_counter() - started) * 1000)
        fallback_correlation = str(uuid.uuid4())
        orchestrator = _get_research_v5_orchestrator()
        run_id = _persist_research_agent_v5_run(
            correlation_id=fallback_correlation,
            request_payload=(req.model_dump() if req else payload),
            report_markdown="# Executive Summary\n\nResearch Agent v5 failed before report generation.",
            report_markdown_public="# Executive Summary\n\nResearch Agent v5 failed before report generation.",
            report_appendix_markdown="## Methods and Verification Notes\n\nRun failed before report generation.",
            report_band="none",
            report_relevance_score=0.0,
            observations=[],
            matched_reports=[],
            citations=[],
            quotes=[],
            claim_support=[],
            report_outline=[],
            report_sections=[],
            claim_audit=[],
            grounding_warnings=[],
            question_results=[],
            attempts=[],
            events=[],
            learning_updates={"applied_rules": [], "new_candidates": [], "promoted_rules": []},
            run_memory_paths={"manifest": "", "final_report_md": "", "final_report_json": "", "memory_root": ""},
            overall_confidence=0.0,
            limitations=[str(exc)],
            budget_limit_usd=orchestrator.config.budget_limit_usd,
            budget_estimated_usd=0.0,
            budget_stop_reason=None,
            latency_ms=latency_ms,
            status="failed",
            error_message=str(exc),
        )
        return jsonify({"error": str(exc), "run_id": run_id}), 500


@report_bp.route('/api/research/v6/ask', methods=['POST'])
def research_v6_ask():
    """Research Agent v6 endpoint."""
    started = time.perf_counter()
    payload = {}
    try:
        payload = request.get_json(silent=True) or {}
        body, status_code = handle_research_v6_request(
            payload=payload,
            db_session=db.session,
            orchestrator=_get_research_v6_orchestrator(),
        )
        return jsonify(_to_json_safe(body)), status_code
    except Exception as exc:
        logging.exception("Research Agent v6 request failed")
        latency_ms = int((time.perf_counter() - started) * 1000)
        return jsonify({"error": str(exc), "latency_ms": latency_ms, "request_payload": payload}), 500


@report_bp.route('/report/<int:report_id>/edit', methods=['GET', 'POST'])
def report_edit(report_id):
    """Page for editing a report"""
    report = Report.query.get_or_404(report_id)

    if request.method == 'POST':
        try:
            # Get updated data from form
            updated_data = request.form.get('report_data')
            if not updated_data:
                raise ValueError("No report data provided")

            # Parse JSON data
            updated_data = json.loads(updated_data)

            # Update report in database
            update_report_in_db(report.id, updated_data)

            flash('Report updated successfully!', 'success')
            return redirect(
                url_for('report.report_detail', report_id=report.id))

        except Exception as e:
            flash(f'Error updating report: {str(e)}', 'danger')
            logging.error(f"Error updating report {report_id}: {str(e)}")
            return redirect(request.url)

    # GET request - prepare data for editing
    # Convert report to the expected format for the review template
    report_data = {
        "report_title":
        report.report_title,
        "state":
        report.state,
        "audit_organization":
        report.audit_organization,
        "publication_year":
        report.publication_year,
        "publication_month":
        report.publication_month,
        "publication_day":
        report.publication_day,
        "overall_conclusion":
        report.overall_conclusion,
        "llm_insight":
        report.llm_insight,
        "potential_objective_summary":
        report.potential_objective_summary,
        "original_report_source_url":
        report.original_report_source_url,
        "audit_scope":
        report.audit_scope,
        "findings": [f.finding_text for f in report.findings],
        "recommendations": [r.recommendation_text for r in report.recommendations],
        "objectives": [o.objective_text for o in report.objectives],
        # Include both keys for template compatibility during transition.
        "keywords": [k.keyword_text for k in report.keywords],
        "extracted_keywords": [k.keyword_text for k in report.keywords]
    }

    # Get AI processing log if exists
    ai_log = AIProcessingLog.query.filter_by(report_id=report.id).first()

    # Prepare file metadata
    file_metadata = {
        "filename": report.original_filename,
        "file_size": report.file_size_bytes,
        "file_hash": report.file_hash
    }

    return render_template('review.html',
                           report_data=report_data,
                           ai_log=ai_log,
                           file_metadata=file_metadata,
                           report_id=report_id,
                           is_edit=True)


@report_bp.route('/report/<int:report_id>/toggle_featured', methods=['POST'])
def toggle_featured(report_id):
    """Toggle featured status of a report"""
    try:
        report = Report.query.get_or_404(report_id)
        report.featured = not report.featured
        db.session.commit()

        status = "featured" if report.featured else "unfeatured"
        flash(f'Report {status} successfully!', 'success')

        return jsonify({'success': True, 'featured': report.featured})

    except Exception as e:
        db.session.rollback()
        logging.error(
            f"Error toggling featured status for report {report_id}: {str(e)}")
        return jsonify({'success': False, 'error': str(e)}), 500


@report_bp.route('/report/<int:report_id>/hide', methods=['POST'])
def hide_report(report_id):
    """Exclude a report from all analysis/visuals (soft delete)."""
    try:
        report = Report.query.get_or_404(report_id)
        payload = request.get_json(silent=True) or {}
        report.hidden = True
        report.lifecycle_status = LIFECYCLE_EXCLUDED
        report.exclusion_reason = (
            payload.get('reason')
            or request.form.get('reason')
            or request.args.get('reason')
            or "User excluded from analysis"
        ).strip()
        report.exclusion_note = (
            payload.get('note')
            or request.form.get('note')
            or request.args.get('note')
            or ""
        ).strip() or None
        report.excluded_by = (
            payload.get('excluded_by')
            or request.form.get('excluded_by')
            or "admin"
        ).strip()
        report.excluded_at = datetime.utcnow()
        db.session.commit()

        flash('Report excluded from analysis successfully.', 'success')

        # Return JSON for AJAX requests
        if request.headers.get('X-Requested-With') == 'XMLHttpRequest':
            return jsonify({
                'success': True,
                'hidden': True,
                'lifecycle_status': report.lifecycle_status,
                'message': 'Report excluded from analysis successfully.'
            })

        # Otherwise redirect back
        return redirect(request.referrer or url_for('report.reports'))

    except Exception as e:
        db.session.rollback()
        logging.error(f"Error hiding report {report_id}: {str(e)}")

        if request.headers.get('X-Requested-With') == 'XMLHttpRequest':
            return jsonify({'success': False, 'error': str(e)}), 500

        flash(f'Error hiding report: {str(e)}', 'danger')
        return redirect(request.referrer or url_for('report.reports'))


@report_bp.route('/report/<int:report_id>/unhide', methods=['POST'])
def unhide_report(report_id):
    """Restore a previously excluded report."""
    try:
        report = Report.query.get_or_404(report_id)
        report.hidden = False
        report.lifecycle_status = LIFECYCLE_ACTIVE if report.status == 'ready' else LIFECYCLE_QUARANTINED
        report.exclusion_reason = None
        report.exclusion_note = None
        report.excluded_by = None
        report.excluded_at = None
        db.session.commit()

        flash('Report restored successfully.', 'success')

        # Return JSON for AJAX requests
        if request.headers.get('X-Requested-With') == 'XMLHttpRequest':
            return jsonify({
                'success': True,
                'hidden': False,
                'lifecycle_status': report.lifecycle_status,
                'message': 'Report restored successfully.'
            })

        # Otherwise redirect back
        return redirect(request.referrer or url_for('report.reports'))

    except Exception as e:
        db.session.rollback()
        logging.error(f"Error unhiding report {report_id}: {str(e)}")

        if request.headers.get('X-Requested-With') == 'XMLHttpRequest':
            return jsonify({'success': False, 'error': str(e)}), 500

        flash(f'Error restoring report: {str(e)}', 'danger')
        return redirect(request.referrer or url_for('report.reports'))


@report_bp.route('/reports/<int:report_id>/chunks')
def view_chunks(report_id):
    """View all chunks for a report in document order"""
    from ingest.chunker import count_tokens
    
    report = Report.query.get_or_404(report_id)
    
    page = request.args.get('page', 1, type=int)
    per_page = 50
    
    if not report.has_embeddings:
        return render_template('view_chunks.html',
                             report=report,
                             chunks=[],
                             pagination=None,
                             total_chunks=0,
                             has_embeddings=False)
    
    stmt = (
        select(Chunk, Block)
        .outerjoin(Block, Chunk.block_id == Block.block_id)
        .where(Chunk.report_pk == report_id)
        .order_by(
            Chunk.page.asc().nullslast(),
            Block.block_index.asc().nullslast(),
            Chunk.chunk_id.asc()
        )
    )
    
    total_chunks = db.session.execute(
        select(func.count()).select_from(Chunk).where(Chunk.report_pk == report_id)
    ).scalar()
    
    pagination = db.paginate(stmt, page=page, per_page=per_page, error_out=False)
    
    chunk_data = []
    for idx, row in enumerate(pagination.items):
        # Handle both tuple and Row object formats from db.paginate
        if hasattr(row, '__iter__') and not isinstance(row, Chunk):
            chunk, block = row[0], row[1]
        else:
            chunk = row
            block = None
        
        chunk_info = {
            'index': (page - 1) * per_page + idx + 1,
            'chunk_id': chunk.chunk_id,
            'text': chunk.text,
            'page': chunk.page,
            'is_table': chunk.is_table,
            'block_type': block.block_type if block else 'unknown',
            'block_index': block.block_index if block else None,
            'token_count': count_tokens(chunk.text) if chunk.text else 0,
            'char_count': len(chunk.text) if chunk.text else 0,
            'embedding_model': chunk.embedding_model,
            'has_embedding': chunk.embedding is not None
        }
        chunk_data.append(chunk_info)
    
    embedding_model = chunk_data[0]['embedding_model'] if chunk_data else None
    
    return render_template('view_chunks.html',
                         report=report,
                         chunks=chunk_data,
                         pagination=pagination,
                         total_chunks=total_chunks,
                         has_embeddings=True,
                         embedding_model=embedding_model)
