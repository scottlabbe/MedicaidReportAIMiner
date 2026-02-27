"""Report routes blueprint for report management."""
import os
import io
import json
import hashlib
import logging
from flask import Blueprint, render_template, request, redirect, url_for, flash, jsonify, current_app
from werkzeug.utils import secure_filename
from app import db
from models import (Report, Finding, Recommendation, Objective, Keyword,
                    AIProcessingLog, KeywordMapping,
                    report_keywords_association, ScrapingQueue, Chunk, Block)
from utils.pdf_utils import (extract_text_from_pdf_memory,
                             extract_keywords_from_pdf_metadata_memory,
                             process_keywords, process_uploaded_file_memory)
from utils.ai_extraction import extract_data_with_openai
from utils.db_utils import check_duplicate_report, update_report_in_db
from sqlalchemy import asc, desc, func, or_, select

report_bp = Blueprint('report', __name__)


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
        query = query.filter(Report.hidden == False)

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
    total_reports = Report.query.count()
    hidden_count = Report.query.filter(Report.hidden == True).count()
    featured_count = Report.query.filter(Report.featured == True).count()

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
    """Hide a report (soft delete)"""
    try:
        report = Report.query.get_or_404(report_id)
        report.hidden = True
        db.session.commit()

        flash(f'Report hidden successfully!', 'success')

        # Return JSON for AJAX requests
        if request.headers.get('X-Requested-With') == 'XMLHttpRequest':
            return jsonify({'success': True, 'hidden': True})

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
    """Unhide a report (restore from soft delete)"""
    try:
        report = Report.query.get_or_404(report_id)
        report.hidden = False
        db.session.commit()

        flash(f'Report restored successfully!', 'success')

        # Return JSON for AJAX requests
        if request.headers.get('X-Requested-With') == 'XMLHttpRequest':
            return jsonify({'success': True, 'hidden': False})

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
