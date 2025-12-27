"""RAG routes blueprint for vector search and RAG functionality."""
import io
import logging
from flask import Blueprint, render_template, request, redirect, url_for, flash, jsonify
from werkzeug.utils import secure_filename
from app import db
from models import (
    Report, Section, Block, Chunk, EntityAnchor, RetrievalResult, 
    ChatFeedback, RAGConfig
)
from sqlalchemy import text

rag_bp = Blueprint('rag', __name__)

@rag_bp.route('/rag-batch-upload', methods=['GET', 'POST'])
def rag_batch_upload():
    """Batch upload interface for RAG - uses unified ingestion service"""
    if request.method == 'POST':
        if 'files' not in request.files:
            flash('No files selected', 'danger')
            return redirect(request.url)
        
        files = request.files.getlist('files')
        
        if len(files) > 5:
            flash('Maximum 5 files allowed per batch', 'danger')
            return redirect(request.url)
        
        if len(files) == 0 or files[0].filename == '':
            flash('No files selected', 'danger')
            return redirect(request.url)
        
        run_summary = request.form.get('run_summary', 'false') == 'true'
        
        from services.ingestion_service import get_ingestion_service, IngestionAction
        ingestion_service = get_ingestion_service()
        
        upload_results = []
        
        for file in files:
            if file.filename == '':
                continue
                
            if file.filename and not file.filename.lower().endswith('.pdf'):
                upload_results.append({
                    'filename': file.filename,
                    'status': 'error',
                    'message': 'Only PDF files are allowed'
                })
                continue
                
            try:
                result = ingestion_service.ingest_pdf(
                    file_obj=file,
                    filename=file.filename or "unknown.pdf",
                    run_summary=run_summary,
                    run_embeddings=True
                )
                
                if result.success:
                    if result.action_taken == IngestionAction.SKIP_DUPLICATE:
                        upload_results.append({
                            'filename': file.filename,
                            'status': 'duplicate',
                            'message': f'Report already has embeddings (ID: {result.report_id})',
                            'report_id': result.report_id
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
                            'report_id': result.report_id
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
            flash(f'{duplicate_count} file{"s" if duplicate_count != 1 else ""} already had embeddings', 'info')
        if error_count > 0:
            flash(f'{error_count} file{"s" if error_count != 1 else ""} had errors', 'warning')
        
        return redirect(url_for('rag.rag_test'))
    
    return render_template('rag_batch_upload.html')

@rag_bp.route('/rag-test')
def rag_test():
    """RAG testing interface"""
    # Get statistics
    total_reports_with_chunks = db.session.query(Chunk.report_pk).distinct().count()
    total_chunks = Chunk.query.count()
    total_blocks = Block.query.count()
    
    # Get recent reports that have chunks
    # Use a subquery to get distinct report IDs that have chunks
    reports_with_chunks = db.session.query(Chunk.report_pk).distinct().subquery()
    recent_reports = db.session.query(Report).filter(
        Report.id.in_(db.session.query(reports_with_chunks.c.report_pk))
    ).order_by(Report.id.desc()).limit(5).all()
    
    return render_template('rag_test.html',
                          total_reports=total_reports_with_chunks,
                          total_chunks=total_chunks,
                          total_blocks=total_blocks,
                          recent_reports=recent_reports)

@rag_bp.route('/api/rag/search', methods=['POST'])
def rag_search():
    """Basic RAG search endpoint for testing (with SQL injection fix)"""
    try:
        data = request.get_json()
        query = data.get('query', '')
        limit = data.get('limit', 10)
        
        if not query:
            return jsonify({'error': 'Query is required'}), 400
        
        # Import search module
        from ingest.embedder import get_embedding
        
        # Generate query embedding
        print(f"[RAG SEARCH] Generating embedding for query: {query[:50]}...")
        query_embedding = get_embedding(query)
        print(f"[RAG SEARCH] Query embedding generated successfully")
        
        # Perform vector search using pgvector
        # Format embedding as PostgreSQL array string
        query_vec_str = '[' + ','.join(str(x) for x in query_embedding) + ']'
        
        # Use parameterized query to prevent SQL injection
        sql_query = """
            SELECT 
                c.chunk_id,
                c.text,
                c.page,
                r.report_title,
                r.id as report_id,
                1 - (c.embedding <=> CAST(:query_vec AS vector)) as similarity
            FROM chunks c
            JOIN reports r ON c.report_pk = r.id
            WHERE c.embedding IS NOT NULL
            ORDER BY c.embedding <=> CAST(:query_vec AS vector)
            LIMIT :limit
        """
        
        # Execute with proper parameter binding to prevent SQL injection
        results = db.session.execute(
            text(sql_query), 
            {'query_vec': query_vec_str, 'limit': int(limit)}
        ).fetchall()
        print(f"[RAG SEARCH] Found {len(results)} matching chunks")
        
        # Format results
        search_results = []
        for row in results:
            search_results.append({
                'chunk_id': row[0],
                'text': row[1],
                'page': row[2],
                'report_title': row[3],
                'report_id': row[4],
                'similarity': float(row[5]) if row[5] else 0.0
            })
        
        return jsonify({
            'query': query,
            'results': search_results,
            'count': len(search_results)
        })
        
    except Exception as e:
        logging.error(f"RAG search error: {str(e)}")
        return jsonify({'error': str(e)}), 500