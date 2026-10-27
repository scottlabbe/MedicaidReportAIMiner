"""Scraping routes blueprint for audit search and queue management."""
import logging
from flask import Blueprint, render_template, request, jsonify, current_app
from app import db
from models import ScrapingQueue, SearchHistory, DuplicateCheck
from services.audit_search_service import AuditSearchService
from sqlalchemy import func

scraping_bp = Blueprint('scraping', __name__)

@scraping_bp.route('/audit-search')
def audit_search_page():
    """Page for searching and scraping audit reports"""
    return render_template('audit_search.html')

@scraping_bp.route('/api/classifier/status', methods=['GET'])
def api_classifier_status():
    """Get the status of the classifier service"""
    try:
        service = AuditSearchService(current_app)
        status = service.get_classifier_status()
        return jsonify(status)
    except Exception as e:
        logging.error(f"Error getting classifier status: {e}")
        return jsonify({'error': str(e)}), 500

@scraping_bp.route('/api/audit-search', methods=['POST'])
def execute_audit_search():
    """Execute an audit search - supports both time-based and query-based search"""
    try:
        data = request.get_json() if request.get_json() else {}
        
        service = AuditSearchService(current_app)
        
        query = data.get('query', '').strip() if data.get('query') else None
        days_back = data.get('days_back')
        
        if query:
            results = service.search(
                query=query,
                state=data.get('state'),
                start_date=data.get('start_date'),
                num_results=data.get('num_results', 10)
            )
            return jsonify(results)
        elif days_back:
            results = service.search_and_classify(days_back=int(days_back))
            
            audit_count = sum(1 for r in results if r.get('ai_classification', {}).get('is_medicaid_audit'))
            duplicate_count = sum(1 for r in results if r.get('is_duplicate'))
            error_count = sum(1 for r in results if not r.get('ai_classification', {}).get('success', True))
            
            return jsonify({
                'success': True,
                'results': results,
                'count': len(results),
                'stats': {
                    'total': len(results),
                    'audits': audit_count,
                    'duplicates': duplicate_count,
                    'errors': error_count
                }
            })
        else:
            return jsonify({'error': 'Either query or days_back parameter is required'}), 400
        
    except Exception as e:
        from scraper.search import mask_api_key
        safe_error = mask_api_key(e)
        logging.error(f"Error executing audit search: {safe_error}")
        return jsonify({'success': False, 'error': safe_error}), 500

@scraping_bp.route('/api/queue/add', methods=['POST'])
def add_to_scraping_queue():
    """Add items to the scraping queue"""
    try:
        data = request.get_json() if request.get_json() else {}
        items_to_add = data.get('items', [])
        user_overrides = data.get('overrides', {})

        if not items_to_add:
            return jsonify({'success': False, 'error': 'No items to add'}), 400

        service = AuditSearchService(current_app)
        added_count = service.add_to_queue(items_to_add, user_overrides=user_overrides)

        return jsonify({
            'success': True,
            'added': added_count,
            'message': f'Added {added_count} report{"s" if added_count != 1 else ""} to review queue'
        })

    except Exception as e:
        logging.error(f"Error adding items to queue: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500

@scraping_bp.route('/queue-review')
def queue_review():
    """Page for reviewing items in the scraping queue"""
    # Get queue items that need review
    queue_items = ScrapingQueue.query.filter_by(status='pending_review').order_by(
        ScrapingQueue.created_at.desc()
    ).all()

    # Failed items surfaced so they can be inspected and retried
    failed_items = ScrapingQueue.query.filter_by(status='failed').order_by(
        ScrapingQueue.completed_at.desc().nullslast()
    ).all()

    return render_template(
        'queue_review.html',
        pending_items=queue_items,
        total_pending=len(queue_items),
        failed_items=failed_items,
    )

@scraping_bp.route('/api/queue/approve', methods=['POST'])
def approve_queue_items():
    """Approve queue items for processing with the unified ingestion pipeline"""
    try:
        data = request.get_json() if request.get_json() else {}
        item_ids = data.get('item_ids', [])
        run_summary = bool(data.get('run_summary', True))
        run_embeddings = bool(data.get('run_embeddings', True))
        ai_provider = data.get('ai_provider', 'openai')
        ai_model = data.get('ai_model')

        if not item_ids:
            return jsonify({'success': False, 'error': 'No items to approve'}), 400
        if not run_summary and not run_embeddings:
            return jsonify({'success': False,
                            'error': 'Enable at least one of summary/embeddings'}), 400

        service = AuditSearchService(current_app)
        approved_count = service.approve_for_processing(
            item_ids,
            ai_provider=ai_provider,
            ai_model=ai_model,
            run_summary=run_summary,
            run_embeddings=run_embeddings,
        )

        return jsonify({
            'success': True,
            'message': f'Approved {approved_count} items for processing'
        })

    except Exception as e:
        db.session.rollback()
        logging.error(f"Error approving queue items: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500


@scraping_bp.route('/api/queue/retry', methods=['POST'])
def retry_queue_items():
    """Retry failed queue items"""
    try:
        data = request.get_json() if request.get_json() else {}
        item_ids = data.get('item_ids', [])

        if not item_ids:
            return jsonify({'success': False, 'error': 'No items to retry'}), 400

        service = AuditSearchService(current_app)
        retried_count = service.retry_failed_items(item_ids)

        return jsonify({
            'success': True,
            'message': f'Retrying {retried_count} item{"s" if retried_count != 1 else ""}'
        })

    except Exception as e:
        db.session.rollback()
        logging.error(f"Error retrying queue items: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500

@scraping_bp.route('/api/queue/skip', methods=['POST'])
def skip_queue_items():
    """Skip queue items (mark as not relevant)"""
    try:
        data = request.get_json() if request.get_json() else {}
        item_ids = data.get('item_ids', [])
        
        if not item_ids:
            return jsonify({'error': 'No items to skip'}), 400
        
        # Update status of selected items
        updated_count = ScrapingQueue.query.filter(
            ScrapingQueue.id.in_(item_ids)
        ).update(
            {'status': 'skipped', 'user_override': True},
            synchronize_session=False
        )
        
        db.session.commit()
        
        return jsonify({
            'success': True,
            'message': f'Skipped {updated_count} items'
        })
        
    except Exception as e:
        db.session.rollback()
        logging.error(f"Error skipping queue items: {e}")
        return jsonify({'error': str(e)}), 500

@scraping_bp.route('/api/queue/status')
def scraping_queue_status():
    """Get status summary of the scraping queue"""
    try:
        # Get counts by status
        status_counts = db.session.query(
            ScrapingQueue.status, 
            func.count(ScrapingQueue.id)
        ).group_by(
            ScrapingQueue.status
        ).all()
        
        # Convert to dict
        status_dict = {status: count for status, count in status_counts}
        
        # Get recent items
        recent_items = ScrapingQueue.query.order_by(
            ScrapingQueue.created_at.desc()
        ).limit(10).all()
        
        return jsonify({
            'success': True,
            'stats': status_dict,
            'total_items': sum(status_dict.values()),
            'recent_items': [
                {
                    'id': item.id,
                    'url': item.url,
                    'title': item.title,
                    'status': item.status,
                    'created_at': item.created_at.isoformat() if item.created_at else None
                }
                for item in recent_items
            ]
        })
        
    except Exception as e:
        logging.error(f"Error getting queue status: {e}")
        return jsonify({'error': str(e)}), 500

@scraping_bp.route('/api/duplicates/<path:url>')
def check_audit_duplicates(url):
    """Check if URL already exists in reports or the scraping queue"""
    try:
        from models import Report

        # Check if URL exists as a report source URL
        existing_report = Report.query.filter_by(
            original_report_source_url=url
        ).first()

        if existing_report:
            return jsonify({
                'is_duplicate': True,
                'source': 'report',
                'report_id': existing_report.id,
                'report_title': existing_report.report_title,
            })

        # Check if URL is already in the scraping queue
        existing_queue = ScrapingQueue.query.filter_by(url=url).first()

        if existing_queue:
            return jsonify({
                'is_duplicate': True,
                'source': 'queue',
                'queue_id': existing_queue.id,
                'status': existing_queue.status,
            })

        return jsonify({'is_duplicate': False})

    except Exception as e:
        logging.error(f"Error checking duplicate for URL: {url} - {e}")
        return jsonify({'error': str(e)}), 500