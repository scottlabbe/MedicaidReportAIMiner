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
        logging.error(f"Error executing audit search: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500

@scraping_bp.route('/api/queue/add', methods=['POST'])
def add_to_scraping_queue():
    """Add items to the scraping queue"""
    try:
        data = request.get_json() if request.get_json() else {}
        items_to_add = data.get('items', [])
        
        if not items_to_add:
            return jsonify({'error': 'No items to add'}), 400
        
        service = AuditSearchService(current_app)
        result = service.add_to_queue(items_to_add)
        
        return jsonify(result)
        
    except Exception as e:
        logging.error(f"Error adding items to queue: {e}")
        return jsonify({'error': str(e)}), 500

@scraping_bp.route('/queue-review')
def queue_review():
    """Page for reviewing items in the scraping queue"""
    # Get queue items that need review
    queue_items = ScrapingQueue.query.filter_by(status='pending_review').order_by(
        ScrapingQueue.created_at.desc()
    ).all()
    
    return render_template('queue_review.html', queue_items=queue_items)

@scraping_bp.route('/api/queue/approve', methods=['POST'])
def approve_queue_items():
    """Approve queue items for processing with new ingestion pipeline"""
    try:
        data = request.get_json() if request.get_json() else {}
        item_ids = data.get('item_ids', [])
        run_summary = data.get('run_summary', True)
        run_embeddings = data.get('run_embeddings', True)
        ai_provider = data.get('ai_provider', 'openai')
        
        if not item_ids:
            return jsonify({'error': 'No items to approve'}), 400
        
        updated_count = ScrapingQueue.query.filter(
            ScrapingQueue.id.in_(item_ids)
        ).update(
            {'status': 'pending', 'user_override': True},
            synchronize_session=False
        )
        
        for item_id in item_ids:
            item = ScrapingQueue.query.get(item_id)
            if item and item.document_metadata:
                item.document_metadata['ai_provider'] = ai_provider
                item.document_metadata['run_summary'] = run_summary
                item.document_metadata['run_embeddings'] = run_embeddings
            elif item:
                item.document_metadata = {
                    'ai_provider': ai_provider,
                    'run_summary': run_summary,
                    'run_embeddings': run_embeddings
                }
        
        db.session.commit()
        
        service = AuditSearchService()
        service._start_background_processing()
        
        return jsonify({
            'success': True,
            'message': f'Approved {updated_count} items for processing'
        })
        
    except Exception as e:
        db.session.rollback()
        logging.error(f"Error approving queue items: {e}")
        return jsonify({'error': str(e)}), 500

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
            'status_summary': status_dict,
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
    """Check if URL has been seen before and mark it"""
    try:
        # Check existing duplicate records
        existing = DuplicateCheck.query.filter_by(url=url).first()
        
        if existing:
            # URL has been seen before
            existing.check_count += 1
            db.session.commit()
            
            return jsonify({
                'is_duplicate': True,
                'check_count': existing.check_count,
                'first_seen': existing.first_seen.isoformat() if existing.first_seen else None,
                'last_seen': existing.last_seen.isoformat() if existing.last_seen else None
            })
        else:
            # New URL - record it
            new_check = DuplicateCheck(url=url)
            db.session.add(new_check)
            db.session.commit()
            
            return jsonify({
                'is_duplicate': False,
                'check_count': 1,
                'first_seen': new_check.first_seen.isoformat() if new_check.first_seen else None
            })
            
    except Exception as e:
        logging.error(f"Error checking duplicate for URL: {url} - {e}")
        return jsonify({'error': str(e)}), 500