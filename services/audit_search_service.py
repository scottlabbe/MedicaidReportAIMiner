# services/audit_search_service.py
import logging
import threading
from datetime import datetime
from scraper.search import MedicaidAuditSearcher
from scraper.classifier import MedicaidAuditClassifier
from models import Report, ScrapingQueue, SearchHistory
from app import db

logger = logging.getLogger(__name__)


class AuditSearchService:
    """Service for searching and managing audit report discovery."""
    
    def __init__(self, app=None):
        """Initialize the service. App parameter is optional for Flask context."""
        self.app = app
        self.searcher = MedicaidAuditSearcher()
        self.classifier = MedicaidAuditClassifier()
    
    def get_classifier_status(self):
        """Get the current status of the classifier service.

        Returns the shape the audit-search page expects:
        {success, status: {available, provider, provider_name, model}}
        """
        try:
            available = self.classifier.classifier.is_available()
            provider = self.classifier.provider
            provider_names = {'openai': 'OpenAI', 'gemini': 'Google Gemini'}
            return {
                'success': True,
                'status': {
                    'available': available,
                    'provider': provider,
                    'provider_name': provider_names.get(provider, provider),
                    'model': self.classifier.model,
                }
            }
        except Exception as e:
            logger.error(f"Error getting classifier status: {e}")
            return {
                'success': False,
                'error': str(e),
                'status': {'available': False, 'provider': None}
            }
    
    def search(self, query, state=None, start_date=None, num_results=10):
        """
        Execute a search for audit reports.
        
        Args:
            query: Search query string
            state: Optional state filter
            start_date: Optional start date filter
            num_results: Maximum number of results
            
        Returns:
            Dict with search results and metadata
        """
        try:
            results = self.searcher.search_by_query(
                query=query,
                state=state,
                start_date=start_date,
                max_results=num_results
            )
            
            classified_results = self.classifier.classify_batch(results)
            
            for result in classified_results:
                result['is_duplicate'] = self._check_duplicate(result.get('url', ''))
                if result['is_duplicate']:
                    result['duplicate_report'] = self._get_duplicate_info(result['url'])
            
            self._save_search_history(len(classified_results), query=query)
            
            return {
                'success': True,
                'results': classified_results,
                'count': len(classified_results),
                'query': query
            }
            
        except Exception as e:
            from scraper.search import mask_api_key
            safe_error = mask_api_key(e)
            logger.error(f"Search error: {safe_error}")
            return {
                'success': False,
                'error': safe_error,
                'results': [],
                'count': 0
            }
        
    def search_and_classify(self, days_back=30):
        """Execute search with AI classification."""
        # Search
        results = self.searcher.search(days_back=days_back, max_results=50)
        
        # Classify
        classified_results = self.classifier.classify_batch(results)
        
        # Check for duplicates
        for result in classified_results:
            result['is_duplicate'] = self._check_duplicate(result['url'])
            if result['is_duplicate']:
                result['duplicate_report'] = self._get_duplicate_info(result['url'])
        
        # Save search history
        self._save_search_history(len(classified_results), days_back)
        
        return classified_results
    

    
    def _check_duplicate(self, url):
        """Check if URL exists in reports or queue."""
        # Check main reports table (including hidden reports)
        existing_report = db.session.query(Report).filter_by(
            original_report_source_url=url
        ).first()
        
        if existing_report:
            return True
            
        # Check queue
        in_queue = db.session.query(ScrapingQueue).filter_by(
            url=url
        ).filter(
            ScrapingQueue.status.in_(['pending_review', 'pending', 'downloading', 'processing'])
        ).first()
        
        return in_queue is not None
    
    def _get_duplicate_info(self, url):
        """Get information about existing duplicate."""
        existing_report = db.session.query(Report).filter_by(
            original_report_source_url=url
        ).first()
        
        if existing_report:
            return {
                'id': existing_report.id,
                'title': existing_report.report_title,
                'year': existing_report.publication_year,
                'month': existing_report.publication_month,
                'hidden': existing_report.hidden,
                'status': existing_report.lifecycle_status or ('hidden' if existing_report.hidden else 'visible')
            }
        return None
    
    def add_to_queue(self, items, user_overrides=None):
        """Add items to processing queue."""
        user_overrides = user_overrides or {}
        added_count = 0
        
        for item in items:
            # Skip if already in queue or processed
            if self._check_duplicate(item['url']):
                continue
                
            # Apply user override if provided
            if item['url'] in user_overrides:
                item['ai_classification']['is_medicaid_audit'] = user_overrides[item['url']]
                item['user_override'] = True
            
            queue_item = ScrapingQueue(  # type: ignore[call-arg]
                url=item['url'],
                title=item['title'],
                source_domain=item['source'],
                document_metadata=item.get('metadata', {}),
                ai_classification=item.get('ai_classification', {}),
                user_override=item.get('user_override', False)
            )
            
            db.session.add(queue_item)
            added_count += 1
        
        db.session.commit()
        
        # Note: Items are now added to 'pending_review' status
        # Background processing will start only after user approval
            
        return added_count
    
    def get_pending_review_items(self):
        """Get all items pending review (includes manual uploads in pending status)."""
        return db.session.query(ScrapingQueue).filter(
            ScrapingQueue.status.in_(['pending_review', 'pending'])
        ).order_by(ScrapingQueue.created_at.desc()).all()
    
    def approve_for_processing(self, item_ids, ai_provider="openai", ai_model=None,
                               run_summary=True, run_embeddings=True):
        """Approve selected items for AI processing with provider/model and pipeline choices."""
        approved_count = 0

        for item_id in item_ids:
            item = db.session.query(ScrapingQueue).filter_by(
                id=item_id
            ).filter(
                ScrapingQueue.status.in_(['pending_review', 'pending'])
            ).first()

            if item:
                item.status = 'pending'
                item.user_override = True
                # Store processing preferences in metadata (MutableDict, so
                # in-place updates are tracked and persisted).
                if not item.document_metadata:
                    item.document_metadata = {}
                item.document_metadata['ai_provider'] = ai_provider
                item.document_metadata['ai_model'] = ai_model
                item.document_metadata['run_summary'] = run_summary
                item.document_metadata['run_embeddings'] = run_embeddings
                approved_count += 1

        db.session.commit()

        # Start background processing for approved items
        if approved_count > 0:
            self._start_background_processing()

        return approved_count

    def retry_failed_items(self, item_ids):
        """Reset failed queue items to pending and restart processing."""
        retried_count = 0

        for item_id in item_ids:
            item = db.session.query(ScrapingQueue).filter_by(
                id=item_id, status='failed'
            ).first()

            if item:
                item.status = 'pending'
                item.retry_count = 0
                item.error_message = None
                item.completed_at = None
                retried_count += 1

        db.session.commit()

        if retried_count > 0:
            self._start_background_processing()

        return retried_count
    
    def skip_items(self, item_ids):
        """Skip selected items (mark as skipped)."""
        skipped_count = 0
        
        for item_id in item_ids:
            item = db.session.query(ScrapingQueue).filter_by(
                id=item_id
            ).filter(
                ScrapingQueue.status.in_(['pending_review', 'pending'])
            ).first()
            
            if item:
                item.status = 'skipped'
                item.completed_at = datetime.utcnow()
                skipped_count += 1
        
        db.session.commit()
        return skipped_count

    def _start_background_processing(self):
        """Start processing queue in background thread."""
        from services.queue_processor import QueueProcessor
        processor = QueueProcessor()
        thread = threading.Thread(target=processor.process_queue)
        thread.daemon = True
        thread.start()
    
    def _save_search_history(self, results_count, days_back=None, query=None):
        """Save search to history."""
        search_params = {}
        if days_back is not None:
            search_params['days_back'] = days_back
        if query is not None:
            search_params['query'] = query
            
        history = SearchHistory(
            search_params=search_params,
            results_count=results_count
        )
        db.session.add(history)
        db.session.commit()
    
