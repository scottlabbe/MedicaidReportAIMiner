# services/queue_processor.py
import io
import logging
from datetime import datetime

import requests

from models import ScrapingQueue, DuplicateCheck
from app import db, app

logger = logging.getLogger(__name__)


class QueueProcessor:
    """Processes queue items using the unified ingestion pipeline."""

    def __init__(self):
        pass

    def process_queue(self):
        """Process all pending items in queue using the ingestion service."""
        with app.app_context():
            while True:
                item = self._get_next_item()
                if not item:
                    break

                self._process_item_with_ingestion(item)

    def _get_next_item(self):
        """Get next pending item from queue."""
        return db.session.query(ScrapingQueue).filter_by(
            status='pending'
        ).filter(
            ScrapingQueue.retry_count < 3  # Max 3 attempts
        ).order_by(
            ScrapingQueue.created_at
        ).first()

    def _load_upload_content(self, item) -> bytes:
        """Load PDF bytes for a manually uploaded queue item."""
        metadata = item.document_metadata or {}

        staged_path = metadata.get('file_path')
        if staged_path:
            from utils.pdf_storage import load_bytes_from_path
            content = load_bytes_from_path(staged_path)
            if content is not None:
                return content
            raise ValueError(f"Staged upload file missing: {staged_path}")

        # Older queue items stored the PDF hex-encoded in metadata.
        file_content_hex = metadata.get('file_content')
        if file_content_hex:
            return bytes.fromhex(file_content_hex)

        raise ValueError("No file content found in uploaded item metadata")

    def _process_item_with_ingestion(self, item):
        """Process a queue item using the unified IngestionService."""
        try:
            from services.ingestion_service import get_ingestion_service

            is_upload = item.source_domain == "manual_upload"

            item.status = 'processing'
            db.session.commit()

            if is_upload:
                pdf_content = self._load_upload_content(item)
                filename = (item.document_metadata or {}).get(
                    'original_filename', item.title + '.pdf')
                source_url = f"Manual Upload: {filename}"
            else:
                item.status = 'downloading'
                db.session.commit()

                response = requests.get(item.url, timeout=60)
                response.raise_for_status()
                pdf_content = response.content
                filename = item.title + '.pdf'
                source_url = item.url

            metadata = item.document_metadata or {}
            run_summary = metadata.get('run_summary', True)
            run_embeddings = metadata.get('run_embeddings', True)
            ai_provider = metadata.get('ai_provider', 'openai')
            ai_model = metadata.get('ai_model')

            ingestion_service = get_ingestion_service()

            pdf_file = io.BytesIO(pdf_content)

            result = ingestion_service.ingest_pdf(
                file_obj=pdf_file,
                filename=filename,
                source_url=source_url,
                run_summary=run_summary,
                run_embeddings=run_embeddings,
                ai_provider=ai_provider,
                ai_model=ai_model,
                allow_missing_only=True
            )

            if result.success:
                if result.was_duplicate and not result.summary_completed and not result.embeddings_completed:
                    item.status = 'duplicate'
                    item.report_id = result.report_id

                    dup_check = DuplicateCheck(
                        queue_item_id=item.id,
                        existing_report_id=result.report_id
                    )
                    db.session.add(dup_check)
                else:
                    item.status = 'completed'
                    item.report_id = result.report_id

                logger.info(f"Successfully processed queue item {item.id}: report_id={result.report_id}, action={result.action_taken.value}")
            else:
                item.status = 'failed'
                item.error_message = result.error_message
                logger.error(f"Failed to process queue item {item.id}: {result.error_message}")

        except Exception as e:
            logger.error(f"Error processing queue item {item.id}: {e}")
            item.status = 'failed'
            item.error_message = str(e)
            item.retry_count = (item.retry_count or 0) + 1

            if item.retry_count < 3:
                item.status = 'pending'

        finally:
            item.completed_at = datetime.utcnow()
            db.session.commit()
