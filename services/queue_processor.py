# services/queue_processor.py
import io
import logging
from datetime import datetime

import requests

from models import ScrapingQueue, DuplicateCheck
from app import db, app
from utils.download_policy import (
    NonPdfDownloadError,
    extract_pdf_candidate_urls,
    is_pdf_content,
    require_pdf_content,
    should_retry_http_status,
)

logger = logging.getLogger(__name__)

DOWNLOAD_HEADERS = {
    "User-Agent": (
        "MedicaidReportAIMiner/1.0 "
        "(+report ingestion; contact site administrator)"
    )
}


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

    def _load_staged_content(self, item) -> bytes:
        """Load PDF bytes referenced by trusted queue metadata."""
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

    def _download_pdf(self, url: str) -> tuple[bytes, str]:
        """Download a PDF directly or resolve it from a report landing page."""
        response = requests.get(url, timeout=60, headers=DOWNLOAD_HEADERS)
        response.raise_for_status()
        if is_pdf_content(response.content):
            return response.content, response.url

        transient_error = None
        candidates = extract_pdf_candidate_urls(response.text, response.url)
        for candidate_url in candidates:
            try:
                candidate_response = requests.get(
                    candidate_url, timeout=60, headers=DOWNLOAD_HEADERS
                )
                candidate_response.raise_for_status()
            except requests.HTTPError as e:
                status_code = (
                    e.response.status_code if e.response is not None else None
                )
                if should_retry_http_status(status_code):
                    transient_error = e
                continue
            if is_pdf_content(candidate_response.content):
                logger.info(
                    "Resolved report landing page %s to PDF %s",
                    url,
                    candidate_response.url,
                )
                return candidate_response.content, candidate_response.url

        if transient_error is not None:
            raise transient_error
        require_pdf_content(response.content, url)
        raise AssertionError("require_pdf_content should have raised")

    def _process_item_with_ingestion(self, item):
        """Process a queue item using the unified IngestionService."""
        try:
            from services.ingestion_service import get_ingestion_service

            is_upload = item.source_domain == "manual_upload"
            metadata = item.document_metadata or {}
            has_staged_file = bool(metadata.get('file_path'))

            item.status = 'processing'
            db.session.commit()

            if has_staged_file:
                pdf_content = self._load_staged_content(item)
                filename = metadata.get(
                    'original_filename', item.title + '.pdf')
                source_url = (
                    f"Manual Upload: {filename}"
                    if is_upload
                    else metadata.get('source_url', item.url)
                )
            else:
                item.status = 'downloading'
                db.session.commit()

                pdf_content, resolved_url = self._download_pdf(item.url)
                filename = item.title + '.pdf'
                source_url = resolved_url

            run_summary = metadata.get('run_summary', True)
            run_embeddings = metadata.get('run_embeddings', True)
            ai_provider = metadata.get('ai_provider', 'openai')
            ai_model = metadata.get('ai_model')

            require_pdf_content(pdf_content, source_url)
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

            # A failed pipeline can still create a useful partial report (for example,
            # embeddings completed but summary extraction failed). Keep it reachable.
            if result.report_id is not None:
                item.report_id = result.report_id

            if result.success:
                if result.was_duplicate and not result.summary_completed and not result.embeddings_completed:
                    item.status = 'duplicate'

                    dup_check = DuplicateCheck(
                        queue_item_id=item.id,
                        existing_report_id=result.report_id
                    )
                    db.session.add(dup_check)
                else:
                    item.status = 'completed'

                logger.info(f"Successfully processed queue item {item.id}: report_id={result.report_id}, action={result.action_taken.value}")
            else:
                item.status = 'failed'
                item.error_message = result.error_message
                logger.error(f"Failed to process queue item {item.id}: {result.error_message}")

        except requests.HTTPError as e:
            status_code = e.response.status_code if e.response is not None else None
            logger.error(
                "HTTP error downloading queue item %s (status=%s): %s",
                item.id,
                status_code,
                e,
            )
            item.status = 'failed'
            item.error_message = (
                f"Report download failed with HTTP {status_code}: {item.url}"
                if status_code is not None
                else f"Report download failed: {e}"
            )
            item.retry_count = (item.retry_count or 0) + 1
            if should_retry_http_status(status_code) and item.retry_count < 3:
                item.status = 'pending'

        except NonPdfDownloadError as e:
            logger.error("Invalid PDF response for queue item %s: %s", item.id, e)
            item.status = 'failed'
            item.error_message = str(e)
            item.retry_count = (item.retry_count or 0) + 1

        except Exception as e:
            logger.error(f"Error processing queue item {item.id}: {e}")
            item.status = 'failed'
            item.error_message = str(e)
            item.retry_count = (item.retry_count or 0) + 1

            if item.retry_count < 3:
                item.status = 'pending'

        finally:
            item.completed_at = None if item.status == 'pending' else datetime.utcnow()
            db.session.commit()
