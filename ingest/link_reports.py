"""Link PDFs to existing reports or create new ones"""

from sqlalchemy import select
from sqlalchemy.orm import Session
from typing import Tuple, Optional
import io
import fitz  # PyMuPDF

from app import db
from models import Report
from .hashing import sha256_bytes, sha256_file, report_id_from_content_hash


def extract_plain_text_for_hash(pdf_bytes: bytes) -> str:
    """Extract plain text from PDF for content hashing"""
    pdf_io = io.BytesIO(pdf_bytes)
    doc = fitz.open(stream=pdf_io, filetype="pdf")
    
    text = ""
    for page in doc:
        text += page.get_text()
    
    doc.close()
    return text


def detect_pages(pdf_bytes: bytes) -> int:
    """Detect number of pages in PDF"""
    pdf_io = io.BytesIO(pdf_bytes)
    doc = fitz.open(stream=pdf_io, filetype="pdf")
    page_count = len(doc)
    doc.close()
    return page_count


def get_or_link_report_pk(
    db_session: Session, 
    *, 
    raw_pdf: bytes, 
    source_url: Optional[str] = None,
    original_filename: str = "",
    file_size_bytes: int = 0
) -> Tuple[int, str, str]:
    """
    Get or create a report primary key from PDF content
    
    Returns:
        Tuple of (report_pk, file_sha256, content_sha256)
    """
    # Generate hashes
    file_sha = sha256_bytes(raw_pdf)
    text = extract_plain_text_for_hash(raw_pdf)
    content_sha = sha256_bytes(text.encode("utf-8"))
    pages = detect_pages(raw_pdf)
    
    # Try to find existing report by content or file hash
    existing_report = db_session.query(Report).filter(
        (Report.content_sha256 == content_sha) |
        (Report.file_hash == file_sha) |
        ((Report.original_report_source_url == source_url) & (source_url != None))
    ).first()
    
    if existing_report:
        # Update missing fields if needed
        updated = False
        if existing_report.content_sha256 is None:
            existing_report.content_sha256 = content_sha  # type: ignore
            updated = True
        if existing_report.pages is None:
            existing_report.pages = pages  # type: ignore
            updated = True
        
        if updated:
            db_session.commit()
        
        return existing_report.id, file_sha, content_sha  # type: ignore
    
    # Create new report if truly new
    new_report = Report(
        report_title=f"Report {content_sha[:8]}",  # Temporary title
        audit_organization="Unknown",  # Will be updated by extraction
        publication_year=2024,  # Will be updated
        publication_month=1,    # Will be updated
        original_filename=original_filename,
        file_hash=file_sha,
        content_sha256=content_sha,
        pages=pages,
        file_size_bytes=file_size_bytes,
        original_report_source_url=source_url,
        status='ingesting'
    )
    
    db_session.add(new_report)
    db_session.commit()
    
    return new_report.id, file_sha, content_sha  # type: ignore