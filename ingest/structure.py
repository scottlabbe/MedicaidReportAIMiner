"""Convert parsed PDF content to database structure"""

import logging
from typing import List, Dict, Any, Optional
from sqlalchemy.orm import Session
import uuid
import fitz  # PyMuPDF

from app import db
from models import Section, Block
from .hashing import report_id_from_content_hash


logger = logging.getLogger(__name__)


def extract_blocks_from_pdf(pdf_bytes: bytes, report_pk: int) -> List[Dict[str, Any]]:
    """
    Extract blocks (paragraphs) from PDF using PyMuPDF
    
    Args:
        pdf_bytes: Raw PDF bytes
        report_pk: Report primary key
        
    Returns:
        List of block dictionaries
    """
    blocks = []
    
    try:
        import io
        pdf_io = io.BytesIO(pdf_bytes)
        doc = fitz.open(stream=pdf_io, filetype="pdf")
        
        block_index = 0
        
        for page_num, page in enumerate(doc):
            # Extract text blocks from the page
            page_blocks = page.get_text("blocks")
            
            for block in page_blocks:
                # block format: (x0, y0, x1, y1, "text", block_no, block_type)
                if len(block) >= 5:
                    x0, y0, x1, y1, text = block[:5]
                    
                    # Skip empty blocks
                    if not text or not text.strip():
                        continue
                    
                    block_id = f"block_{report_pk}_{block_index:04d}"
                    
                    blocks.append({
                        "block_id": block_id,
                        "report_pk": report_pk,
                        "block_index": block_index,
                        "block_type": "para",  # Default to paragraph
                        "page": page_num + 1,  # 1-indexed
                        "bbox": f"{x0},{y0},{x1},{y1}",
                        "text": text.strip()
                    })
                    
                    block_index += 1
        
        doc.close()
        
    except Exception as e:
        logger.error(f"Error extracting blocks from PDF: {e}")
    
    return blocks


def upsert_blocks(db_session: Session, blocks: List[Dict[str, Any]]) -> int:
    """
    Insert or update blocks in the database
    
    Args:
        db_session: Database session
        blocks: List of block dictionaries
        
    Returns:
        Number of blocks upserted
    """
    if not blocks:
        return 0
    
    # Use bulk operations for better performance
    blocks_to_insert = []
    
    for block_data in blocks:
        # Check if block exists
        existing_block = db_session.query(Block).filter(
            Block.block_id == block_data["block_id"]
        ).first()
        
        if existing_block:
            # Update existing block
            for key, value in block_data.items():
                setattr(existing_block, key, value)
        else:
            # Add to bulk insert list
            blocks_to_insert.append(Block(**block_data))
    
    # Bulk insert new blocks
    if blocks_to_insert:
        db_session.bulk_save_objects(blocks_to_insert)
    
    db_session.commit()
    logger.info(f"Upserted {len(blocks)} blocks")
    return len(blocks)


def create_default_section(db_session: Session, report_pk: int) -> str:
    """
    Create a default section for the entire document
    
    Args:
        db_session: Database session
        report_pk: Report primary key
        
    Returns:
        Section ID
    """
    section_id = f"section_{report_pk}_default"
    
    existing_section = db_session.query(Section).filter_by(
        section_id=section_id
    ).first()
    
    if not existing_section:
        section = Section(
            section_id=section_id,
            report_pk=report_pk,
            section_path="1",
            heading_text="Full Document"
        )
        db_session.add(section)
        db_session.commit()
    
    return section_id