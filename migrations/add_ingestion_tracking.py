"""
Migration script to add unified ingestion tracking fields to reports table
and populate them based on existing data.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import app, db
from models import Report, Finding, Recommendation, Objective, Chunk, AIProcessingLog
from sqlalchemy import text
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def add_columns_if_not_exist():
    """Add the new tracking columns if they don't exist"""
    columns_to_add = [
        ("has_summary", "BOOLEAN DEFAULT FALSE"),
        ("has_embeddings", "BOOLEAN DEFAULT FALSE"),
        ("summary_status", "VARCHAR(20) DEFAULT 'pending'"),
        ("embedding_status", "VARCHAR(20) DEFAULT 'pending'"),
        ("summary_error", "TEXT"),
        ("embedding_error", "TEXT"),
    ]
    
    for column_name, column_type in columns_to_add:
        try:
            db.session.execute(text(f"""
                ALTER TABLE reports 
                ADD COLUMN IF NOT EXISTS {column_name} {column_type}
            """))
            logger.info(f"Added column {column_name}")
        except Exception as e:
            logger.warning(f"Column {column_name} might already exist: {e}")
    
    db.session.commit()
    logger.info("Column additions complete")


def populate_tracking_fields():
    """Populate has_summary and has_embeddings based on existing data"""
    
    reports = Report.query.all()
    logger.info(f"Processing {len(reports)} reports...")
    
    updated_count = 0
    
    for report in reports:
        updated = False
        
        has_findings = db.session.query(Finding).filter_by(report_id=report.id).first() is not None
        has_recommendations = db.session.query(Recommendation).filter_by(report_id=report.id).first() is not None
        has_objectives = db.session.query(Objective).filter_by(report_id=report.id).first() is not None
        
        has_ai_log = db.session.query(AIProcessingLog).filter(
            AIProcessingLog.report_id == report.id,
            AIProcessingLog.extraction_status.in_(['completed', 'SUCCESS', 'success'])
        ).first() is not None
        
        title = report.report_title or ""
        is_placeholder_title = (
            title.startswith("Report ") and 
            len(title) <= 16 and 
            title[7:].replace("-", "").isalnum()
        )
        has_real_title = bool(title) and not is_placeholder_title
        
        report_has_summary = has_findings or has_recommendations or has_objectives or has_ai_log or has_real_title
        
        has_chunks = db.session.query(Chunk).filter_by(report_pk=report.id).first() is not None
        
        if report.has_summary != report_has_summary:
            report.has_summary = report_has_summary
            report.summary_status = 'completed' if report_has_summary else 'pending'
            updated = True
        
        if report.has_embeddings != has_chunks:
            report.has_embeddings = has_chunks
            report.embedding_status = 'completed' if has_chunks else 'pending'
            updated = True
        
        if updated:
            updated_count += 1
            logger.info(f"Report {report.id} ({report.report_title[:50]}): has_summary={report.has_summary}, has_embeddings={report.has_embeddings}")
    
    db.session.commit()
    logger.info(f"Updated {updated_count} reports")


def run_migration():
    """Run the full migration"""
    with app.app_context():
        logger.info("Starting migration: add_ingestion_tracking")
        
        add_columns_if_not_exist()
        
        populate_tracking_fields()
        
        logger.info("Migration complete!")
        
        summary_complete = Report.query.filter_by(has_summary=True).count()
        embedding_complete = Report.query.filter_by(has_embeddings=True).count()
        both_complete = Report.query.filter_by(has_summary=True, has_embeddings=True).count()
        neither = Report.query.filter_by(has_summary=False, has_embeddings=False).count()
        
        logger.info(f"\n=== Summary ===")
        logger.info(f"Reports with summary: {summary_complete}")
        logger.info(f"Reports with embeddings: {embedding_complete}")
        logger.info(f"Reports with both: {both_complete}")
        logger.info(f"Reports with neither: {neither}")


if __name__ == "__main__":
    run_migration()
