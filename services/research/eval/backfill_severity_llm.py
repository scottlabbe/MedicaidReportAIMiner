"""
One-time LLM severity backfill for existing findings.

Usage:
  python -m services.research.eval.backfill_severity_llm
  python -m services.research.eval.backfill_severity_llm --report-id 123
  python -m services.research.eval.backfill_severity_llm --force
"""
from __future__ import annotations

import argparse
import logging

from app import app, db
from models import Finding, Report
from services.research.severity_llm import FindingsSeverityLLMService, mark_findings_for_manual_review

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def run_backfill(report_id: int | None = None, force: bool = False) -> None:
    service = FindingsSeverityLLMService()
    reports_query = db.session.query(Report).order_by(Report.id.asc())
    if report_id is not None:
        reports_query = reports_query.filter(Report.id == report_id)
    reports = reports_query.all()

    total_reports = len(reports)
    total_scored = 0
    total_review = 0
    logger.info("Running severity backfill for %s reports", total_reports)

    for idx, report in enumerate(reports, start=1):
        findings_query = db.session.query(Finding).filter(Finding.report_id == report.id)
        if not force:
            findings_query = findings_query.filter(Finding.severity_score.is_(None))
        findings = findings_query.all()
        if not findings:
            continue
        try:
            stats = service.score_report(
                db_session=db.session,
                report=report,
                finding_ids=[f.id for f in findings],
            )
            db.session.commit()
            total_scored += stats.scored_count
            total_review += stats.review_needed_count
            logger.info(
                "[%s/%s] Report %s scored=%s review_needed=%s batches=%s",
                idx,
                total_reports,
                report.id,
                stats.scored_count,
                stats.review_needed_count,
                stats.batches,
            )
        except Exception as exc:
            db.session.rollback()
            report_findings = db.session.query(Finding).filter(Finding.id.in_([f.id for f in findings])).all()
            mark_findings_for_manual_review(report_findings, str(exc))
            for finding in report_findings:
                finding.severity_model = service.model
                finding.severity_version = service.severity_version
            db.session.commit()
            logger.exception("Backfill failed for report %s: %s", report.id, exc)

    logger.info(
        "Backfill complete: scored=%s review_needed=%s reports=%s",
        total_scored,
        total_review,
        total_reports,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Backfill LLM severity fields for findings")
    parser.add_argument("--report-id", type=int, help="Only process a single report id")
    parser.add_argument("--force", action="store_true", help="Re-score already-scored findings")
    args = parser.parse_args()

    with app.app_context():
        run_backfill(report_id=args.report_id, force=args.force)
