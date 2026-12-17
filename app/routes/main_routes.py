"""Main routes blueprint for dashboard and core pages."""
from flask import Blueprint, render_template
from sqlalchemy import func, or_, select
from sqlalchemy.orm import load_only

from app import db
from models import Report
from utils.report_visibility import active_report_filter

main_bp = Blueprint('main', __name__)

@main_bp.route('/')
def dashboard():
    """Admin dashboard landing page"""
    active_filter = active_report_filter(Report)
    stats = db.session.query(
        func.count(Report.id).label('total_reports'),
        func.count(Report.id).filter(
            Report.featured.is_(True)
        ).label('featured_reports'),
    ).filter(active_filter).one()

    # Fetch the two dashboard lists in one round trip. load_only avoids pulling
    # report text and other large columns that the dashboard does not display.
    recent_ids = (
        select(Report.id)
        .where(active_filter)
        .order_by(Report.created_at.desc(), Report.id.desc())
        .limit(5)
    )
    dashboard_reports = (
        Report.query.options(load_only(
            Report.id,
            Report.report_title,
            Report.audit_organization,
            Report.publication_year,
            Report.publication_month,
            Report.state,
            Report.featured,
            Report.created_at,
        ))
        .filter(
            active_filter,
            or_(Report.featured.is_(True), Report.id.in_(recent_ids)),
        )
        .order_by(Report.created_at.desc(), Report.id.desc())
        .all()
    )
    recent_reports = dashboard_reports[:5]
    featured_reports = [
        report for report in dashboard_reports if report.featured
    ]
    
    return render_template('dashboard.html', 
                        total_reports=stats.total_reports,
                        featured_count=stats.featured_reports,
                        recent_reports=recent_reports,
                        featured_reports=featured_reports)
