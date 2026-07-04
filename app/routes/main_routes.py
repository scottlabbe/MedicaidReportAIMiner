"""Main routes blueprint for dashboard and core pages."""
from flask import Blueprint, render_template
from models import Report
from utils.report_visibility import active_report_filter

main_bp = Blueprint('main', __name__)

@main_bp.route('/')
def dashboard():
    """Admin dashboard landing page"""
    # Get some stats for the dashboard
    total_reports = Report.query.filter(active_report_filter(Report)).count()
    recent_reports = Report.query.filter(active_report_filter(Report)).order_by(Report.created_at.desc()).limit(5).all()
    featured_reports = Report.query.filter(active_report_filter(Report), Report.featured.is_(True)).all()
    
    return render_template('dashboard.html', 
                        total_reports=total_reports,
                        recent_reports=recent_reports,
                        featured_reports=featured_reports)
