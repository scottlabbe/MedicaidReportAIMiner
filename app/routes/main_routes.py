"""Main routes blueprint for dashboard and core pages."""
from flask import Blueprint, render_template
from models import Report

main_bp = Blueprint('main', __name__)

@main_bp.route('/')
def dashboard():
    """Admin dashboard landing page"""
    # Get some stats for the dashboard
    total_reports = Report.query.count()
    recent_reports = Report.query.order_by(Report.created_at.desc()).limit(5).all()
    featured_reports = Report.query.filter_by(featured=True).all()
    
    return render_template('dashboard.html', 
                        total_reports=total_reports,
                        recent_reports=recent_reports,
                        featured_reports=featured_reports)