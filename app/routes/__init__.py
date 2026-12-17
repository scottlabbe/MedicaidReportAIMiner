"""Flask blueprints for application routes."""
from .main_routes import main_bp
from .report_routes import report_bp
from .comparison_routes import comparison_bp
from .keyword_api_routes import keyword_api_bp
from .scraping_routes import scraping_bp
from .rag_routes import rag_bp
from .research_routes import research_bp
from .topic_review_routes import topic_review_bp

__all__ = [
    'main_bp',
    'report_bp', 
    'comparison_bp',
    'keyword_api_bp',
    'scraping_bp',
    'rag_bp',
    'research_bp',
    'topic_review_bp'
]
