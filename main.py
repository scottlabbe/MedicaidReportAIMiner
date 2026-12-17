import logging
from app import app

# Import all blueprints
import sys
import os

# Add app directory to path so we can import from routes as a package
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'app'))

# Now import from routes package
from routes import (
    main_bp,
    report_bp,
    comparison_bp,
    keyword_api_bp,
    scraping_bp,
    rag_bp,
    research_bp,
    topic_review_bp
)

# Setup logging
logging.basicConfig(level=logging.INFO)

# Register all blueprints
app.register_blueprint(main_bp)
app.register_blueprint(report_bp)
app.register_blueprint(comparison_bp)
app.register_blueprint(keyword_api_bp)
app.register_blueprint(scraping_bp)
app.register_blueprint(rag_bp)
app.register_blueprint(research_bp)
app.register_blueprint(topic_review_bp)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() in {
        "1", "true", "yes", "on"
    }
    app.run(host="127.0.0.1", port=port, debug=debug)
