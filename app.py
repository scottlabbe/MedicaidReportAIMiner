import os
import logging

from dotenv import load_dotenv
load_dotenv()

from flask import Flask
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy import inspect
from sqlalchemy.exc import ProgrammingError

# Setup base for SQLAlchemy models
class Base(DeclarativeBase):
    pass

# Initialize SQLAlchemy with the base class
db = SQLAlchemy(model_class=Base)

# Create the Flask app
app = Flask(__name__)
app.secret_key = os.environ.get("SESSION_SECRET", os.urandom(24))

# Configure database
database_url = os.environ.get("DATABASE_URL")
if not database_url:
    raise RuntimeError(
        "DATABASE_URL environment variable is not set. "
        "Copy .env.example to .env and fill in your Neon connection string."
    )

# Fix postgres:// -> postgresql:// (SQLAlchemy 2.0 requires the full scheme)
if database_url.startswith("postgres://"):
    database_url = database_url.replace("postgres://", "postgresql://", 1)

app.config["SQLALCHEMY_DATABASE_URI"] = database_url
app.config["SQLALCHEMY_ENGINE_OPTIONS"] = {
    "pool_recycle": 300,
    "pool_pre_ping": True,
    "pool_size": 3,
    "max_overflow": 2,
    "connect_args": {
        "sslmode": "require",
        "connect_timeout": 10,
    },
}

# Maximum content length for file uploads (50MB). Processing begins in memory;
# verified source bytes are then retained in immutable asset storage.
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024

# Initialize the app with the db extension
db.init_app(app)

# Configure OpenAI API key
app.config['OPENAI_API_KEY'] = os.environ.get('OPENAI_API_KEY')
app.config['GEMINI_API_KEY'] = os.environ.get('GEMINI_API_KEY')

with app.app_context():
    # Import models
    from models import (
        Report, Finding, Recommendation, Objective, Keyword, AIProcessingLog, 
        ScrapingQueue, SearchHistory, DuplicateCheck, KeywordMapping,
        # RAG models
        Section, Block, Chunk, EntityAnchor, RetrievalResult, ChatFeedback, RAGConfig
    )
    
    # Verify database connection on startup
    try:
        db.session.execute(db.text("SELECT 1"))
        logging.info("Database connection verified")
    except Exception as e:
        logging.error(f"Failed to connect to database: {e}")
        raise RuntimeError(
            f"Cannot connect to database. Check your DATABASE_URL in .env. Error: {e}"
        )
    
    inspector = inspect(db.engine)
    required_tables = {"reports", "chunks", "rag_config"}
    missing_tables = [table for table in required_tables if not inspector.has_table(table)]
    if missing_tables:
        raise RuntimeError(
            "Database schema is missing required tables: "
            f"{', '.join(sorted(missing_tables))}. "
            "Run migrations before starting the app."
        )

    # Initialize RAG config if not exists (schema must already be migrated)
    try:
        if not RAGConfig.query.first():
            initial_config = RAGConfig(
                id=1,
                index_version=1,
                chunking_version=1,
                embedding_version=1
            )
            db.session.add(initial_config)
            db.session.commit()
            logging.info("RAG config initialized")
    except ProgrammingError as e:
        db.session.rollback()
        raise RuntimeError(
            "Database schema appears out of date. Run migrations before starting the app."
        ) from e
