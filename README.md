# Medicaid Audit Report AI Miner

An admin tool for uploading PDF audit reports, running AI-powered extraction, managing keywords, and populating the database that powers a separate public-facing app.

This is a single-user tool designed to run locally on your Mac, connecting to a remote Neon PostgreSQL database.

## Overview

The app processes Medicaid audit report PDFs through two pipelines:

1. **AI Summary Extraction** -- Uses OpenAI or Google Gemini to extract structured data (title, findings, recommendations, keywords, etc.) from report text.
2. **RAG Embedding Generation** -- Splits documents into chunks, generates OpenAI embeddings, and stores them with pgvector for semantic search.

Both pipelines share a unified ingestion service with content-hash-based deduplication.

## Features

- **PDF upload** with in-memory processing (no files written to disk)
- **Dual AI providers** -- OpenAI GPT or Google Gemini (selected per upload)
- **Audit search** -- Google Custom Search API integration to discover new reports
- **AI classification** -- Automated classification of search results as Medicaid audits
- **Queue management** -- Review, approve, or skip discovered reports before processing
- **Keyword mapping** -- Normalize keyword variations to canonical terms with slugs
- **RAG vector search** -- pgvector-powered semantic search over report chunks
- **Dashboard** -- Statistics and recent activity overview
- **Batch upload** -- Process multiple PDFs at once
- **Duplicate detection** -- SHA-256 and content hash deduplication

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Framework | Flask + SQLAlchemy |
| Database | PostgreSQL on Neon (with pgvector) |
| AI Extraction | OpenAI GPT, Google Gemini |
| Embeddings | OpenAI text-embedding-3-small |
| PDF Processing | PyMuPDF (in-memory) |
| Structured Output | Instructor (OpenAI), native Pydantic (Gemini) |
| Search | Google Custom Search API |

## Local Setup

### Prerequisites

- Python 3.11+
- A Neon PostgreSQL database (or any PostgreSQL with pgvector)
- API keys for OpenAI, and optionally Google Gemini and Google Custom Search

### 1. Clone and enter the repo

```bash
git clone <your-repo-url>
cd MedicaidReportAIMiner
```

### 2. Create a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
# Option A: pip
pip install -e .

# Option B: uv (if installed)
uv sync
```

No system-level dependencies are required on macOS -- PyMuPDF and psycopg2-binary ship pre-compiled wheels.

### 4. Configure environment variables

```bash
cp .env.example .env
# Edit .env with your actual values
```

Required variables:

| Variable | Description |
|----------|-------------|
| `DATABASE_URL` | PostgreSQL connection string (must include `?sslmode=require` for Neon) |
| `OPENAI_API_KEY` | OpenAI API key for extraction and embeddings |
| `SESSION_SECRET` | Flask session signing key (auto-generated if unset) |

Optional variables:

| Variable | Description |
|----------|-------------|
| `GEMINI_API_KEY` | Google Gemini API key for alternative AI extraction |
| `GOOGLE_API_KEY` | Google API key for audit search and Gemini classification |
| `GOOGLE_CSE_ID` | Google Custom Search Engine ID |
| `EMBEDDING_MODEL` | OpenAI embedding model (default: `text-embedding-3-small`) |

See `.env.example` for a complete template.

### 5. Run the app

```bash
python main.py
```

Open http://127.0.0.1:5000 in your browser.

The app does **not** auto-create database tables on startup. Run migration scripts before starting the app.

Example:

```bash
python migrations/add_ingestion_tracking.py
python migrations/add_ready_constraints_and_indexes.py
```

## Usage

### Uploading Reports

1. Go to `/upload`
2. Select one or more PDFs
3. Choose AI provider (OpenAI or Gemini) and processing options
4. The app extracts text, runs AI analysis, generates embeddings, and saves to the database
5. Reports remain quarantined (`hidden=true`) until both summary and embeddings complete, then are released (`status=ready`, `hidden=false`)
6. Duplicate reports are detected automatically by content hash

### Pre-Ingestion Checklist

Before running a batch that feeds the public database:

1. Confirm both processing options are enabled for the batch (`run_summary=true`, `run_embeddings=true`).
2. Confirm required API keys are present (`OPENAI_API_KEY` and `GEMINI_API_KEY` if using Gemini).
3. Confirm the upload path is `/upload` (legacy `/review/<temp_id>` ingestion writes are disabled).
4. After batch run, verify failed items and only publish records with both `has_summary=true` and `has_embeddings=true`.

### Audit Search

1. Go to `/audit-search`
2. Enter a search query or set a time window
3. Results are fetched via Google Custom Search and classified by AI
4. Approve relevant results to add them to the processing queue
5. Approved items are downloaded and processed in a background thread

### Keyword Management

1. Go to `/mapping-review` routes (accessible from the dashboard)
2. Review unmatched keywords from reports
3. Create canonical keyword mappings with URL-friendly slugs
4. Refresh report counts to keep mappings current

## Project Structure

```
.
├── app.py                  # Flask app factory and DB config
├── main.py                 # Entry point, blueprint registration
├── models.py               # SQLAlchemy models (Report, Chunk, etc.)
├── config.yaml             # Audit search site list and classifier config
├── app/routes/             # Flask blueprints
│   ├── main_routes.py      # Dashboard
│   ├── report_routes.py    # Upload, edit, view reports
│   ├── scraping_routes.py  # Audit search and queue
│   ├── rag_routes.py       # RAG batch upload and vector search
│   └── keyword_api_routes.py  # Keyword mapping API
├── services/               # Business logic
│   ├── ingestion_service.py   # Unified PDF ingestion orchestrator
│   ├── audit_search_service.py # Google CSE integration
│   └── queue_processor.py     # Background queue processing
├── utils/                  # Helpers
│   ├── ai_extraction.py    # OpenAI extraction
│   ├── gemini_extraction.py # Gemini extraction
│   ├── pdf_utils.py        # PDF text extraction (in-memory)
│   └── db_utils.py         # Report save/update helpers
├── ingest/                 # RAG pipeline
│   ├── structure.py        # PDF block extraction
│   ├── chunker.py          # Text chunking with tiktoken
│   └── embedder.py         # OpenAI embedding generation
├── scraper/                # Search and classification
│   ├── search.py           # Google Custom Search client
│   ├── classifier.py       # AI document classifier
│   └── classifiers/        # OpenAI and Gemini classifier implementations
├── templates/              # Jinja2 HTML templates
└── static/                 # CSS and JS
```

## Important Notes

- **Shared production database**: This app writes to the same database the public app reads from. Destructive operations (hiding reports, deleting keyword mappings) affect the live site.
- **No authentication**: This is a local-only admin tool. Do not expose it to the network.
- **Migrations required before startup**: The app expects the schema to be up to date and will fail fast if required tables are missing.
- **In-memory PDF processing**: No temporary files are written to disk. PDFs are processed entirely in memory via BytesIO.
- **Legacy review writes disabled**: `/review/<temp_id>` no longer writes reports to the database; all ingestion must go through the unified ingestion service.

## License

MIT
