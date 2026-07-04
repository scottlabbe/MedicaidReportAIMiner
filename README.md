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
python migrations/add_report_lifecycle_exclusion_fields.py
python migrations/promote_quarantined_reports_to_active.py
python migrations/add_finding_severity_fields.py
python migrations/add_source_uids.py
python migrations/add_topic_evidence_tables.py
```

Backfill LLM severity scores for existing findings:

```bash
python -m services.research.eval.backfill_severity_llm
```

Run severity eval against manually labeled gold data:

```bash
python -m services.research.eval.evaluate_severity_llm
```

### Reviewed Topic Evidence

Topic classification uses immutable report snapshots and durable source UUIDs. Run the
source-identity migration before the topic table migration:

```bash
python migrations/add_source_uids.py
python migrations/add_topic_evidence_tables.py
```

Create a bounded classification run without calling a model:

```bash
python -m services.topic_evidence.cli snapshot \
  --initiated-by "$USER" \
  --limit 100
```

The snapshot command selects active reports by default and records the exact report,
taxonomy, prompt, output-schema, provider, and model inputs used for later
classification. Reports with an identical prior classifier input are skipped, so
repeating `--limit 20` advances to the next batch. Use `--include-existing` only
for an intentional duplicate run. Snapshotting does not publish topics to the
public website.

Run structured classification for the immutable inputs:

```bash
python -m services.topic_evidence.cli classify \
  --run-id "<classification-run-uuid>" \
  --limit 100
```

The classifier returns one decision per taxonomy topic. Deterministic validation
checks topic coverage, evidence ownership, and evidence hashes before proposals are
eligible for review.

Review proposals at:

```text
http://127.0.0.1:5000/topic-review
```

The reviewer records a final Include, Exclude, or Ambiguous state for every topic,
can replace the model-selected evidence with another finding, recommendation, or
allowed report field, and must resolve ambiguity before completing a review.
Rejected proposals and superseded reviews remain in the database. A report with no
included topics requires an explicit zero-topic confirmation.

Recommended pilot:

```bash
python -m services.topic_evidence.cli snapshot \
  --initiated-by "$USER" \
  --limit 20

python -m services.topic_evidence.cli classify \
  --run-id "<classification-run-uuid>" \
  --limit 20
```

Review all pilot reports before generating or importing a public bundle. The
website migration and public routes are not prerequisites for local review.

After every report in a run has a completed review, create a signing key pair
once and export the reviewed bundle:

```bash
python -m services.topic_evidence.cli keygen \
  --private-key .secrets/topic-evidence-private.pem \
  --public-key .secrets/topic-evidence-public.pem

python -m services.topic_evidence.cli export \
  --run-id "<classification-run-uuid>" \
  --output exports/topic-evidence.json \
  --created-by "$USER" \
  --private-key .secrets/topic-evidence-private.pem \
  --key-id "local-topic-export-1"
```

The exporter rejects incomplete reviews, hidden or inactive reports, and reports
whose classifier input changed after review. It validates the result against the
website JSON Schema, signs the RFC 8785 canonical payload with Ed25519, and records
the export in `topic_export_records`. Verify a saved artifact independently with:

```bash
python -m services.topic_evidence.cli verify \
  --bundle exports/topic-evidence.json \
  --public-key .secrets/topic-evidence-public.pem
```

## Research Agent Docs

Research SQL tools, eval intent, and change-control docs are in:

- `docs/research_agent/README.md`
- `docs/research_agent/tool_catalog.md`
- `docs/research_agent/eval_spec.md`
- `docs/research_agent/traceability_matrix.md`
- `docs/research_agent/change_checklist.md`
- `docs/research_agent/adr/`

For in-app SQL eval execution and review, use `/research-eval`.

Research Agent v5 (replaces v4 runtime path, keeps endpoint compatibility):

- Endpoint: `POST /api/research/v4/ask`
- Feature flag: `RESEARCH_AGENT_V5_ENABLED=true` (fallback compatibility: `RESEARCH_AGENT_V4_ENABLED=true`)
- Optional LLM loop mode: `RESEARCH_AGENT_V5_LLM_LOOP=true` (topic-agnostic iterative task expansion)
- Migration: `python migrations/add_research_agent_v5_tables.py`
- Optional historical tables (if not present): `python migrations/add_research_agent_v4_tables.py` and `python migrations/add_research_v4_narrative_fields.py`

Request additions:

- `include_appendix` (`true` default)

Response additions:

- `report_band` (`none`, `sparse`, `adequate`)
- `report_relevance_score` (0..100)
- `observations`
- `matched_reports`
- `run_memory_paths`
- `learning_updates`
- `report_markdown_public`
- `report_appendix_markdown`
- `citations`
- `quotes`
- `claim_support`
- `report_markdown` remains backward-compatible alias to public body

Research Agent v6 (clean-room MVP, isolated endpoint):

- Endpoint: `POST /api/research/v6/ask`
- Feature flag: `RESEARCH_AGENT_V6_ENABLED=true`
- Subagent behavior is filesystem-driven from `services/research_v6/subagents/*/SKILL.md`
- No migration required for MVP (artifacts saved under `memory/research_v6/runs/<correlation_id>/`)
- Lean response: `correlation_id`, `report_markdown_public`, `citations`, `executed_queries`, `limitations`, `status`, `latency_ms`

## Usage

### Uploading Reports

1. Go to `/upload`
2. Select one or more PDFs
3. Choose AI provider (OpenAI or Gemini) and processing options
4. The app extracts text, runs AI analysis, generates embeddings, and saves to the database
5. Reports remain quarantined (`hidden=true`) until both summary and embeddings complete, then are released (`status=ready`, `hidden=false`)
6. Duplicate reports are detected automatically by content hash

### Excluding Mistake Uploads

Use the Reports page action to exclude a report from analysis.

- Exclusion is a reversible soft-delete.
- Excluded reports are hidden from dashboards, RAG views, keyword analytics, and research analysis filters.
- Excluded reports remain in the database for auditability and duplicate detection.

### Severity Review

1. Open `/severity-review` to inspect all LLM-scored findings.
2. Use `Report Visibility` to switch between `Active only`, `Hidden only`, and `All`.
3. Filter by `Needs Review`, `Max Confidence`, `State`, `Report ID`, or text search to focus triage.
4. `Excluded/Hidden` and `Active` badges on each row show report visibility state.
5. Use `Approve` to clear manual-review flags for trusted outputs.
6. Use `Needs Review` to re-flag questionable outputs.
7. Use `Edit` to apply manual overrides (score, label, confidence, reason).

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
