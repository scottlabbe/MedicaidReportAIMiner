# Medicaid Audit Report AI Miner

An admin tool for uploading PDF audit reports, running AI-powered extraction, managing keywords, and populating the database that powers a separate public-facing app.

This is a single-user tool designed to run locally on your Mac, connecting to a remote Neon PostgreSQL database.

## Overview

The app processes Medicaid audit report PDFs through two pipelines:

1. **AI Summary Extraction** -- Uses OpenAI or Google Gemini to extract structured data (title, findings, recommendations, keywords, etc.) from report text.
2. **RAG Embedding Generation** -- Splits documents into chunks, generates OpenAI embeddings, and stores them with pgvector for semantic search.

Both pipelines share a unified ingestion service with content-hash-based deduplication.

## Features

- **PDF upload** with validated, content-addressed local source storage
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
| PDF Processing | PyMuPDF with immutable raw-hash asset storage |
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
python migrations/add_jurisdiction_model.py
python migrations/add_publisher_model.py
python migrations/add_report_listing_indexes.py
```

Backfill LLM severity scores for existing findings:

```bash
python -m services.research.eval.backfill_severity_llm
```

### Reviewed Jurisdictions

The jurisdiction model keeps publishing authority separate from the Medicaid
jurisdictions examined by a report. `reports.state` remains a frozen legacy
compatibility field; new code uses `source_jurisdiction_code` and reviewed rows
in `report_jurisdiction_assignments`.

Deploy the additive schema before deploying jurisdiction-aware application code:

```bash
python migrations/add_jurisdiction_model.py
```

Generate a read-only, reviewable backfill inventory. This command does not
change report or assignment rows:

```bash
python scripts/backfill_jurisdictions.py \
  --output exports/jurisdiction-backfill.json
```

The artifact separates the approved legacy non-`US` bulk-rule candidates from
exceptions. Federal reports that name one state, selected/multi-state reports,
national reports, and unresolved sources remain in the exception queue. Review
those at `http://127.0.0.1:5000/jurisdiction-review`; a bounded multi-state audit
must have at least two explicit reviewed subjects before it can be published.

Only after the dry-run artifact has been reviewed, explicitly apply its bulk
cohort with a reviewer identity:

```bash
python scripts/backfill_jurisdictions.py \
  --apply exports/jurisdiction-backfill.json \
  --approve-bulk-rule \
  --approved-by "$USER"
```

Apply verifies every candidate's source UID, legacy state, and content
fingerprint before writing. It never changes `reports.state`, does not apply
exception records, and can be rerun safely. Newly ingested reports remain
hidden until source jurisdiction and subject/scope are reviewed.

If reviews were performed with an earlier jurisdiction-review implementation,
generate a read-only reconciliation against the original backfill artifact:

```bash
python scripts/repair_jurisdiction_reviews.py \
  --baseline exports/jurisdiction-backfill.json \
  --output exports/jurisdiction-review-repair.json
```

The repair artifact keeps deterministic visibility, frozen legacy-state, and
trusted-publisher source corrections separate from semantic scope re-review.
Semantic items are never applied by the repair command. After approving the
mechanical section, apply it with an explicit reviewer identity:

```bash
python scripts/repair_jurisdiction_reviews.py \
  --apply exports/jurisdiction-review-repair.json \
  --approve-mechanical-repair \
  --approved-by "$USER"
```

Apply mode refuses to run if any report or active assignment changed after the
dry run. Generate a new artifact and review it again if that happens.

### Canonical Publishers

`reports.audit_organization` remains the raw organization that performed the
audit. Canonical publishing or issuing authorities are additive so contractor
reports do not lose the distinction between auditor and publisher. Private
publishers are valid without a forced jurisdiction. Hidden, quarantined records
whose organization is still `Unknown` are retained but excluded from the review
workload until their ingestion is completed.

Create the publisher registry tables and seed the reviewed aliases:

```bash
python migrations/add_publisher_model.py
```

Generate a read-only normalization artifact:

```bash
python scripts/normalize_publishers.py \
  --output exports/publisher-normalization.json
```

Exact reviewed aliases are bulk candidates. Source-domain matches, unknown
names, and conflicts remain exceptions because a state partner report may be
hosted on a federal domain. Review those exceptions at
`http://127.0.0.1:5000/publisher-review`; each row requires only a canonical
publisher selection. Reviewer identity and timestamps are recorded
automatically. After reviewing the artifact, apply only the exact alias cohort
with an explicit reviewer identity:

```bash
python scripts/normalize_publishers.py \
  --apply exports/publisher-normalization.json \
  --approve-exact-aliases \
  --approved-by "$USER"
```

Apply verifies the registry digest and every candidate's source UID and report
fingerprint before writing. The command is idempotent and never overwrites
`reports.audit_organization`.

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
python migrations/add_pdf_asset_model.py
```

### PDF asset inventory

Original PDFs are validated and stored by exact raw SHA-256. Report/file links are
explicit database records; filenames and folders are not treated as identity.

Create a read-only inventory and reconciliation proposal:

```bash
python -m scripts.pdf_assets inventory --all-reports
python -m scripts.pdf_assets reconcile --dry-run
```

After reviewing a run's manifests under `storage/reconciliation/runs/<run-uid>/`,
apply only that immutable proposal and verify coverage:

```bash
python -m scripts.pdf_assets reconcile --apply --run-uid "<run-uid>"
python -m scripts.pdf_assets verify --all-reports
```

The reconciliation process copies verified bytes into canonical storage. Legacy
folders are retained until a separately reviewed cleanup phase.

Probe unresolved official sources in parallel without changing the database or
canonical storage, export the review queue, then apply only reviewed exact-byte
recoveries:

```bash
python -m scripts.recover_pdf_assets --probe --workers 6
python -m scripts.recover_pdf_assets --export-review --run-uid "<run-uid>"
python -m scripts.recover_pdf_assets --apply --run-uid "<run-uid>"
```

Changed-source and text-only matches are held for human review. Each probe records
an immutable JSONL result manifest and SHA-256 digest.

For official PDFs whose bytes differ from the historical database hash, create an
identity-review proposal, inspect the rendered title pages, and apply only that
immutable reviewed run:

```bash
python -m scripts.review_pdf_sources propose --recovery-run-uid "<recovery-run-uid>"
python -m scripts.review_pdf_sources apply --run-uid "<reviewed-run-uid>"
python -m scripts.pdf_assets verify --all-reports
```

Write the current unresolved queue to a traceable project artifact:

```bash
python -m scripts.pdf_assets missing --visible-only --format csv \
  --output exports/pdf-missing-visible-current.csv
python -m scripts.pdf_assets missing --all-reports --format csv \
  --output exports/pdf-missing-all-current.csv
```

The visible queue is the active recovery workload. The all-report queue is an audit
artifact and may contain deliberately hidden/excluded records that must not be
reopened automatically.

For a PDF downloaded manually into the project, create and inspect a proposal
before registration. Add `--confirm-identity --reviewed-by "$USER"` only after a
human has compared the rendered title page with the report record:

```bash
python -m scripts.review_pdf_sources propose-local \
  --report-id 123 --path storage/recovery/inbox/candidate.pdf \
  --source-url "https://publisher.example/reports/stable-report.pdf"
python -m scripts.review_pdf_sources apply --run-uid "<reviewed-run-uid>"
python -m scripts.pdf_assets verify --all-reports
```

Use `--source-url` only when the reviewed candidate came from a corrected official
URL. The proposal records both the prior and replacement URL, and apply refuses to
write if the report changed after review.

Apply visibility decisions from a human-reviewed recovery CSV through an immutable
proposal. `--hide-unavailable` is explicit so an unavailable document is never
hidden merely because a download failed:

```bash
python -m scripts.apply_pdf_recovery_decisions propose \
  --csv /path/to/reviewed-recovery.csv --hide-unavailable
python -m scripts.apply_pdf_recovery_decisions apply \
  --run-uid "<reviewed-run-uid>" --actor "$USER"
python -m scripts.pdf_assets verify --visible-only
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
│   ├── pdf_assets/            # Validation, storage, inventory, and reconciliation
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
- **Immutable source storage**: PDF processing uses in-memory bytes, then retains a validated raw-hash source asset for reproducibility. The database stores identity and provenance, not the PDF bytes themselves.
- **Legacy review writes disabled**: `/review/<temp_id>` no longer writes reports to the database; all ingestion must go through the unified ingestion service.

## License

MIT
