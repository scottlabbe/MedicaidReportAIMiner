# PDF Asset Foundation Plan

Status: asset ledger migrated; active-report PDF recovery complete  
Baseline date: 2026-11-12; latest verification: 2026-11-16  
Scope: every report row, every local PDF candidate, and future research derivatives

Latest validated dry run: `b9456594-427a-4787-bfbe-bac56d5e5b1a`  
Proposal manifest SHA-256: `2fd1750283da5ce792b85bea35b35913edf872c0c77472197ae605738d784da9`

Applied: 2026-11-12 by `codex-reviewed-reconciliation` after the user confirmed
database and storage backups. The apply linked all 160 deterministic proposals,
skipped the one review-only proposal, and recorded zero failures. Post-apply
verification run: `adcc1fc0-ffbd-41af-ac57-c5dc4f5fe65c`.

Recovery probe `c890f0ab-796d-429a-9833-c134e2ff5e25` recovered
report 36 by exact raw hash with zero failures. A secure transport follow-up probe,
`94d3ecbb-e914-4e21-909d-3b3c0f6f364d`, classified the remaining 48 rows as 25
changed-source PDFs, one text-only match, 15 download failures, six non-PDF
responses, and one row without a source URL. No source files were moved or deleted.

Reviewed official-source proposal `9b6e02a1-4ebe-44b7-a116-3e2d59ae0d2b`
registered all 26 changed-source/text-match candidates after automated identity
checks and visual title-page review. Exact-hash reconciliation run
`2e3320bc-049d-4979-901b-e9f6b00fd5b3` then linked report 101 to an already
registered physical asset. Local-candidate review run
`ee28ba75-74ff-416b-8d5d-a4d789512e2f` subsequently registered report 96 after
exact-title and visual title-page confirmation. Final verification run
`3acad718-3e52-44e3-81af-b46cec04a283` confirms 189 verified primary links and 20
explicitly unresolved rows, with no remaining auto-applicable raw-hash proposals.
The ledger contains immutable assets that may correctly serve more than one logical
report row. The reviewed 2026-11-16 recovery batch raised coverage to 200 of 209
report rows overall and 178 of 178 visible rows. Visible verification run
`35bfecb0-9425-4600-b4d4-d127f1e5f69b` passed with zero unresolved reports.
All-report audit run `1cd5a015-dc90-4b6e-a1ee-83466f81392b` retains nine unresolved
hidden/excluded rows for traceability. They are not active recovery work under the
reviewed visibility policy.

The recovery decisions came from CSV SHA-256
`5382cfb9ab7a0aef5c398ac24608eb2f04f1808a684e22956f3b51eab70cc889`.
Visibility decision run `e9bbca91-83ba-433d-96da-a5d55a5b7f9c` excluded reports
82, 185, 192, 193, and 194 while preserving the already-hidden state of reports 26,
68, 94, and 117. Exact and reviewed local-source runs are enumerated in
`docs/pdf_recovery_next_steps.md`.

## Outcome

Make the database the authority for report identity and a content-addressed asset
store the authority for file bytes. A report-to-file relationship must be explicit,
queryable, reproducible, and reviewable. Folder names and filenames are never proof
that a file belongs to a report.

The original PDF remains immutable. Research-friendly files are derivatives with
recorded provenance; they never replace the source PDF.

## Current baseline

The 2026-11-12 read-only audit found:

| Measure | Count |
| --- | ---: |
| Database report rows | 209 |
| Non-hidden / hidden reports | 183 / 26 |
| `.pdf`-named files under `storage/` | 284 |
| Valid, readable PDF files | 260 |
| Non-PDF files with a `.pdf` extension | 24 |
| Unique raw file hashes | 207 |
| Duplicate file copies | 77 |
| Reports with a valid linked PDF matching the recorded raw hash | 134 |
| Reports with a valid linked PDF but a raw-hash mismatch | 1 |
| Reports linked to an invalid non-PDF file | 24 |
| Reports with no linked local file | 50 |
| Problem reports recoverable from an exact local raw-hash match | 26 |
| Text-hash-only match requiring manual review | 1 |
| Reports still requiring source recovery or manual review after exact matches | 49 |
| Valid local files not matched to a report by raw or text hash | 24 |

Additional database gaps: 50 rows have no `pdf_storage_path`, 101 have no
`content_sha256`, and 10 have no source URL. All 24 invalid canonical files are HTML,
which proves that filename, extension, URL, and hash agreement are insufficient
without file-content validation.

The current directory roles overlap:

- `storage/pdfs/`: intended canonical store, but currently contains 134 valid PDFs
  and 24 HTML files named as PDFs.
- `storage/uploads/`: 57 valid staging files.
- `storage/missing/`: 36 valid PDFs; at least 26 are exact recovery matches for
  report rows currently lacking a valid canonical file.
- `storage/discovery/pending/`: 14 valid discovery candidates.
- `storage/new_9.15.26/` and `storage/new_10.19.26/`: 19 valid inbox files.

No file should be deleted or moved during the first implementation phase.

## Identity model

Use four distinct identities:

1. `reports.source_uid` identifies the logical report and survives database export.
2. `asset_uid` identifies one immutable physical file asset.
3. `raw_sha256` identifies the exact bytes and is the canonical storage key.
4. `text_sha256` identifies extracted text and is a duplicate/version signal only.

Do not use extracted-text hashes as physical filenames. Different PDF renderings can
have identical text, and scanned PDFs can have little or no extracted text. The
existing `reports.content_sha256` remains useful for duplicate detection and
compatibility, but the exact-byte SHA-256 becomes the storage authority.

## Proposed database contract

### `document_assets`

One row per unique byte stream.

- `asset_uid UUID PRIMARY KEY`
- `raw_sha256 CHAR(64) UNIQUE NOT NULL`
- `byte_size BIGINT NOT NULL`
- `media_type`, `extension`
- `storage_key UNIQUE NOT NULL`
- `validation_status`: `verified_pdf`, `invalid_format`, `corrupt`, `quarantined`
- `page_count`, `text_sha256`, `extractable_text_chars`
- `first_seen_at`, `first_seen_path`, `first_seen_run_uid`
- `validated_at`, `validator_name`, `validator_version`

### `report_asset_links`

Many-to-many association between logical reports and physical assets. This supports
revised PDFs, appendices, supplements, and the rare case in which the same file is
associated with more than one report row.

- `report_id REFERENCES reports(id)`
- `asset_uid REFERENCES document_assets(asset_uid)`
- `role`: `primary_report`, `revised_report`, `appendix`, `supplement`
- `is_primary BOOLEAN`
- `link_basis`: `raw_sha256`, `text_sha256`, `legacy_path`, `source_url`, `manual`
- `review_status`: `verified`, `provisional`, `rejected`, `superseded`
- `source_url`, `linked_at`, `linked_by`, `run_uid`
- `superseded_at`, `superseded_by_asset_uid`, `superseded_by_run_uid`

Enforce at most one active verified primary PDF per report. Do not delete historical
links; supersede them.

### `asset_derivatives`

One row per reproducible research artifact.

- `derivative_uid UUID PRIMARY KEY`
- `source_asset_uid REFERENCES document_assets(asset_uid)`
- `kind`: `structured_document`, `normalized_markdown`, `plain_text`,
  `retrieval_chunks`, `page_images`
- `format`, `storage_key`, `raw_sha256`, `byte_size`
- `recipe_name`, `recipe_version`, `configuration_sha256`, `schema_version`
- `status`, `created_at`, `error_message`

### `asset_reconciliation_runs`

One immutable audit record per inventory or apply run.

- `run_uid UUID PRIMARY KEY`
- start/end timestamps, mode (`inventory`, `dry_run`, `apply`, `verify`)
- code commit, actor, host, validator version
- database snapshot timestamp and selection scope
- inventory/proposal/summary manifest paths and SHA-256 digests
- aggregate counts and completion status

Every applied link or supersession references a run. The run manifests contain the
before state, proposed action, evidence, result, and any error for every report and
file examined.

### Compatibility

Keep `reports.file_hash`, `reports.content_sha256`, and `reports.pdf_storage_path`
during migration. Populate them from the verified primary asset where possible, but
make the new asset tables the authority after reconciliation. Deprecate the legacy
path only after application reads and tests use the new contract.

## Storage contract

```text
storage/
  assets/sha256/ab/cd/<raw_sha256>.pdf
  derivatives/<asset_uid>/<recipe_version>/document.json
  derivatives/<asset_uid>/<recipe_version>/document.md
  staging/uploads/
  staging/discovery/
  quarantine/non_pdf/
  quarantine/corrupt/
  reconciliation/runs/<run_uid>/
    inventory.jsonl
    proposals.jsonl
    results.jsonl
    summary.json
```

Rules:

- Canonical files are immutable and written atomically.
- Storage keys use raw SHA-256 with two directory shards; no report title or source
  filename is needed for identity.
- A database link is written only after signature, parser, size, and hash checks pass.
- Staging and quarantine are states with clear retention rules, not alternate
  canonical stores.
- `missing` is an inventory status, not a folder.
- Human-readable names remain metadata. A generated report manifest or `locate`
  command supplies convenient access without duplicating the source file.

## Deterministic reconciliation rules

Apply matches in this order:

1. Exact raw SHA-256 plus valid/readable PDF: automatically verified.
2. Exact unique extracted-text SHA-256 plus corroborating report metadata: propose a
   provisional version match; do not silently replace a different raw file.
3. Valid legacy `pdf_storage_path` with matching database raw hash: verified legacy
   link and copy proposal.
4. Source URL, original filename, report number, or normalized title: candidate only;
   requires review unless a downloaded file subsequently passes an exact hash check.
5. No deterministic evidence: remain unmatched. Never choose the nearest filename.

Validation requires all of the following:

- bytes begin with a PDF signature after permitted leading whitespace;
- PyMuPDF can open the document and enumerate at least one page;
- raw SHA-256 and byte size are computed from the stored bytes;
- extracted-text SHA-256 and character count are recorded when extraction succeeds;
- expected database hashes are compared and discrepancies are retained as findings;
- the destination is inside the configured storage root and is written atomically.

## Implementation phases and exit criteria

### Phase 0 — Preserve and freeze

- Back up the database and the entire current `storage/` tree.
- Record a checksum manifest before any copy, move, or database write.
- Correct documentation that currently describes stored PDFs as re-downloadable;
  the database stores metadata, not PDF bytes, and some rows have no source URL.

Exit: backups and the baseline manifest are readable and independently checksummed.

### Phase 1 — Add the asset ledger and inventory CLI

- Add the four tables, constraints, and a `report_pdf_inventory_v` view.
- Build one command with `inventory`, `locate`, `missing`, `reconcile --dry-run`,
  `reconcile --apply`, and `verify` subcommands.
- Scan all reports, including hidden/quarantined rows, and every configured storage
  root. Cache unchanged file fingerprints for speed, but require a raw hash before a
  link can be verified.
- Emit JSONL for agents, CSV for human review, and a compact JSON summary.

Exit: every database report and every local candidate has exactly one explicit
inventory status; repeated inventory runs are idempotent.

### Phase 2 — Consolidate known local files safely

- Start with the 26 exact raw-hash recovery matches already present locally.
- Copy, do not move, each verified file into the raw-hash asset store.
- Create asset and link rows in one database transaction per item or bounded batch.
- Re-read the destination and verify its hash before committing the link.
- Record all actions in the reconciliation run. Leave old copies untouched.
- Quarantine the 24 HTML files logically; do not treat them as PDFs or overwrite them
  until a verified replacement exists.

Exit: all deterministic local matches are linked; no applied action depends on a
filename-only match; a second dry run proposes no duplicate work.

### Phase 3 — Recover genuinely missing source files

For each unresolved report:

1. Check unmatched local candidates by exact raw and text hash.
2. Download from the stored PDF URL; if it is a landing page, resolve explicit PDF
   links using the existing download policy.
3. Validate before saving and compare with the historical raw/text hashes.
4. Classify outcomes as `verified`, `source_changed`, `source_unavailable`,
   `no_source_url`, `non_pdf_response`, or `manual_review`.
5. Put changed-but-plausible documents through version review; never overwrite the
   historical identity silently.

Exit: every report has either a verified primary asset or a specific unresolved
reason with next action and last-attempt timestamp.

### Phase 4 — Enforce the contract at ingestion

- Route manual uploads, discovery files, and backfills through one validation and
  asset-registration service.
- Update the existing backfill script to reject HTML/non-PDF responses before any
  save or database path update.
- Store a verified asset before starting summary or embedding work.
- Make queue cleanup conditional on a verified canonical asset and completed audit
  record.
- Add tests for HTML masquerading as PDF, corrupt PDFs, hash mismatch, duplicate
  bytes, multiple assets per report, idempotent retries, atomic writes, and dry-run
  non-mutation.

Exit: no ingestion path can create or link an unvalidated canonical PDF.

### Phase 5 — Add research derivatives

Recommended first outputs are structured JSON with page/block provenance and
normalized Markdown for direct reading. Retrieval chunks may live in PostgreSQL,
JSONL, or both, but every chunk must retain `report.source_uid`, `asset_uid`, page or
block anchors, source raw hash, and conversion recipe version.

Regenerate derivatives when the source asset or recipe version changes. Never edit
derived files in place or make them the only retained copy.

Exit: a derivative can always be traced to exact source bytes and reproduced with a
recorded converter/configuration version.

### Phase 6 — Retire legacy folders

- Generate a deletion proposal listing every legacy path, canonical destination,
  raw hash, linked report, and backup location.
- Require zero unclassified files and explicit human approval.
- Delete or archive only after restore testing and a final verification run.

Exit: staging folders contain only active work; canonical originals and derivatives
are backed up; all report/file relationships remain queryable.

## Agent operating contract

Add a short repository instruction for agents with these rules:

- Resolve files through the asset view or CLI by `report_id` or `source_uid`.
- Never infer report ownership from a filename or directory name.
- Never write directly to `storage/assets/`; use the asset service.
- Never delete or replace an original asset; create a new version and supersede the
  link after review.
- Cite `report.source_uid`, `asset_uid`, source raw SHA-256, and derivative recipe
  version in generated research artifacts.
- Run `verify` after any asset-affecting operation and retain the run UID.

Expected commands:

```bash
python -m scripts.pdf_assets inventory --all-reports
python -m scripts.pdf_assets locate --report-id 123
python -m scripts.pdf_assets missing --format csv
python -m scripts.pdf_assets reconcile --dry-run
python -m scripts.pdf_assets reconcile --apply --run-uid <reviewed-run-uid>
python -m scripts.pdf_assets verify --all-reports
```

Reviewed official-source replacements use a separate immutable proposal with
rendered title-page evidence:

```bash
python -m scripts.review_pdf_sources propose --recovery-run-uid <recovery-run-uid>
python -m scripts.review_pdf_sources apply --run-uid <reviewed-run-uid>
python -m scripts.pdf_assets verify --all-reports
```

The current unresolved queue can be refreshed atomically for human or agent work:

```bash
python -m scripts.pdf_assets missing --all-reports --format csv \
  --output exports/pdf-missing-current.csv
```

Manually obtained candidates use the same immutable review/apply boundary:

```bash
python -m scripts.review_pdf_sources propose-local \
  --report-id <report-id> --path storage/recovery/inbox/<candidate>.pdf
# If automation cannot confirm identity, visually review the rendered title page,
# then regenerate with --confirm-identity --reviewed-by <reviewer>.
python -m scripts.review_pdf_sources apply --run-uid <reviewed-run-uid>
python -m scripts.pdf_assets verify --all-reports
```

## Dashboard and acceptance metrics

Expose counts rather than relying on folder inspection:

- reports with a verified primary PDF / all reports;
- missing, invalid, changed-source, and manual-review counts;
- unlinked valid local assets and duplicate physical copies;
- last full verification time and run UID;
- derivative coverage by recipe version;
- files whose raw hash, size, parser status, or stored path changed unexpectedly.

The foundation is complete when every report is explicit—verified or unresolved with
a reason—every local file is classified, ingestion cannot bypass validation, and any
human or agent can deterministically locate the source and its derivatives from a
report ID or source UID.
