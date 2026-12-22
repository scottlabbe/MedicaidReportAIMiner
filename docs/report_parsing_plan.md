# Report Parsing and Research Corpus Plan

Status: Phase 0 approved and Phase 1 complete on 2026-12-17; Phase 2 complete
and all 185 verified assets parsed on 2026-12-21; Phase 4 source references
applied on 2026-12-22, corpus export still to do  
Baseline date: 2026-11-16; scope decisions updated 2026-11-18; pilot outcome
recorded 2026-12-17  
Scope: reproducible parsing of every verified source PDF, source-page references,
human review, and ingestion changes that keep future reports parsed  
Depends on: `docs/pdf_asset_foundation_plan.md` (this plan expands its Phase 5)

## Decisions for this version

1. **Do not rebuild or materially change embeddings yet.** Existing `sections`,
   `blocks`, `chunks`, embeddings, RAG behavior, and publication rules remain in
   place throughout this plan.
2. **Do not integrate the active research agent yet.** The corpus and reference
   contracts are built so that integration is possible later, after the pilot and
   corpus results are reviewed.
3. **Approve the converter through a visual pilot.** The pilot produces a small,
   static HTML review site under `tmp/`; it makes no database writes and writes
   nothing under `storage/`. Approved 2026-12-17; see "Pilot outcome".
4. **Keep parsing independent from retrieval.** Parsed blocks are source
   structure and citation units. Retrieval chunks and embeddings are later
   derivatives that can be redesigned from the approved parse.
5. **Prefer the smallest operational design.** Use one explicit, managed worker
   process and PostgreSQL for durable state. Do not spawn detached workers from a
   Flask request and do not introduce another queue or search service.

## Outcome

Every verified report can be traced through an explicit chain:

```text
report (source_uid)
  -> active primary asset link
    -> source PDF (asset_uid, raw SHA-256)
      -> approved parse (recipe and converter version)
        -> derivative bundle (JSON, Markdown, blocks, tables, figures, pages)
          -> source reference on a finding, recommendation, or objective
```

A reviewer can compare parsed content with the rendered source page. A person or
agent can resolve a finding to its supporting page and surrounding source text.
No relationship depends on a filename, directory name, or guess.

The source PDF remains the ground truth. Parsed output is a reproducible
navigation, validation, and future retrieval aid. It never replaces the source
and is never hand-edited.

## Explicitly deferred

The following are not part of the approved parsing work:

- replacing the current embedding pipeline;
- projecting Docling output into the existing `sections`, `blocks`, or `chunks`;
- re-embedding the corpus or changing vector indexes;
- changing the `ready` publication rule because of parse state;
- changing AI summary extraction to read Docling Markdown;
- connecting parsed blocks or source references to the active research-agent
  runtime;
- deleting the legacy parser or chunker.

After the parsed corpus and references are reviewed, these become separate
decisions with their own evaluation sets and rollback boundaries.

## Baseline

Measured read-only on 2026-11-16.

| Measure | Count |
| --- | ---: |
| Report rows (visible / hidden) | 209 (178 / 31) |
| Reports with a verified primary asset link | 200 |
| Reports with no asset link (all hidden) | 9 |
| Verified physical assets | 185 |
| Assets serving more than one report | 13 |
| Total pages (mean / max per asset) | 6,718 (36 / 246) |
| Assets with little or no extractable text | 0 |
| `asset_derivatives` rows | 0 |
| Reports with embeddings | 108 |
| `blocks` / `chunks` rows | 29,897 / 4,552 |
| Blocks typed as table or figure | 0 |
| `entity_anchors` rows | 0 |
| Findings / recommendations / objectives | 1,067 / 942 / 427 |
| Reports whose `file_hash` differs from the linked asset's raw hash | 32 |

Environment at measurement time: Python 3.12.8, Apple M4 Pro, 24 GB RAM,
584 GB free disk, PostgreSQL 16 with `vector` 0.8.0 and `pg_trgm`. Docling was
not installed. `docling==2.150.1` was the initial pilot candidate; the approved
recipe pins the exact version actually tested.

Current code facts that shape the plan:

1. The asset ledger and immutable content-addressed store exist.
2. `asset_derivatives` exists but is unused.
3. Current RAG blocks are PyMuPDF text blocks and do not distinguish tables or
   figures.
4. Nothing currently links extracted entities to source pages.
5. The 32 changed-source reports lack proof that stored summaries came from the
   PDF bytes now linked to them.
6. Ledger-first reads and registration must be complete before the parsing
   enqueue hook is enabled. In particular, a valid legacy path must not allow
   ingestion to return before asset registration.
7. Docling is too heavy and slow to run inside a Flask request.

## Design decisions

1. **Parse per asset, not per report.** Exact raw SHA-256 identifies the physical
   source. The 13 shared assets are parsed once.
2. **Docling JSON is the canonical structured parse.** Markdown, plain text,
   blocks, tables, and figures are generated from it.
3. **Parsed blocks are not embedding chunks.** A block keeps source structure,
   page, bounding box, heading path, and Docling reference. Future chunking may
   combine or split blocks without invalidating citations.
4. **OCR is off for v1, subject to the pilot.** Every current asset has a usable
   text layer. This avoids OCR substitutions, but it does not guarantee perfect
   text or numbers; quality checks compare the result with the PDF text layer and
   page image. A scanned or broken-text recipe is a later version.
5. **The pilot compares native-text behavior.** Test `do_ocr=False` with and
   without Docling's `force_backend_text` option. Select the configuration with
   the best reading order and numeric fidelity. (Pilot result: no difference;
   `force_backend_text=False` is frozen.)
6. **Recipes are frozen.** Converter, model versions, device, and every option are
   part of the configuration hash. A change creates a new version and bundle.
7. **Bundles are immutable and atomic.** Build in a temporary directory, hash
   every member into a manifest, then rename into place. Never overwrite an old
   bundle.
8. **One managed worker parses queued assets.** The web application only enqueues.
   Local development can explicitly run `work --drain`.
9. **Existing embeddings are untouched.** Parse completion neither rebuilds nor
   invalidates the current RAG data.
10. **Backfill never changes report visibility or lifecycle state.**

## Pilot recipe candidate

The pilot starts with the following candidate and freezes it only after visual
approval.

| Setting | Candidate | Reason |
| --- | --- | --- |
| Converter | exact Docling version pin | Reproducibility |
| `do_ocr` | `False` | Current corpus has text layers |
| `force_backend_text` | compare `False` and `True` | Validate native text fidelity and reading order |
| `do_table_structure` | `True`, cell matching on | Preserve table structure from source cells |
| Table mode | compare accurate and fast | Confirm whether extra cost improves this corpus |
| `heading_hierarchy_options` | compare enabled and disabled | Validate inferred section levels |
| `generate_picture_images` | `True`, `images_scale=2.0` | Figure and table crops for review |
| `generate_page_images` | `False` | Pages are rendered independently |
| Remote services | disabled | No report content leaves the machine |
| Models | prefetched and path pinned | Offline, repeatable runs |
| Device | compare CPU and MPS | Choose based on speed and reproducibility |

Page images use an independent recipe, `page-png-v1`: PyMuPDF renders each page
at 144 DPI. They can be regenerated without rerunning Docling.

The pilot confirms option names, provenance fields, Markdown page separation,
bounds coordinates, table export behavior, and output determinism before any
production recipe is frozen.

**Approved recipe:** `accurate-layout-text` on CPU: Docling 2.150.1,
docling-core 2.107.1, `do_ocr=False`, `force_backend_text=False`, accurate
table mode, heading hierarchy enabled, configuration SHA-256
`259d8e04b83fa6e5279aa1a116b76cfabe69822d4a2fe5fb39c0f29281f10f59`.

## Pilot review site

The pilot command writes a self-contained static review site:

```text
tmp/report_parsing/pilot/<pilot_uid>/
  index.html
  pilot.json
  decision-template.json
  assets/
    app.css
    app.js
  reports/<asset_uid>/
    index.html
    manifest.json
    document.md
    blocks.jsonl
    quality.json
    pages/*.png
    tables/*
    figures/*
```

The site requires no server and must work when `index.html` is opened locally.
It contains:

- a summary dashboard with sample coverage, runtime, warnings, and quality grades;
- filters for publisher, layout type, page count, table presence, and grade;
- one page per sampled asset with report metadata and exact source identity;
- page images beside parsed Markdown and source blocks;
- optional bounding-box overlays for the selected block, table, or figure;
- table CSV/HTML beside the page crop, with numeric fidelity results;
- side-by-side output for candidate recipe variations where they differ;
- a list of dropped, added, or reformatted numeric tokens by page;
- a concise approval checklist and a generated decision template.

The HTML site is a review aid, not the approval record. The reviewer records one
of `approved`, `approved_with_changes`, or `rejected` in
`decision-template.json`. When Phase 1 begins, the reviewed decision, pilot
summary, and their SHA-256 values are copied to
`storage/reconciliation/runs/<pilot_uid>/`; the large visual site remains
disposable under `tmp/`.

## Pilot outcome

Decision: `approved_with_changes`, recorded by the reviewer on 2026-12-17.

| Run | UID | Role |
| --- | --- | --- |
| Approved pilot | `20261215T151117Z-b94b3b64` | 15 assets, recipe comparisons; holds the decision record |
| Corpus validation | `20261217T033116Z-f1398526` | All 185 verified assets, approved recipe, tmp-only |

Pilot findings (15 assets, 1,022 pages):

- Repeat runs were identical in text, structure, and tables.
- CPU and MPS produced identical output. MPS was about 12% faster, but CPU is
  frozen for portability.
- Fast table mode was about 40% faster, but passing comparison tables fell from
  67/69 to 56/69, so accurate mode is kept.
- `force_backend_text` made no difference. Disabling heading hierarchy flattens
  every heading to level 1.

Corpus validation (185 assets, 6,718 pages, quality recipe
`pilot-quality-v5-provisional`):

| Measure | Result |
| --- | --- |
| Conversion failures / page-count mismatches | 0 / 0 |
| Asset grades | 155 pass, 30 review, 0 fail |
| Table grades | 1,431 pass, 222 review, 25 fail |
| Median text / number recall | 99.9% / 99.8% |
| Lowest number support | 98.7% |
| Runtime | 38.5 min on CPU, median 0.29 s/page, peak 6.0 GB |
| Pilot output on disk | 1.2 GB including review page images |

The reviewer inspected the 30 review-graded reports and accepted them for
research use. Table-by-table visual review was waived on three conditions: table
grades are stored with every table; any process that uses table values skips or
verifies review/fail tables; and a parsed number is verified on the PDF page
before it changes a stored finding, recommendation, or objective.

Learnings carried forward:

1. Superscript footnote markers merge into adjacent numbers in both the PDF
   text layer (`$26` + `3` read as `263`) and the parse (`25, 26, 27` read as
   `252627`). Line-wrapped identifiers lose their hyphen (`2023-008` becomes
   `2023008`). Anchoring must tolerate both (see "Source anchoring").
2. Five assets have rotated (landscape) pages. PDF word coordinates must be
   transformed into displayed page space before comparing them with Docling
   bounding boxes.
3. Docling puts page headers and footers in the furniture layer and picture text
   under pictures. Quality checks must include both, or recall is understated.
4. Table Markdown repeats merged cells and captions, so table quality uses cell
   text, not Markdown.
5. Remaining failed tables are mostly small irregular tables or tables whose
   structure the converter discarded. They are tagged, not corrected.
6. Quality can be recomputed from saved `document.json` without reparsing
   (`scripts.report_parsing rescore`), so threshold changes do not require
   conversion.

## Production derivative bundle

```text
storage/derivatives/<asset_uid>/docling-pdf-v1/
  manifest.json
  document.json
  document.md
  document.txt
  blocks.jsonl
  quality.json
  pages/0001.md
  tables/index.jsonl
  tables/t0001.csv
  tables/t0001.html
  tables/t0001-p0004.png
  conversion.json
  figures/index.jsonl
  figures/f0001-p0004.png
storage/derivatives/<asset_uid>/page-png-v1/
  manifest.json
  pages/0001.png
```

Retrieval chunks are deliberately absent. They will be generated under a
separate, later chunking recipe after retrieval design is approved.

No file under `storage/derivatives/` may use a `.pdf` extension because asset
inventory scans `storage/` for PDF candidates.

`manifest.json` records:

- `asset_uid`, source raw SHA-256, byte size, and page count;
- parse UID, recipe name/version, and configuration SHA-256;
- converter and model versions, device, code revision, and timestamps;
- every bundle member's relative path, SHA-256, and byte size;
- counts of pages, blocks, tables, figures, and characters;
- the quality grade and quality-recipe version.

The manifest itself is hashed and that hash is stored in the database. Report
identity is absent from the asset bundle; database links say which logical
reports use it.

Each line of `blocks.jsonl` follows a versioned schema such as:

```json
{"block_ref":"#/texts/41","index":57,"label":"section_header",
 "level":2,"page":12,"page_end":12,
 "bbox":[72.0,540.2,540.0,562.8],"bbox_origin":"bottom_left",
 "heading_path":["Findings","Finding 2: Unsupported Payments"],
 "text":"...","text_sha256":"...","table_id":null,"figure_id":null}
```

## Source reference contract

The durable citation unit is:

```text
asset_uid + parse_uid + block_ref + page [+ bbox]
```

For people it is rendered as:

```text
<report source_uid> p.<page> <block_ref>
```

The CLI resolves that reference to the source asset, page image, block text, and
surrounding blocks. `parse_uid` is included so a reference never silently moves
when a new recipe becomes current.

## Database contract

Use one additive, idempotent migration, `migrations/add_report_parsing.py`.

### `asset_parses` (new)

One row per asset and parse recipe. It is the durable work item and bundle record.

- `id UUID PRIMARY KEY`, `asset_id REFERENCES document_assets(id)`;
- source raw SHA-256, recipe name/version, configuration SHA-256;
- status: `pending`, `running`, `completed`, `failed`, `superseded`;
- one current parse per asset and recipe name;
- quality grade: `pass`, `review`, `fail`, plus versioned quality JSON;
- converter/model versions, device, code revision;
- bundle storage key and manifest SHA-256;
- page, block, table, figure, and character counts;
- `image_only_pages`: scanned pages, recorded separately from the grade;
- request, lock, lease, attempt, timing, and error fields;
- unique `(asset_id, recipe_version)`. A configuration change needs a new recipe
  version, because the bundle path is named by recipe version.

Retries update the same work item and increment `attempt_count`. A recipe or
configuration change creates a new row rather than mutating a completed parse.

### `asset_derivatives` (extended)

- Add nullable `parse_id REFERENCES asset_parses(id)` and `file_count`.
- Extend kinds with `manifest`, `block_index`, `table_set`, `figure_set`,
  `page_markdown`, and `quality_report`.
- Docling derivatives reference their parse.
- Independent page images use recipe `page-png-v1` and may have `parse_id=NULL`;
  their source asset, configuration, hashes, and manifest remain explicit.
- File sets point to an index whose members carry individual hashes.

### `entity_anchors` (extended later in this plan)

Existing chunk anchors remain untouched. Add nullable source-reference fields:

- `asset_id`, `parse_id`, `block_ref`, `page_end`, `bbox`;
- `candidates JSONB`, `numbers_supported`, `anchor_recipe`, `anchored_at`.

New source anchors use the entity's `source_uid` as `entity_id`. They do not
require a row in the existing `blocks` or `chunks` tables.

### `reports` (small provenance addition)

- `summary_source_asset_id` records the asset used for a new summary extraction.
- `summary_source_text_sha256` records the extracted text supplied to the model.
- Historical rows remain `NULL` unless provenance can be proven.

Do not add `projection_parse_id` yet; no parse is projected into RAG tables in
this plan.

### `report_parse_inventory_v` (new)

One row per report with one status:

| Status | Meaning |
| --- | --- |
| `no_asset` | No verified primary asset; nothing to parse |
| `not_enqueued` | Verified asset with no parse row |
| `parse_pending` | Asset parse is queued or running |
| `parse_failed` | Parse failed; error recorded |
| `parse_review` | Parse completed with a `fail` grade and needs a recorded decision |
| `ok` | Current asset has a current `pass` or `review` parse, or a `fail` parse with a recorded decision |

This status is operational visibility only. It does not change report
publication or current embedding status.

## Quality gates

Quality is computed per asset and stored in `quality.json` and the parse row.
The pilot establishes thresholds from observed distributions.

| Check | Method | Gate behavior |
| --- | --- | --- |
| Page count | Docling pages vs. asset page count | Any difference fails |
| Text coverage | Normalized PDF-layer tokens recovered by parsed page | Low recall reviews/fails |
| Added text | Parsed tokens absent from normalized PDF-layer text | Low precision reviews/fails |
| Number recall | Source amounts, percentages, dates, and counts recovered | Below 98% reviews |
| Number support | Share of parsed numbers present anywhere on their source page | Below 99.5% reviews; below 97% fails |
| Number repetition | Parsed numbers repeated more often than on the page | Informational only |
| Table coverage | Source-region numbers represented in each detected table | Any missing reviews; below 90% with at least 2 missing fails the table |
| Table support | Table numbers present in the source region | Any unsupported reviews; below 90% with at least 2 unsupported fails the table |
| Table shape | Rows, columns, empty-cell share, converter warnings | Degenerate or mostly empty tables review; discarded structure fails the table |
| Confidence | Available Docling layout/parse grades | Poor grade reviews |

A failed table makes its asset `review`, not `fail`. An asset fails only on a
page-count mismatch or low number support. The approved thresholds are recorded
in the decision record as `pilot-quality-v5-provisional`.

**Review policy.** `pass` and `review` parses are accepted, with grades and flags
stored on the parse and on every table. Only a `fail` parse needs a recorded
human decision. Parsed output is never hand-edited: if a table must be corrected
for a specific use, the correction is a separate record keyed by asset UID,
parse UID, and table ID, and the parse stays unchanged.

Token comparison normalizes only presentation differences that cannot change
meaning, such as thousands separators, currency symbols, dash variants, and
accounting parentheses. Numbers are compared by magnitude, keeping a percent
sign. The raw tokens and normalization rule are retained in the quality output.

Automated checks cannot prove correct table cell alignment. The pilot waived
table-by-table visual review under the conditions in "Pilot outcome". Production
review queues show the page crop beside CSV/HTML for flagged tables, for use
when a consumer needs to verify a specific table.

## Source anchoring and validation

Anchoring is useful before re-embedding and therefore does not depend on semantic
search. It runs after the parsed corpus is reviewed.

Candidate blocks are ranked within one report using:

1. exact and normalized amounts, percentages, dates, and counts, tolerating
   a trailing footnote digit merged into an amount, run-together superscript
   markers, and identifiers that lost a hyphen at a line break;
2. lexical token overlap and phrase matches;
3. heading and nearby-block context.

Each result stores the best source reference, confidence, method, and runner-up
candidates. Low-confidence entities remain explicitly unanchored. Nothing is
auto-corrected and no finding or recommendation text is changed.

The validation output lists:

- entities without a sufficiently supported reference;
- structured amounts that appear nowhere in the linked source;
- reports whose stored entities are poorly supported by a changed-source PDF;
- per-report and corpus-wide support rates.

Semantic matching may be evaluated later using newly designed embeddings. It is
not necessary to approve or build the source-reference layer.

## Generated report-oriented corpus

`export-corpus` writes outside `storage/` so PDF symlinks cannot be mistaken for
asset candidates:

```text
exports/report-corpus/
  CATALOG.md
  catalog.jsonl
  catalog.csv
  by-report/<report_id>-<source_uid>/
    report.json
    findings.jsonl
    recommendations.jsonl
    objectives.jsonl
    source/       -> approved derivative bundle
    pages/        -> page-png-v1 pages
    source.pdf    -> canonical asset
```

`exports/` is generated and gitignored. The catalog, not the directory name, is
the authority. The tree can be deleted and regenerated.

## Ingestion integration

Before enabling the parse enqueue hook:

1. resolve source bytes ledger-first;
2. remove any early return that can skip asset registration;
3. verify every ingestion/reprocess path reaches `register_report_pdf`;
4. keep legacy path fallback read-only and temporary.

Items 1-4 were completed in Phase 1. The legacy fallback can be removed once no
visible report lacks an active link (already true) and the hidden exceptions are
either linked or deleted by a reviewed decision.

Flow for a new report after the hook is enabled:

```text
1. Validate bytes; register asset and report link
2. Enqueue parse for the asset in the same database transaction
3. Continue current summary and embedding pipelines unchanged
4. Return using current report status behavior
5. Managed worker parses and quality-checks the asset asynchronously
6. Parse status becomes pass, review, or fail without changing publication
```

The parsing worker is an explicit process:

```bash
python -m scripts.report_parsing work --drain      # local/backfill
python -m scripts.report_parsing work --forever    # managed worker
```

It claims rows with `FOR UPDATE SKIP LOCKED`, heartbeats, recovers stale claims,
and retries bounded transient failures. A PostgreSQL advisory lock limits the
initial deployment to one worker. Flask never imports Docling or starts a
detached subprocess.

Keep Docling in a dedicated, frozen worker environment or dependency group so
the web application does not need to load Torch or model packages.

## CLI

```bash
python -m scripts.report_parsing pilot --output tmp/report_parsing/pilot
python -m scripts.report_parsing pilot-verify --pilot-uid <pilot-uid>
python -m scripts.report_parsing rescore <pilot-uid>        # recompute quality from saved Docling JSON
python -m scripts.report_parsing status
python -m scripts.report_parsing enqueue --all-assets --dry-run
python -m scripts.report_parsing enqueue --run-uid <reviewed-run-uid>
python -m scripts.report_parsing work --drain
python -m scripts.report_parsing review-queue --format html
python -m scripts.report_parsing anchor --all-reports --dry-run
python -m scripts.report_parsing anchor --run-uid <reviewed-run-uid>
python -m scripts.report_parsing export-corpus
python -m scripts.report_parsing show --report-id 123 --page 12
python -m scripts.report_parsing verify --all-reports
```

Bulk parse and anchor operations follow the repository's dry-run-then-apply rule.
Only an explicitly reviewed run UID is applied.

## Phases and exit criteria

### Phase 0: Visual pilot and approval

- Install Docling in a throwaway, isolated environment and prefetch models.
- Select about 15 assets through the ledger: longest documents, table-heavy state
  audits, federal OIG and GAO reports, a one-page report, multi-column layouts,
  and three changed-source assets.
- Compare the candidate recipe variations listed above.
- Measure time, memory, determinism, text/number fidelity, headings, tables, and
  figures.
- Generate the static HTML review site and decision template.
- Perform visual review of every sampled table and every flagged page.
- Run the approved recipe over every verified asset in `tmp/` and review the
  grade distribution.

Exit: the reviewer explicitly approves a frozen recipe and quality thresholds,
or the pilot records why Docling is rejected. No production schema, database, or
storage writes occur before this decision.

Status: complete. Approved with changes on 2026-12-17; table-by-table review
waived with conditions; corpus validation run complete. See "Pilot outcome".

### Phase 1: Finish prerequisites

- Preserve the approved decision record, the pilot summary, and the corpus
  validation summary, with their SHA-256 values, under
  `storage/reconciliation/runs/20261215T151117Z-b94b3b64/`. This is the first
  write outside `tmp/`.
- Make source resolution ledger-first.
- Remove the ingestion registration bypass.
- Verify all existing ingestion and reprocess paths register assets.
- Add regression tests for those paths.

Exit: no ingestion path can use a PDF without resolving or registering its asset;
the pilot approval is durable; `python -m scripts.pdf_assets verify
--visible-only` passes, and `verify --all-reports` reports only the nine
hidden/excluded reports that the reviewed recovery policy leaves unresolved
(26, 68, 82, 94, 117, 185, 192, 193, 194; see `docs/pdf_recovery_next_steps.md`).

Status: complete on 2026-12-17.

- The approval is preserved in
  `storage/reconciliation/runs/20261215T151117Z-b94b3b64/` by
  `scripts.report_parsing preserve-approval` (manifest SHA-256
  `491e94a72667318438ca64f660de5ef6b2c376ccf394e996fda523e7849cdd95`). It holds
  the decision, both run summaries, both `pilot.json` files, and a per-asset grade
  list for the 185 validation assets. `scripts.report_parsing pilot-verify
  --pilot-uid 20261215T151117Z-b94b3b64` checks it.
- `services.pdf_assets.resolution.resolve_report_pdf` reads the active primary
  asset and checks its raw SHA-256; a missing or altered asset is an error, not a
  fallback. Historical paths are read only for reports with no active link.
  `utils.pdf_storage.load_pdf_bytes` and `has_stored_pdf` use it.
- `IngestionService._ensure_pdf_stored` no longer returns early for reports with
  a legacy file. It runs before any pipeline and registers only bytes that equal
  the active asset or, for an unlinked report, the report's recorded raw
  SHA-256. Anything else raises `AssetVersionConflict` before any write: a
  processing request fails without quarantining the report, and a duplicate
  upload is skipped with a warning. Ingestion fails if the asset ledger tables
  are missing.
- Reprocessing (single and batch) passes `target_report_id`. The 32
  changed-source reports have registered assets whose hashes differ from the
  hashes recorded at first ingestion, so matching them by hash or URL could
  miss the report or pick the wrong one.
- `complete_missing_pipelines` uses the same guard. `scripts/backfill_pdf_storage.py`
  registers only exact raw-hash downloads, holds same-text downloads for review,
  and leaves unregistered local files to reconciliation. The unused
  `save_pdf_bytes` writer to `storage/pdfs/` was removed.
- Regression tests: `tests/test_ingestion_asset_registration.py` and
  `tests/test_report_parsing_approval.py`. A static test fails if code outside
  registration sets `pdf_storage_path`.

### Phase 2: Parse ledger, service, and CLI

- Add the migration, models, parse service, bundle writer, quality service,
  resolver, verification, and CLI.
- Port the pilot's quality checks (`pilot-quality-v5-provisional`) into the
  quality service, including the rotated-page and number-normalization fixes.
- Store table grades and flags in `tables/index.jsonl` and the parse quality.
- Record scanned pages and continue. Fail with `no_text_layer` only when more than
  half the pages are scanned or no page has any words.
- Use mocked converter tests plus one opt-in real-Docling integration test.
- Keep the service disconnected from ingestion.
- Follow `docs/report_parsing_phase2_implementation.md`, approved 2026-12-21. Its
  "Departures from the plan" section lists every change to this document.

Exit: one reviewed test asset can be parsed, verified, resolved from a report ID,
and rerun idempotently without changing existing report, RAG, or visibility data.

### Phase 3: Corpus backfill and review

- Dry-run and review a parse proposal for all verified assets.
- Apply only the reviewed run UID.
- Render page images and generate the HTML review queue for review/fail grades.
- Accept `review` parses with their flags stored; record a human decision for
  every `fail` parse.
- Confirm the grade distribution matches the corpus validation run.

Exit: every verified asset has a `pass` or `review` parse, or a `fail` parse with
an explicit recorded reason; bundle verification passes; existing embeddings and
report states are unchanged.

Result, 2026-12-21 (run `c3656185-bace-405b-aa7d-1365a2975c6d`): all 185 assets parsed
on the first attempt. Every `document.json` hash, asset grade (155 pass, 30 review, 0
fail) and table grade (1,431 pass, 222 review, 25 fail) equals the validation run.
`verify --all-parses` passed and existing data was unchanged. No parse needs a recorded
decision, so page images and the HTML review queue wait until something needs them.

### Phase 4: Corpus export and source references

- Add `export-corpus`, `show`, and the extended `locate` output.
- Run lexical/numeric anchoring as a dry run and review its HTML queue.
- Apply reviewed anchors without editing entities.
- Backfill summary source provenance only where exact hashes prove it.
- Add parsed-derivative rules to `AGENTS.md` and a corpus guide.

Exit: an agent given a report ID can reach Markdown, tables, and a source page;
each entity is referenced or explicitly unanchored; the changed-source reports
have support rates and review decisions.

Source reference result, 2026-12-22 (run `eae5d03e-f76b-4b6c-9f38-909f39feadbf`, recipe
`lexical-anchor-v1`): 2,366 entities in the parsed reports were matched, 2,072 strong,
212 likely and 82 unanchored. The 70 entities without an anchor row belong to reports
with no parse. Every saved row equals the reviewed proposal, `verify --all-parses`
reports no anchor problems, and existing data was unchanged.

- Scores measure lexical support, not truth. Matched against an unrelated report, 0.5%
  of entities scored as strong. In a hand-read sample of 28 strong matches, 26 cited a
  correct passage and 2 were partly right.
- `entity_anchors` also stores `anchor_status`, `supporting`, `quantities`,
  `entity_text_sha256` and `anchor_run_uid`. Only locations and an excerpt of at most
  300 characters go to the database.
- No HTML queue was built; the run summary lists the weakest reports instead.
- Content to correct: report 105 gives 8,680 of 32,836 as 5.2% (the source says 26.4%);
  report 52 cites 1,366 zero-filled claims, which the parsed text does not contain;
  report 38 is linked to a one-page fact sheet rather than the full audit.

### Phase 5: Future-report parsing

- Add the idempotent enqueue hook after asset registration.
- Deploy the managed parsing worker.
- Show parse status and review counts in the existing admin UI.
- Exercise upload, queue, RAG upload, reprocess, and recovery paths.

Exit: every new verified asset receives one parse work item automatically; parse
failure is visible and retryable; existing ingestion, embeddings, publication,
and research-agent behavior remain unchanged.

### Deferred follow-on decisions

After the corpus and reference quality are understood:

1. Design chunking from approved source blocks and compare retrieval on a fixed
   evaluation set.
2. Decide whether and how to re-embed the corpus.
3. Add an explicit parse/projection publication invariant only if embeddings are
   cut over to the new parse.
4. Integrate source references into the research-agent queries, evidence model,
   writer, and citation validator.
5. Evaluate Docling Markdown as summary-extraction input against the anchored
   baseline.
6. Remove legacy parsing only after the replacement is proven and deployed.

## Tests

New parsing tests cover:

- frozen recipe configuration hash;
- atomic bundle writes and interrupted-write cleanup;
- detection of modified, missing, or extra bundle files;
- idempotent enqueue and one parse for a shared asset;
- bounded retries and stale-worker recovery;
- page-count, dropped-text, added-text, missing-number, unsupported-number, and
  degenerate-table quality failures;
- rotated-page table regions, range and accounting-negative number matching,
  repeated numbers not graded, and the two-value minimum before a table fails;
- page-image recipe provenance independent of Docling parse provenance;
- report resolution only through the ledger;
- no `.pdf` files in derivative bundles;
- no corpus-export PDFs under the scanned `storage/` root;
- no changes to `sections`, `blocks`, `chunks`, embeddings, `hidden`,
  `lifecycle_status`, or publication status during parse/backfill;
- source references retain exact asset and parse identity;
- verification fails for each broken invariant.

The real Docling integration test is skipped unless explicitly enabled.

## Agent operating contract additions

After Phase 4:

- Resolve parsed content through `scripts.report_parsing show`, the corpus
  catalog, or the extended asset locator; never infer ownership from a path.
- Do not write to `storage/derivatives/`; use `services.report_parsing`.
- Never edit a derivative. Change the recipe version and regenerate.
- Check a table's grade before using its values. Skip or verify `review` and
  `fail` tables against the page.
- Treat `exports/report-corpus/` as disposable generated output.
- Treat parsed text as a pointer. Verify material numbers on the page image or
  PDF text layer before presenting them as facts.
- Cite report source UID, asset UID, source raw SHA-256, parse UID, and page/block
  reference in durable research artifacts.
- Run parsing verification after any parse, anchor, or asset-link change.

## Risks

| Risk | Mitigation |
| --- | --- |
| Table extraction is poor | Table grades and flags are stored with every table; consumers skip or verify flagged tables; queue shows crops beside exports; version a fallback recipe if needed |
| Text-layer characters are wrong | Compare native-text modes; track token and number precision/recall; use a separate broken-text recipe later |
| Output differs by device or run | Test determinism; pin versions, models, device, and configuration |
| Worker dependencies destabilize the web app | Dedicated frozen worker environment; Flask never imports Docling |
| A parse fails | Record the failure and permit retry; do not change current publication or embeddings |
| Backfill changes user-visible state | Parse-only transactions plus tests asserting reports and RAG rows are unchanged |
| Corpus export pollutes asset inventory | Export outside `storage/`; verify inventory counts before and after export |
| Page images consume disk | Render at 144 DPI; measure pilot size before backfill |
| Derivatives exist only locally | They are reproducible; include production derivatives and manifests in storage backup |

## Approval and acceptance metrics

The pilot approval page and production status report show:

- sample coverage by document type and layout;
- runtime and peak memory per page;
- deterministic/non-deterministic output counts;
- text and numeric precision/recall distributions;
- table count, table grades, and flagged pages;
- assets parsed by recipe version and pass/review/fail counts;
- entities referenced, unanchored, and awaiting review;
- last full verification time and run UID.

This parsing plan is complete when every verified asset has an approved parse or
recorded exception, derivatives trace to exact source bytes, references resolve
to immutable parse/page/block identities, future assets are queued automatically,
and none of this work has altered the existing embeddings or research-agent
behavior.
