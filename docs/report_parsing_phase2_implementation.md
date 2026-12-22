# Report Parsing Phase 2: Implementation Proposal

Status: approved 2026-12-21. Code and tests are written; steps 1-3 of "Execution
sequence" are done. The migration ran and report 92 was test-parsed the same day  
Implements: "Phase 2: Parse ledger, service, and CLI" in
`docs/report_parsing_plan.md`. Where this proposal departs from that plan, it says
so under "Departures from the plan".

Nothing in this proposal touches the database or `storage/derivatives/` until the
stop points in "Execution sequence" are approved.

## 0. What the 2026-12-21 review changed

| Evidence | Change |
| --- | --- |
| Heading paths are wrong for 36,936 of 79,174 blocks, in 172 of 185 assets. `extract_blocks` slices the path by level number, so siblings nest under each other when levels are skipped. | Fix during the port, before any bundle is written (section 2) |
| At least 126 non-cover pages in 37 assets are scanned images. The 12 viewed were mostly agency response letters. 35 of those assets are graded `pass`, because the checks compare the parse with the PDF text layer, which lacks the same text. | Record them as `image_only_pages`, a separate signal from the grade (section 6) |
| The first text-layer rule would have rejected 4 usable reports over 8 scanned pages. | Rule replaced (section 6) |
| The database is reached through Neon's pooled endpoint, where a session-level advisory lock is not reliable. | Transaction-level lock and a lease (section 7) |
| Pinning Docling and docling-core leaves about 100 other packages free to change, including `docling-parse` and `torch`. | Full lockfile (section 3) |
| Converter warnings feed table grades, but the bundle did not keep them. | Add `conversion.json`, so everything except conversion can be redone (section 5) |

## 1. Process boundary

Two environments, with one owner for each concern:

| Concern | Environment | Owner |
| --- | --- | --- |
| Migration, enqueue, claim, retries, DB writes, ledger resolution, bundle finalization, `status`/`show`/`verify` | Project venv (SQLAlchemy, `models.py`) | `scripts.report_parsing` and `services.report_parsing` |
| Docling conversion, block/table/figure extraction from `DoclingDocument` | Frozen Docling env via `uv run --offline --no-project ...` | `services.report_parsing.converter_child` |

`work --drain` runs in the project venv and starts **one long-lived converter
child** (models load once). The two talk over newline-delimited JSON on
stdin/stdout:

```text
parent -> child  {"job": parse_uid, "pdf_path": ..., "raw_sha256": ..., "staging_dir": ...}
child  -> parent {"job": parse_uid, "status": "converted" | "error", "error_class": ..., ...}
```

The child has no database access and no ledger access. It re-hashes the PDF
before converting, writes only into the staging directory it was given, and
refuses to start unless the installed packages match the lockfile and the recipe and
model manifest hashes match the pinned values. The parent
restarts a crashed child and enforces a per-job timeout.

Why: there is one database code path (SQLAlchemy models), ledger resolution
reuses `services.pdf_assets`, Flask and the web app never import Docling, and
mocked tests replace the child with a fake that writes fixture files.

Child command (the lockfile pins every package, see section 3). `--isolated` matters:
without it, uv adds the packages of the Python it was started from.

```bash
uv run --offline --isolated --no-project --python 3.12 \
  --with-requirements requirements/docling-worker.lock \
  python -m services.report_parsing.converter_child
```

## 2. Module layout

```text
services/report_parsing/
  files.py            atomic file writes and hashing
  recipe.py           Recipe dataclass, PRODUCTION_RECIPE, approved config hash,
                      pinned versions, model-manifest pin and check
  quality.py          pilot-quality-v5-provisional: calculate_quality,
                      grade_asset, grade_table, QUALITY_THRESHOLDS, number and
                      token normalization (PyMuPDF only, no Docling)
  extract.py          blocks, tables, figures, page Markdown from a
                      DoclingDocument (child only; imports docling_core lazily)
  text_layer.py       image-only page detection (PyMuPDF, runs in the child)
  converter_child.py  Docling-env entry point
  converter.py        parent side: starts, times out, and restarts the child
  verification.py     database, bundle, and source checks behind `verify`
  bundle.py           staging, manifest, atomic finalize, verify_bundle
  jobs.py             enqueue proposals, claim, lease, retry policy
  service.py          parse one claimed job end to end
  resolve.py          report ID -> active asset -> current parse -> bundle
  pilot.py            unchanged behavior; imports the shared functions from
                      quality.py and extract.py so there is one implementation
  approval.py         unchanged
```

**Fixing heading paths.** `extract_blocks` must keep a stack of (level, text) and
drop every entry at the same or a deeper level before adding a heading. Today a
report reads `Why OIG Did This Audit > How OIG Did This Audit > What OIG Found`
when these are siblings. The block schema becomes `source-block-v2`. Docling's
output, the approved recipe hash and the grades are unaffected, since grading does
not use heading paths. One limit remains: Docling caps levels at 6, and about half of
all headings (5,982 of 11,797) sit at that cap, so deeper nesting under them appears
flat. Raising the cap would change the approved recipe, so it is not proposed here.

**Porting the quality checks.** The functions move out of `pilot.py` unchanged,
and `pilot.py` imports them back. All six v5 fixes from the handoff come with
them: rotated-page word coordinates, magnitude-only number matching, the
furniture layer and picture text, table quality from cell text, repeated
numbers reported but not graded, and the two-value minimum before a table fails.
An opt-in test recomputes quality from the validation run's saved
`document.json` files and requires identical asset and table grades to the
preserved `corpus-validation-grades.jsonl`. That proves the move changed
nothing.

## 3. Recipe and model pinning

- `PRODUCTION_RECIPE = Recipe(name="accurate-layout-text", ...)`, the same
  dataclass and `payload()` as the pilot, so the hash is reproduced, not copied.
- `RECIPE_VERSION = "docling-pdf-v1"` (also the bundle directory name).
- `APPROVED_CONFIGURATION_SHA256 = "259d8e04b83fa6e5279aa1a116b76cfabe69822d4a2fe5fb39c0f29281f10f59"`.
  A unit test asserts `PRODUCTION_RECIPE.payload("2.150.1")` hashes to it.
- The configuration hash covers the Docling version but not the other packages or
  the models. `requirements/docling-worker.lock` pins every package with hashes,
  starting from the versions that resolve today (docling-parse 7.26.0,
  docling-ibm-models 4.0.4, torch 2.15.0, PyMuPDF 1.26.6). The pilot recorded only
  the Docling and docling-core versions, so the byte comparison in section 10 is
  what shows this environment matches the approved one.
- The lockfile hash and `MODEL_MANIFEST_SHA256` are recorded on every parse.

**Model location (proposal).** The models go in `var/docling-models/docling-2.150.1/`, which is gitignored.
The path can be overridden with `REPORT_PARSING_MODELS_DIR`.

- Not `tmp/`, which is disposable.
- Not `storage/`, which holds reviewed data and is scanned and backed up as such.
- Not `models/`, because that directory would shadow `models.py`.

A `model-manifest.json` beside the models lists every file's path, SHA-256 and size.
Its own hash is pinned in `recipe.py`. The child refuses to run if they differ, and it
runs with `HF_HUB_OFFLINE=1`. The directory is populated once by copying
`tmp/report_parsing/docling-2.150.1/models` and generating the manifest.

## 4. Schema: `migrations/add_report_parsing.py`

The migration is additive and idempotent, written in the style of
`add_pdf_asset_model.py`, and it runs in one transaction. Matching models are
added to `models.py`.

### `asset_parses`

| Group | Columns |
| --- | --- |
| Identity | `id UUID PK` (the parse UID), `asset_id → document_assets(id) RESTRICT`, `source_raw_sha256` |
| Recipe | `recipe_name`, `recipe_version`, `configuration_sha256`, `quality_recipe`, `block_schema_version`, `document_sha256` |
| State | `status` (`pending`, `running`, `completed`, `failed`, `superseded`) |
| Outcome | `grade` (`pass`, `review`, `fail`; set if and only if completed), `grade_reasons JSONB`, `quality_summary JSONB`, `table_grade_counts JSONB`, `image_only_pages JSONB` |
| Fail decision | `fail_decision` (`accepted`, `rejected`), `fail_decided_by`, `fail_decided_at`, `fail_decision_note`. Used from Phase 3, but defined now so the view is final. |
| Provenance | `converter_version`, `converter_core_version`, `environment_lock_sha256`, `model_manifest_sha256`, `device`, `code_revision` |
| Bundle | `bundle_storage_key`, `manifest_sha256` |
| Counts | `page_count`, `block_count`, `table_count`, `figure_count`, `char_count` |
| Work | `request_run_uid`, `requested_by`, `requested_at`, `locked_by`, `lease_expires_at`, `attempt_count`, `max_attempts` (default 3), `started_at`, `completed_at`, `duration_seconds` |
| Error | `error_class`, `error_message` |

Constraints:

- `UNIQUE (asset_id, recipe_version)`, which is a stricter rule than the plan's
  (see "Departures from the plan"). `configuration_sha256` is still stored and
  checked against the pin.
- A partial unique index on `(asset_id, recipe_name) WHERE status <> 'superseded'`,
  so each asset has one current parse per recipe.
- CHECKs on `status`, `grade`, and `fail_decision`, and that `grade` is set
  exactly when `status = 'completed'`.
- An index on `(status, requested_at)` for claiming work.

`document_sha256` is the hash of `document.json`. Two parses with the same value have
identical block references, so citations carry over when only derived files change.

`error_class` values:

- **Permanent:** `no_text_layer`, `source_hash_mismatch`, `asset_not_verified`,
  `orphan_bundle`, `version_pin_mismatch`.
- **Transient:** `converter_crash`, `timeout`, `child_protocol`.

A permanent error fails the parse at once. A transient error returns the row to
`pending` until `max_attempts`.

### `asset_derivatives` (extended)

- `ADD COLUMN IF NOT EXISTS parse_id UUID REFERENCES asset_parses(id)`, `file_count INTEGER`.
- Drop and re-add `ck_asset_derivatives_kind` with the existing kinds plus
  `manifest`, `block_index`, `table_set`, `figure_set`, `page_markdown`,
  `quality_report`.
- A completed parse writes these rows in the same transaction that marks it
  completed: `manifest`, `structured_document` (`document.json`),
  `normalized_markdown` (`document.md`), `plain_text` (`document.txt`),
  `block_index`, `quality_report`, `table_set` (`tables/index.jsonl`),
  `figure_set` (`figures/index.jsonl`), `page_markdown` (`pages/`).
- File-set rows carry `file_count`. Per-member hashes live in the manifest.

### `report_parse_inventory_v`

The view has one row per report. It uses the same active-primary-link join as
`report_pdf_inventory_v`, then the current `docling-pdf-v1` parse of that asset.

| Status | Rule |
| --- | --- |
| `no_asset` | No active verified primary link with a `verified_pdf` asset |
| `not_enqueued` | Verified asset, no current parse row (**new; see "Departures from the plan"**) |
| `parse_pending` | Parse `pending` or `running` |
| `parse_failed` | Parse `failed` |
| `parse_review` | Completed with grade `fail` and no `fail_decision` |
| `ok` | Completed `pass`/`review`, or `fail` with a recorded decision |

Columns: report ID and source UID, `hidden`, `lifecycle_status`, asset UID, raw
SHA-256, parse UID, status, grade, table grade counts, error class, completed_at.

## 5. Bundle

```text
storage/derivatives/<asset_uid>/docling-pdf-v1/
  manifest.json  conversion.json  document.json  document.md  document.txt  blocks.jsonl  quality.json
  pages/0001.md ...
  tables/index.jsonl  tables/t0001.csv  tables/t0001.html  tables/t0001-p0004.png ...
  figures/index.jsonl  figures/f0001-p0004.png ...
```

Differences from the pilot's output:

- `tables/index.json` becomes `tables/index.jsonl`. Each line holds the table ID,
  pages, bbox, shape, grade, flags and metrics, plus member file names.
- Table files are renamed `tNNNN.*`, and an HTML export is added. Crops carry the page
  number (`-pNNNN`), because a table can span pages.
- `figures/`, `pages/*.md` and `document.txt` are new.
- `conversion.json` is new. It holds converter warnings, timing, memory and package
  versions.
- Review-page PNGs are dropped. Page images belong to the separate `page-png-v1`
  recipe in Phase 3.

`document.json` keeps image placeholders, as the pilot did. Figure images are
written as separate files.

**Rebuilding without converting.** Only `document.json` and `conversion.json` need
Docling's models. Blocks, Markdown, tables, figures and quality come from those two
files plus the source PDF; figure images are cropped from the PDF the way table
crops are. A later fix to any of them gets a new recipe version, built from the
existing `document.json` after checking its hash. The old bundle stays unchanged.
Phase 2 keeps the code split so this works; the command can wait until it is needed.

Write protocol:

1. **Stage.** The child writes into `storage/derivatives/.staging/<parse_uid>-a<attempt>/`.
   This is on the same filesystem, so the later rename is atomic.
2. **Check.** The parent checks that every expected member is present, that
   there are no unexpected files and no `.pdf`, and that the page Markdown count
   equals the asset's page count.
3. **Manifest.** The parent writes `manifest.json` (the fields the plan lists,
   including the parse UID) and fsyncs the files and directory.
4. **Finalize.** The staging directory is renamed to the final path only if the
   target does not exist. An existing bundle is never overwritten.
5. **Record.** The parse row is marked completed and the derivative rows are
   inserted in one database transaction.

Crash recovery:

- **Crash before the rename:** the staging directory is swept when the next
  worker starts.
- **Crash after the rename, before the commit:** on retry, a final bundle whose
  manifest names this parse UID and passes verification is adopted. Any other
  existing bundle is reported as `orphan_bundle`; the code never deletes it.

`manifest.json` and `conversion.json` include timing, so their hashes differ between
runs. The other members are deterministic.

## 6. Scanned pages

The baseline said every asset has a usable text layer. That is true per asset but not
per page. A page is **image-only** when it has fewer than 25 words, an image covers at
least half of it, and its 40 DPI render is more than 60% near-white. The last test
separates scanned documents from photo covers. Checked over all 185 assets:

- 148 pages in 49 assets match. In 12 of those assets the only match is the cover.
- The highest share in any asset is 33% (16 of 48 pages).
- Blank pages do not match.

Behavior:

- **Record and continue.** The parse completes, `image_only_pages` lists the pages,
  and `show`, `status` and later exports report them. The v5 grade is not changed, so
  results stay comparable with the approved validation run.
- **Fail** with `no_text_layer` only when more than half the pages are image-only or
  no page has any words. No current asset meets this.

The rule finds candidates and misses scanned pages with 25 or more words of real
header text, so the counts are a minimum. Reading these pages is a later OCR recipe
with its own approval (section 11). OCR text must stay labeled as OCR.

## 7. Worker and enqueue

**Enqueue:**

- `enqueue --asset-uid U | --report-id N | --all-assets --dry-run` resolves each
  target through the ledger (active verified primary link, `verified_pdf` asset).
  It writes `storage/reconciliation/runs/<run_uid>/parse-proposal.json` and a
  manifest with SHA-256, and makes no database writes.
- `enqueue --run-uid R` re-verifies the manifest, confirms each asset still has
  the same raw SHA-256 and link, and inserts `pending` rows with
  `ON CONFLICT DO NOTHING`. Rerunning is a no-op, and a shared asset gets one row.

**`work --drain`:**

- Each claim is one short transaction: take `pg_advisory_xact_lock`, stop if another
  row is `running` with an unexpired lease, return expired rows to `pending` (the
  attempt still counts), then claim the oldest row and set `lease_expires_at` past the
  job's timeout. This keeps the one-worker rule and works through a pooled connection.
- No transaction stays open during conversion, and there is no heartbeat thread.
- Completion checks that this worker still holds the lease. Staging directories
  without a live lease are swept.
- The source file is resolved through the same `services.pdf_assets` function
  `locate` uses. The worker confirms the asset UID and raw SHA-256 before
  sending the job.
- It stops when no claimable work remains. `--max-jobs` sets a cap.
  `--forever` is Phase 5.

**Errors.** `no_text_layer`, `source_hash_mismatch`, `asset_not_verified`,
`orphan_bundle` and `version_pin_mismatch` fail at once. Everything else (crash,
timeout, unreadable reply, converter error) is retried up to 3 attempts. A failed parse
is queued again only through a new reviewed `enqueue` run. If the environment or models
do not match their pins, `work` stops before claiming anything.

## 8. CLI additions (`scripts/report_parsing.py`)

| Command | Output |
| --- | --- |
| `status` | Counts by view status, parse grade, table grade, error class; last verify time |
| `enqueue ... --dry-run` / `--run-uid` | As in section 7 |
| `work --drain [--max-jobs N]` | Per-job JSON lines and a summary |
| `show --report-id N [--page P] [--block-ref R]` | Source UID, asset UID, raw SHA-256, parse UID, grade, bundle path, the page's Markdown file, and the blocks on that page with grades of any tables |
| `verify [--all-parses \| --report-id N \| --asset-uid U]` | Checks every completed parse: bundle exists; manifest hash matches the DB; every member's hash and size match; no extra or missing files; no `.pdf` anywhere under `storage/derivatives/`; manifest identity matches the DB; derivative rows match the manifest; source asset still verified. Also reports orphan bundles and stale staging. Non-zero exit on any failure. |

`show` is minimal here (resolution only). Phase 4 extends it.

## 9. Tests (`python -m unittest`, no Docling needed except the last)

- `test_report_parsing_recipe`: recipe hash equals the approved hash; a recipe
  change or version mismatch is refused; the model manifest check works.
- `test_report_parsing_quality`: the v5 cases (page count, dropped and added
  text, missing and unsupported numbers, degenerate table, rotated-page table
  regions, range and accounting-negative matching, repeated numbers not graded,
  the two-value minimum). Uses the fixtures the current pilot tests use.
- `test_report_parsing_extract`: sibling headings stay siblings when levels are
  skipped; a shallower heading resets the path; furniture never changes it.
- `test_report_parsing_bundle`: atomic finalize; interrupted write before and
  after the rename; modified, missing or extra member detected; a `.pdf` member
  rejected; no overwrite of an existing bundle; orphan adoption only on a
  matching parse UID.
- `test_report_parsing_text_layer`: a scanned page is recorded, blank, photo-cover
  and text pages are not, and a mostly scanned document fails (small PDFs generated
  with PyMuPDF).
- `test_report_parsing_jobs`: idempotent enqueue; one parse for a shared asset;
  dry-run manifest tamper detected; an expired lease is recovered; a worker that
  lost its lease cannot complete; transient retry up to `max_attempts`; permanent
  error not retried;
  a live lease excludes a second worker. Uses a fake child and the database
  setup the existing ledger tests use.
- `test_report_parsing_resolve`: report → parse only through the active link; a
  superseded link or changed asset resolves to no current parse; never by
  filename.
- `test_report_parsing_isolation`: a static test that no module imported by
  `app` imports `docling`. A parse run leaves the `reports` (including
  `hidden`, `lifecycle_status`, publication fields), `sections`, `blocks`,
  `chunks` and embedding rows unchanged.
- `test_report_parsing_docling_integration`: skipped unless
  `REPORT_PARSING_DOCLING_TESTS=1`. It parses one small fixture PDF through the
  real child and checks bundle verification, and checks quality-port equivalence
  against the validation run.

## 10. Execution sequence and stop points

1. Record the approved departures in `docs/report_parsing_plan.md`. Implement
   sections 2–9 with tests. No database or storage writes.
   Lint with pyflakes and run the full suite.
2. Create the lockfile, then `var/docling-models/` and its manifest (local, gitignored).
3. Run the ported extraction and quality code over the saved validation output, writing
   only to `tmp/`. Confirm grades match and heading paths are correct.
4. **STOP: ask to run the migration** against the real database. Afterward,
   confirm `scripts.pdf_assets verify --visible-only` still passes.
5. Choose the test asset (criteria below).
6. **STOP: ask before the first parse row.** Then run `enqueue --asset-uid U --dry-run`,
   show you the proposal, and apply only the run UID you approve.
7. **STOP: ask before the first `storage/derivatives/` write.** Then:
   - Snapshot counts and hashes of the protected tables.
   - Run `work --drain`, `verify --asset-uid U`, and `show --report-id N`.
   - Rerun `enqueue` and `work` to show nothing changes.
   - Compare with this asset's validation-run output: `document.json` byte for byte,
     grades exactly, and `blocks.jsonl` apart from the schema version and heading paths.
   - Re-check the snapshot and `pdf_assets verify`.
8. **STOP: ask to commit** the relevant files only. You push.

**Test asset criteria.** It must be one of the 15 pilot assets the reviewer saw. It
should be short (under about 30 pages), contain at least two tables, and be
linked to exactly one visible report. A `review` grade is preferred so the flag
path is exercised. If possible, choose one with a scanned response letter.

### Results of steps 1-3 (2026-12-21)

- Saved output for all 185 assets, rebuilt with the new code: asset grades (155 pass,
  30 review) and table grades and flags (1,431 pass, 222 review, 25 fail) are the same as
  the approved validation run. Markdown is byte-identical. Blocks differ only in heading
  paths and renamed fields; 36,936 heading paths changed and none are wrong.
- Two real reports (9 and 5 pages) went through the full worker against a throwaway
  local PostgreSQL. `document.json` and `document.md` are byte-identical to the
  validation run.
- The rebuilt derived files for the corpus are about 16,600 files and 0.8 GB.

### Results of steps 4-7 (2026-12-21)

- The migration ran on Neon. Row fingerprints of ten existing tables were unchanged.
- Test asset: `2d405084-6552-4f1a-bd04-52c989451786` (report 92, 23 pages, run
  `8ca1bef1-913c-499b-9a2b-497a51fc87ba`). It completed as `pass` with 3 tables flagged
  `review`, as in the validation run. `verify` passed, and rerunning `enqueue` and `work`
  changed no row or file.
- The comparison found that blocks, tables and figures were built from the converter's
  in-memory document, whose coordinates are not rounded, instead of from `document.json`.
  A rebuild would have differed in the coordinates (by less than 0.0001 pt). The worker
  now builds them from the saved file. Three reports, including 92, rebuild byte for byte
  in a throwaway database.
- With approval, report 92's first parse was deleted and redone with the fix as parse
  `8f71070a-d4ab-4e9c-bb90-4f90eab6710c`. It rebuilds byte for byte and verifies.

## Departures from the plan

1. **`UNIQUE (asset_id, recipe_version)`** instead of
   `(asset_id, recipe_version, configuration_sha256)`. The bundle path is named
   by recipe version alone, so two configurations under one version would
   collide. A configuration change requires a new recipe version.
2. **`not_enqueued` view status** for a verified asset with no parse row. The
   plan's statuses don't cover that case, and before the backfill it covers
   almost every report.
3. **Converter child process** instead of running the whole worker inside the
   Docling environment (section 1).
4. **`page-png-v1` page images are deferred to Phase 3**, as the plan's Phase 3
   says. The schema already allows them (`parse_id` NULL).
5. **`show` in Phase 2 is minimal.** The plan lists it in Phase 4.
6. **A scanned page no longer fails the whole parse.** The plan says to fail when a
   page has no usable text layer. That would reject otherwise good reports over a
   signature page or an agency letter (section 6).
7. **A lease replaces the heartbeat and session lock** (section 7).

## 11. What this foundation has to support next

None of this is Phase 2 work. It is listed because it affects how useful the site is,
and Phase 2 should not make it harder.

1. **AI extraction stops reading long reports early. Fix this before adding more
   reports.** `utils/ai_extraction.py` sends only the first 80,000 characters (50,000
   before 2025-08-11). 52 of 178 visible reports are longer, and 44 of those have lines
   that look like finding or recommendation headings after the cutoff. This is
   independent of parsing.
2. **Re-extraction needs versions.** Reprocessing deletes a report's findings and
   recreates them. Topic evidence points to findings with `ON DELETE RESTRICT`, which
   covers 152 reports, including 45 of the long visible ones, so reprocessing those will
   be refused by the database. Improved content should arrive as a proposed version,
   be compared with the current one, and be swapped in after review.
3. **Anchor before rewriting.** Current numbers are in good shape: of 1,714 numbers in
   stored findings and recommendations, 8 were not matched anywhere in the linked PDF. That
   shows the numbers exist in the source, not that each is used correctly. The main gap
   is likely missing content, not wrong content. Phase 4 anchoring will show which.
4. **OCR for the scanned pages**, as a separate recipe. The ones viewed were
   mostly agency responses, which say whether management agreed with each finding.
5. **The public site cannot read local bundles.** It reads the Neon database. Phase 4
   should store the anchored passage and page in the database, so a finding can show its
   source. All parsed text is about 17 MB, so storing every block is also feasible.
6. **Scheduled backup of `storage/`.** The source PDFs are on one machine, and at least
   one publisher URL has already drifted to a different report.

## Decisions needed

1. Record scanned pages and continue, instead of failing the parse (section 6).
2. Fix heading paths during the port (section 2).
3. Model location `var/docling-models/` and the lockfile (section 3).
4. The converter-child process split (section 1).
5. The remaining departures above.
