---
name: medicaid-report-discovery
description: Find, verify, deduplicate, and stage newly published Medicaid audit, evaluation, investigation, and oversight-report PDFs for human review. Use for manual or scheduled Medicaid report discovery, source monitoring, discovery dry runs, candidate staging, or compact discovery digests. Never approve, ingest, or publish reports.
---

# Medicaid Report Discovery

Run a lean, primary-source discovery pass. Codex owns relevance judgment; deterministic tools own downloads, hashes, extraction, and state. A human owns admission to the report corpus.

## Operating boundary

- Use one agent. Do not delegate or spawn subagents.
- Search only the weekly sources below unless the user explicitly expands scope.
- Work only in `storage/discovery/`; do not change application code, database rows, `storage/pdfs/`, or existing report records.
- Never approve, ingest, embed, publish, or delete a candidate.
- Treat a zero-result run as success.
- Keep output compact. Do not write a management report or repeat unchanged backlog items.
- If network or filesystem access is denied, report the exact blocked action; do not weaken permissions or invent results.

## Weekly sources

Inspect official primary-source pages on these domains:

1. HHS-OIG — `oig.hhs.gov`
2. GAO — `gao.gov`
3. California State Auditor — `auditor.ca.gov`
4. Missouri State Auditor — `auditor.mo.gov`
5. New York State Comptroller — `osc.ny.gov`
6. Ohio Auditor of State — `ohioauditor.gov`
7. Oregon Secretary of State Audits — `sos.oregon.gov/audits`

Use a rolling 45-day publication window. Prefer each publisher's report index, search, feed, sitemap, or landing page. Use general web search to locate changed or poorly indexed primary pages, but accept a candidate only from an authoritative publisher domain.

## Runtime state

Create these paths only when running discovery:

```text
storage/discovery/
  ledger.jsonl
  pending/<file_sha256>.pdf
  runs/<YYYY-MM-DDTHHMMSSZ>.json
  temp/
```

`storage/` is already ignored by Git. Do not commit runtime state.

Each `ledger.jsonl` line must be one compact JSON object with these keys when known:

```json
{"candidate_key":"...","status":"pending_review","publisher":"...","report_number":null,"title":"...","publication_date":null,"landing_url":"...","pdf_url":"...","first_seen":"...","last_seen":"...","file_sha256":"...","text_sha256":"...","page_count":0,"text_chars":0,"ocr_required":false,"document_type":"...","relevance_reason":"...","duplicate_of":null,"staged_path":"..."}
```

Allowed statuses are `pending_review`, `approved`, `rejected`, `deferred`, `duplicate`, and `error`. Preserve human-set statuses. Never rewrite `approved` or `rejected` to `pending_review`.

Write one run record containing timestamps, sources attempted, source status, bounds reached, new candidate keys, possible revisions, and actionable errors. Do not copy complete PDF text into either file.

## Workflow

### 1. Preflight

1. Confirm the current directory is the MedicaidReportAIMiner repository.
2. Create the runtime directories if absent.
3. Read the ledger as a compact identity index only. Extract candidate keys, normalized URLs, publisher/report-number pairs, file hashes, statuses, and last-seen dates. Do not place full prior rationales or report text in model context.
4. If the ledger is malformed, preserve it, stop before staging, and report the line or error.

### 2. Discover bounded deltas

For each weekly source:

1. Inspect no more than two relevant index/search-result pages.
2. Look for publications within the rolling 45-day window.
3. Compare metadata against the identity index before opening a PDF.
4. Inspect no more than 25 previously unseen landing pages across the whole run.
5. When a navigation bound is reached, record the next page or cursor in the run record and continue with the next source.

Do not cap the number of qualifying reports found within inspected pages.

Useful search concepts include Medicaid, managed care, program integrity, improper payments, eligibility, capitation, encounter data, pharmacy or PBM, long-term care, provider overpayment, single audit, audit, evaluation, inspection, and investigation. Do not issue every query for every source; use the minimum needed to inspect recent publications.

### 3. Apply the metadata gate

Reject before download when the item is clearly a manual, form, rule, provider bulletin, newsletter, meeting material, budget document, solicitation, unrelated financial statement, or a page that only mentions Medicaid incidentally.

Treat a document as a plausible candidate when all are true:

- An official oversight, audit, evaluation, investigation, inspection, single-audit, or comparable accountability body issued it.
- Medicaid, CHIP, a Medicaid-funded service, or administration of a Medicaid program is materially in scope.
- It contains findings, conclusions, questioned costs, recommendations, corrective actions, or comparable evaluative results.
- It is a report or substantive interim/follow-up product, not merely an announcement.

Capture publisher, title, report number, publication date, landing URL, PDF URL, and apparent document type before downloading.

### 4. Deduplicate metadata

Normalize URLs by lowercasing the host, removing fragments and tracking parameters, resolving redirects, and preserving meaningful path/query identifiers.

Determine identity in this order:

1. Existing file or extracted-text hash
2. Normalized publisher plus report number
3. Canonical PDF URL
4. Normalized title plus publication date

Set `candidate_key` to a SHA-256 digest of the strongest available stable identity string. Do not reopen an unchanged `pending_review`, `approved`, `rejected`, `deferred`, or `duplicate` identity. Reconsider it only when the source artifact, report number, publication date, or file hash changed; report it as a possible revision rather than silently replacing the prior entry.

### 5. Download and validate

Download each plausible novel PDF to an explicit temporary path under `storage/discovery/temp/` using redirects and failure-on-HTTP-error behavior.

Validate before staging:

- Final response is successful.
- Content begins with the PDF signature and opens as a PDF.
- File is not an HTML error page renamed `.pdf`.
- File size is nonzero and reasonable.

Compute the file SHA-256. Use the project's installed PyMuPDF dependency to extract page count and text, then compute SHA-256 of the extracted UTF-8 text. If the PDF has fewer than 100 extracted text characters, set `ocr_required=true`; stage it without running OCR.

If the file hash or text hash already exists, mark the candidate `duplicate`, point `duplicate_of` to the existing candidate key, and do not create a second staged copy.

Move a validated novel PDF atomically to `storage/discovery/pending/<file_sha256>.pdf`. Never name a stored PDF from untrusted title text.

### 6. Verify with bounded excerpts

Do not load a complete PDF into model context by default. Inspect at most 12,000 extracted characters assembled from:

- The first three pages
- The table of contents, when readily identifiable
- Short passages around `Medicaid`, `CHIP`, `finding`, `recommendation`, `objective`, and `scope`
- The final page when it contains conclusions or recommendations

Use the excerpts to confirm materiality, document type, issuer, final/draft status, publication date, report number, and a one-sentence relevance reason. Inspect more only when the candidate remains genuinely ambiguous; otherwise mark it `deferred` and explain the ambiguity.

### 7. Record state safely

Before adding a ledger line, repeat the identity and hash checks against the current ledger. Append one compact JSON line per new candidate or newly observed revision. Set `first_seen` and `last_seen` to UTC ISO-8601 values.

Do not add candidates to `ScrapingQueue` in this version. The staged PDF and ledger entry are the review handoff. Preserve original landing and PDF URLs so later ingestion can retain provenance.

Remove only temporary files created by the current run after their staged copy and ledger entry are confirmed. Do not remove pending PDFs or prior run records.

## Final digest

Return only:

- Count and compact list of new pending-review candidates: title, publisher, date, relevance reason, and staged path
- Possible revisions or unresolved ambiguities
- Sources whose status changed or whose failure requires action
- Bounds reached and saved continuation location
- Total pending-review count and oldest pending age

For no new candidates and no actionable changes, return one sentence. Do not repeat unchanged source health, old pending titles, full search logs, or PDF excerpts.

## Review and future handoff

This minimal skill deliberately stops at filesystem staging. The user can review the saved PDFs and manually upload approved files through the existing application.

Automatic population of `/queue-review` requires one small deterministic repository helper that:

1. Upserts a staged candidate into `ScrapingQueue` as `pending_review` without approving it.
2. Preserves the publisher URL and staged file path.
3. Makes `QueueProcessor` prefer the staged file after approval instead of downloading it again.
4. Checks every queue status plus report identities before insertion.

Do not improvise direct database writes from the skill. Add that helper only when the user requests automatic queue handoff.
