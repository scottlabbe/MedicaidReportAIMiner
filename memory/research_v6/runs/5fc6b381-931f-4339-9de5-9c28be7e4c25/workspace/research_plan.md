# Research Plan

## Question
Across Medicaid managed care reports, what recurring oversight findings appear in the audit reports?

## Status
incomplete

## Tasks

### Task 1
- **ID:** task_001
- **Description:** Identify the corpus of active, visible audit reports that focus on Medicaid managed care (using curated keywords and scope-text validation). Produce a list of matching report identifiers and basic metadata to drive subsequent evidence retrieval.
- **Data need:** report identifier, report title, audit organization, state, publication date, scope text excerpt (up to ~500 chars), associated curated keywords; total count of matching reports and list of report_ids.
- **Status:** complete
- **Notes:** Retrieved 23 reports (report_ids provided in findings). Evidence file includes matched keywords and source URLs.
- **Depends on:** none

### Task 2
- **ID:** task_002
- **Description:** Retrieve finding-level entries (auditor findings) for the managed care report corpus so we can identify recurring oversight issues described as findings (not recommendations).
- **Data need:** for each finding entry (if present): finding identifier, report identifier, full finding text, severity_score (if present), severity_label, extracted_amount_cents (if present), financial_impact (if present), linked recommendation ids (if any); also per-report flag indicating whether findings exist and totals: total findings, number of reports with findings, number without, count with non-null severity, count with non-null extracted amounts.
- **Status:** skipped
- **Notes:** Two retrieval attempts returned recommendation-level rows rather than finding-level entries for many reports. After 2 failed attempts, we are pivoting to use recommendation-level evidence as a proxy for recurring oversight topics. If the user later requests, we can re-try a narrowed search or request schema access to finding-level rows.
- **Depends on:** task_001

### Task 3
- **ID:** task_003
- **Description:** Retrieve recommendation-level evidence for the managed care corpus (recommendations auditors explicitly make) to use as structured proxies for recurring oversight issues. Return full recommendation text and categorical metadata to support thematic grouping.
- **Data need:** recommendation identifier, report identifier, full recommendation text, recommendation category and subcategory (if available), related_finding_id (if any), report title, audit organization, publication_date. Also return counts: total recommendations retrieved and number of reports with at least one recommendation.
- **Status:** complete
- **Notes:** Retrieval returned 9 recommendation rows across 7 distinct reports in the 23-report managed care corpus. Returned fields include recommendation_id, report_id, recommendation_text, category/subcategory, related_finding_id (where present), report title, audit organization, and publication_date. The rows included monetary references in two New York reports ($8.3M and $11.8M). (See findings for detailed list of rows and excerpts.)
- **Depends on:** task_001

### Task 4
- **ID:** task_004
- **Description:** Synthesize recurring oversight themes from the recommendation-level evidence (and from any findings that are available). Produce a ranked list (top recurring oversight topics), representative excerpts, counts (how many reports/recommendations mention each topic), and severity distribution if available.
- **Data need:** aggregated counts by theme, representative recommendation or finding excerpts (with report_id and publication_date), number of distinct reports citing each theme, severity distribution for related findings (if any), and a short label for each theme.
- **Status:** complete
- **Notes:** Using the 9 retrieved recommendation rows as primary input, analyst observations identify the following recurring themes with counts (recommendation rows / distinct reports):
  - Enrollment/disenrollment and overpayment recoveries: 3 rec rows across 3 distinct reports (report_ids 54, 53, 95); two NY recommendations explicitly cite $8.3M and $11.8M in overpayments.
  - RAC / recovery-audit inclusion (study cost-effectiveness): 2 rec rows across 2 federal reports (report_ids 12, 17).
  - Data and reporting gaps (billing codes, managed-care program reporting): 2 rec rows but both originate from a single California report (report_id 39).
  - Audit impediments and program-integrity guidance issuance: 2 rec rows from one GAO report (report_id 28, 2018).
  - Limitation: small sample (9 rows) and concentration of multiple recs within single reports reduces generalizability; recommendations used as a proxy for findings.
- **Depends on:** task_003

### Task 5
- **ID:** task_005
- **Description:** Compile a brief evidence-grounded narrative answering the user question: list recurring oversight findings/topics, illustrate each with 1–2 exemplar citations (report title + excerpt), and note limitations (e.g., use of recommendations as proxy, missing finding-level records). Include numeric evidence (counts) and any monetary amounts tied to the recurring topics, if extractable.
- **Data need:** finalized theme list and counts from Task 4, exemplar report ids/titles/publication_dates and excerpts, any structured monetary amounts or amounts mentioned in recommendation text linked to themes.
- **Status:** pending
- **Notes:** Will generate the final user-facing summary. Task depends on Task 4 output; once completed will draft the narrative and include explicit provenance for each claim.
- **Depends on:** task_004

