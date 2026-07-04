# v6 SQL Schema Reference

## reports
- `id` (PK, integer, not null) - unique report identifier
- `report_title` (varchar, not null) - report title
- `audit_organization` (varchar, not null) - issuer name
- `state` (varchar(2), nullable) - two-letter state code; `US` for national/federal context
- `publication_year` (integer, not null)
- `publication_month` (integer, not null)
- `publication_date` (date, nullable)
- `audit_scope` (text, nullable)
- `llm_insight` (text, nullable)
- `potential_objective_summary` (text, nullable)
- `original_report_source_url` (varchar, nullable)
- `hidden` (boolean, not null, default false)
- `lifecycle_status` (varchar, not null, default `quarantined`; use `active` records for analysis)

## findings
- `id` (PK, integer, not null)
- `report_id` (FK -> reports.id, integer, not null)
- `finding_text` (text, not null)
- `severity_score` (integer, nullable; 0-10 scale)
- `severity_label` (varchar/text, nullable)
- `extracted_amount_cents` (bigint, nullable; US cents)
- `financial_impact` (float, nullable; dollars)

## recommendations
- `id` (PK, integer, not null)
- `report_id` (FK -> reports.id, integer, not null)
- `recommendation_text` (text, not null)
- `related_finding_id` (FK -> findings.id, nullable)
- `category` (text, nullable)
- `subcategory` (text, nullable)

## keywords
- `id` (PK, integer, not null)
- `keyword_text` (varchar(100), unique, not null)

## report_keywords_association
- `report_id` (FK -> reports.id, PK)
- `keyword_id` (FK -> keywords.id, PK)

## Relationships
- One report has many findings (`findings.report_id -> reports.id`).
- One report has many recommendations (`recommendations.report_id -> reports.id`).
- A recommendation may optionally reference a specific finding (`recommendations.related_finding_id -> findings.id`).
- One report has many curated keywords through `report_keywords_association`.

## Standard filters (apply to report-based analysis)
Use:
`WHERE r.hidden = false AND r.lifecycle_status = 'active'`

## Null handling conventions
- Exclude NULL `severity_score` from averages/medians; report missing-score counts explicitly.
- Treat `extracted_amount_cents` NULL as "amount not extracted".

## Topic retrieval guidance
- Prefer `keywords` + `report_keywords_association` for thematic report discovery.
- For finding and recommendation tasks, keyword-scoped reports define the corpus, and row-level text filters provide direct evidence.
- Broader contextual retrieval may remove the row-level text filter while staying inside the keyword-scoped report corpus.
