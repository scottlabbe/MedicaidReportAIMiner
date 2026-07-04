# Task to Query Examples

- Task: "What reports are most relevant to managed care oversight?"
  - Query: `keyword_report_discovery`
  - Pattern: contextual report discovery via curated report keywords

- Task: "Which findings related to prior authorization show higher severity?"
  - Query: `keyword_findings_direct`
  - Pattern: direct evidence via keyword-scoped reports plus `finding_text ILIKE :topic_like`

- Task: "What recommendation themes appear for pharmacy benefit issues?"
  - Query: `keyword_recommendations_direct`
  - Pattern: direct evidence via keyword-scoped reports plus `recommendation_text ILIKE :topic_like`

- Task: "Aggregate findings and average severity by state for managed care reports"
  - Query: deterministic findings fallback
  - Pattern: start from a keyword-scoped report corpus, then aggregate finding counts and average severity by `r.state`

- Task: "Which reports contain both eligibility findings and eligibility recommendations?"
  - Query: deterministic findings or recommendations fallback
  - Pattern: keyword-scoped report corpus, then join findings + recommendations on `report_id` for direct evidence

- Task: "Summarize questioned costs by state"
  - Query: deterministic findings fallback
  - Pattern: direct evidence if row text matches; contextual evidence if using a keyword-only report corpus for broader state totals

- Task: "Top recommendation categories for reports mentioning managed care contracts"
  - Query: deterministic recommendations fallback or `keyword_recommendations_direct`
  - Pattern: direct evidence for recommendation rows, then aggregate categories

- Task: "List active reports by publication date with managed care relevance"
  - Query: `keyword_report_discovery`
  - Pattern: report discovery via curated keywords

- Task: "Identify high-severity findings with sample report traceability"
  - Query: `keyword_findings_direct`
  - Pattern: direct evidence first, then filter/aggregate by severity threshold in SQL

- Direct evidence pattern:
  - Reports selected by keyword membership.
  - Finding or recommendation rows filtered again with row-level `ILIKE :topic_like`.

- Contextual evidence pattern:
  - Reports selected by keyword membership.
  - Row-level topical filter removed to widen recall.
  - Use only when direct evidence returns no usable rows or the task explicitly wants broader context.
