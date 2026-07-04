# Tool Catalog

## Purpose

Define each research-agent tool by contract so query changes can be made safely.

## Core Query Tools

### `recommendation_categories`
- File: `services/research/query_patterns.py`
- Inputs: `start_date`, `end_date`, `source_type`, `limit`
- Output: category aggregates (`category`, `report_count`, `recommendation_count`, `total_amount_cents`, `findings_with_dollars`, `max_severity`, `states`, `report_ids`)
- Why needed: answers category prevalence + financial impact questions.
- Critical constraints:
  - Must filter active analysis corpus only.
  - Must exclude null categories.
  - Must preserve source/date filter semantics.

### `theme_trends`
- Inputs: `recent_start`, `recent_end`, `prior_start`, `prior_end`, `min_count`
- Output: keyword period counts and deltas.
- Why needed: detects emerging/declining themes.
- Critical constraints:
  - Delta math correctness.
  - Stable behavior for sparse windows.

### `keyword_severity_correlation`
- Inputs: `start_date`, `end_date`, `min_severity`, `limit`
- Output: keyword pair co-occurrence in severe-report cohort.
- Why needed: supports cluster/risk-pattern analysis.
- Critical constraints:
  - Uses severity floor.
  - Avoids self-pair duplicates.

### `federal_vs_state`
- Inputs: `start_date`, `end_date`
- Output: segmented summary by `source_type` with counts/severity/top keywords/top categories.
- Why needed: comparative federal vs state analysis.
- Critical constraints:
  - Correct source segmentation.
  - Stable two-cohort output bounds.

### `significant_findings`
- Inputs: `start_date`, `end_date`, `min_severity`, `limit`
- Output: ranked findings with severity, amount extraction, report context.
- Why needed: "most significant findings" workflows.
- Critical constraints:
  - Deterministic severity-desc ordering.
  - Severity threshold enforcement.

### `reports_filtered`
- Inputs: `states`, `keywords`, `source_type`, `start_date`, `end_date`, `search_text`, `limit`
- Output: filtered report rows + summary counts.
- Why needed: generalized retrieval tool for targeted analyst prompts.
- Critical constraints:
  - Conjunctive filter semantics.
  - Works with full-text search and text fallback.

### `full_context`
- Inputs: `start_date`, `end_date`, `source_type`
- Output: broad report context rows for synthesis.
- Why needed: broad-scope synthesis prompts where full corpus context is acceptable.
- Critical constraints:
  - Must stay scoped by visibility/date/source filters.

## Supporting Tools

### Query Dispatch
- `services/research/query_runner.py`
- Role: maps pattern names to callables and standardizes envelope.
- Contract:
  - `{pattern, params, data, row_count, sql_template, sql_params, result_preview, error}`
  - `result_preview` is capped at top 20 rows.

### Orchestration Adapter
- `services/research/tool_adapters.py`
- Role: single validated adapter from planner/search agents into query dispatch.
- Contract:
  - `run_research_query(pattern_name, params)` wraps `run_query`.
  - `pattern_name` must be one of the 7 allowed query tools.
  - Parameters are policy-validated before execution (no raw SQL keys, bounded limits/date ranges).
  - Returns the same trace-compatible envelope used by eval and citations.

### Eval Runner
- `services/research/eval/run_eval.py`
- Role: executes golden set, evaluates checks, prints intent/importance/failure impact, persists JSON results.
- Result artifact includes SQL trace fields per case:
  - `sql_template`
  - `sql_params`
  - `result_preview` (top 20)

### Eval Metadata
- `services/research/eval/eval_case_metadata.json`
- Role: per-case descriptions for measurement purpose and business significance.

### Golden Test Set
- `services/research/eval/golden_test_set.json`
- Role: formal query behavior assertions.

## Enrichment Tools

### Dollar Extraction Backfill
- `services/research/eval/batch_enrich_dollars.py`
- Role: populate `findings.extracted_amount_cents` and `amount_qualifier`.
- Risk if broken: financial impact answers become unsupported.

### Recommendation Categorization Backfill
- `services/research/eval/batch_categorize_recommendations.py`
- Role: populate `recommendations.category` and `subcategory` with LLM + resilient fallback.
- Risk if broken: category analytics collapse to empty/low-confidence outputs.

## Visibility Contract

All query tools operate on active analysis corpus:

- `hidden = false`
- `lifecycle_status = 'active'`

Any change to this must be recorded as an ADR and reflected in eval expectations.
