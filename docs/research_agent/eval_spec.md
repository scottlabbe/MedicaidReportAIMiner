# Eval Specification

## Objective

Define what each eval validates and why it is operationally important for research-agent accuracy.

The canonical case intent lives in:

- `services/research/eval/eval_case_metadata.json`

The executable assertions live in:

- `services/research/eval/golden_test_set.json`

## Case Groups

### Aggregation (`agg_*`)
- Measures: recommendation category aggregation behavior, cohort scoping, financial totals.
- Importance: supports category prevalence and impact narratives.
- Failure risk: category/impact summaries are misleading or empty.

### Trend (`trend_*`)
- Measures: period-window keyword counts and delta logic.
- Importance: enables rising/declining theme interpretation.
- Failure risk: agent gives incorrect trend direction or magnitude.

### Correlation (`corr_*`)
- Measures: severe-report keyword co-occurrence extraction.
- Importance: supports risk-cluster conclusions.
- Failure risk: noisy or invalid cluster findings.

### Comparison (`comp_*`)
- Measures: federal vs state segmented stats.
- Importance: essential for cross-cohort policy analysis.
- Failure risk: incorrect cohort comparisons and unsupported conclusions.

### Ranking (`rank_*`)
- Measures: severe finding ordering, threshold semantics, amount coverage.
- Importance: supports “top findings” and severity-first workflows.
- Failure risk: wrong findings surfaced as highest priority.

### Filter (`filter_*`)
- Measures: state/keyword/text/source/date filter correctness.
- Importance: foundational retrieval behavior for many prompts.
- Failure risk: off-target results and missing relevant reports.

### Context (`context_*`)
- Measures: broad context bundle completeness under filters.
- Importance: synthesis prompts depend on complete context rows.
- Failure risk: broad summaries omit critical context.

### Edge (`edge_*`)
- Measures: boundary behavior for impossible or narrow constraints.
- Importance: protects reliability under non-standard inputs.
- Failure risk: brittle behavior or silent incorrect outputs.

## Output Requirements

`run_eval.py` must print for each case:

1. What it measures.
2. Why it matters.
3. What failure implies.
4. Check-by-check pass/fail.
5. SQL trace status (`captured` or `unavailable`).

This metadata must also be saved in eval result JSON and visible in app UI (`/research-eval`).

Per-case result artifacts must include:

- `sql_template` (parameterized SQL text)
- `sql_params` (bound parameter object)
- `result_preview` (top 20 rows)

This trace data is required for actionable failure diagnosis and query regression triage.

## Calibration Guidance

- Replace weak `min_rows: 0` checks with calibrated thresholds once production baseline stabilizes.
- Add dataset-profile checks (e.g., expected non-null rate for categories/amounts).
- Record calibration date and dataset snapshot in metadata notes.
