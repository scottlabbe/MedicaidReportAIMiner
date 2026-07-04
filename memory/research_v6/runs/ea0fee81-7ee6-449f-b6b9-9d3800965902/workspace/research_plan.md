# Research Plan

## Question
Across Medicaid managed care reports, what recurring oversight findings appear, which states show highest severity patterns, and what recommendation themes are most common?

## Status
in_progress

## Summary of progress
- T0 (DB connectivity / smoke test) was executed but failed repeatedly due to an aborted transaction state in the DB session. No validated rows were returned.
- Because T0 timed out/errored, downstream tasks (T1-T4) have not yet run. We cannot validate the managed-care report set or compute themes/severity until the connectivity/transaction issue is resolved.
- Next actions focus on session recovery and a staged re-run of queries in smaller, simpler steps to avoid triggers of the prior failure.

## Tasks (revised)

Task T0 — DB connectivity & smoke test (RETRY)
- Objective: Recover a healthy DB session and run a minimal query to verify session health and filtering logic.
- Data needed: a very small result (e.g., SELECT 1) followed by a limited reports sample.
- Proposed SQL (stepwise):
  1. Simple health check: SELECT 1 AS ok;
  2. If 1 returns, very small reports sample: SELECT id AS report_id, report_title, state, lifecycle_status, hidden, publication_date FROM reports WHERE (hidden = false OR hidden IS NULL) LIMIT 10;
- Assigned to: SQL Agent (execute) -> Analyst (confirm result looks sensible).
- Success criteria: at least the health check returns and the reports sample returns rows without transaction/connection errors.
- Status: needs_retry (previous attempt failed with aborted transaction errors). Action required: SQL Agent should ensure a fresh DB session (or issue ROLLBACK to clear the aborted transaction) before re-running the simple health checks.

Task T1 — Identify managed-care report population
- Objective: Produce canonical managed-care report set using lightweight keyword filters. Return count and a list of report_ids and their states (limit initial extract to 200 rows for validation).
- Data needed: reports.id, report_title, audit_scope, llm_insight, potential_objective_summary, state, publication_date.
- Proposed SQL pattern (for SQL Agent):
  SELECT id AS report_id, report_title, state, publication_date, audit_scope, llm_insight, potential_objective_summary
  FROM reports
  WHERE (hidden = false OR hidden IS NULL)
    AND (COALESCE(report_title,'') ILIKE '%manage%' OR COALESCE(report_title,'') ILIKE '%MCO%' OR COALESCE(audit_scope,'') ILIKE '%manage%' OR COALESCE(llm_insight,'') ILIKE '%managed care%' OR COALESCE(potential_objective_summary,'') ILIKE '%managed care%')
  ORDER BY publication_date DESC NULLS LAST
  LIMIT 200;
- Assigned to: SQL Agent -> Analyst
- Success criteria: validated list of report_ids (<=200) and counts by state so Analyst can confirm the filter heuristics before larger aggregations.
- Status: pending (awaiting T0 success).

Task T2 — Recurring oversight findings (themes)
- Objective: From findings linked to the managed-care report set, generate a ranked list of recurring oversight finding themes (top ~25), counts, distinct report counts, average severity, sum of questioned cost, and sample finding snippets (3 per top theme).
- Data needed: findings.report_id, findings.finding_text, findings.severity_score, findings.extracted_amount_cents, findings.theme (if present).
- Heuristics / normalization (documented for SQL):
  - If findings.theme IS NOT NULL, use it.
  - Else, apply keyword mapping (lowercased finding_text) to themes such as:
    - Encounter data: '%encounter%'
    - Eligibility errors: '%eligib%'
    - Capitation / Payments: '%capitat%' OR '%capitation%' OR '%rate%'
    - Provider network / network adequacy: '%network%' OR '%provider network%'
    - Claims/Billing: '%claim%' OR '%billing%'
    - Prior authorization: '%prior authoriz%'
    - Quality measures: '%quality%' OR '%HEDIS%'
    - Improper payments / Fraud: '%improper payment%' OR '%fraud%'
    - Contract administration: '%contract%'
    - Documentation / recordkeeping: '%document%'
    - Other: fallback
- Implementation notes: run the theme aggregation in smaller batches (e.g., limited themes per query or by state batches) if the dataset is large. Request top 25 themes by report_count.
- Assigned to: SQL Agent -> Analyst
- Success criteria: returned theme table with counts and at least 3 representative snippets per top theme.
- Status: pending (awaiting T1).

Task T3 — States with highest severity patterns
- Objective: For the managed-care report set, compute per-state metrics: number_of_managed_care_reports, total_findings_count, average_severity_score, count_of_high_severity_findings (severity >= 8), sum_questioned_cost, and sample report_ids with high-severity findings. Rank states by average severity and by high-severity counts; return top 15.
- Data needed: findings.severity_score, findings.extracted_amount_cents, reports.state, reports.id.
- Assumptions to document: use severity scale 1-10 unless metadata indicates another scale. NULL severity values are excluded from average but included in counts (we will report counts with and without severity present).
- Assigned to: SQL Agent -> Analyst
- Success criteria: ranked state tables with sample report ids for traceability.
- Status: pending (awaiting T1/T2).

Task T4 — Recommendation themes (common recommendations)
- Objective: From recommendations linked to the managed-care report set, return top recommendation themes (top 20), counts, distinct report counts, sample text snippets, proportion of managed-care reports with that recommendation, and co-occurrence matrix between top 10 rec themes and top 10 finding themes (if T2 provides themes).
- Data needed: recommendations.report_id, recommendations.category, recommendations.recommendation_text.
- Heuristics / normalization: map recommendation.category and recommendation_text keywords to concise theme labels such as: 'Contracts', 'Eligibility', 'Billing/Claims', 'Program Oversight/Monitoring', 'Encounters/Claims Data', 'Rates/Payments', 'Prior Authorization', 'Quality Measurement', 'Provider Enrollment/Monitoring', 'Documentation'.
- Implementation note: compute co-occurrence by joining recommendations to findings via report_id and aggregating counts for top themes only.
- Assigned to: SQL Agent -> Analyst
- Success criteria: table of rec themes + co-occurrence cross-tab with top finding themes.
- Status: pending (awaiting T1/T2).

Task T5 — Compile narrative answer & traceability
- Objective: Compile a concise, sourced narrative that answers the user's question summarizing:
  - recurring oversight findings (themes with counts and examples),
  - states with the highest severity patterns (metrics + sample report_ids), and
  - most common recommendation themes (counts, co-occurrence insights).
- Deliverable: short narrative plus traceability (reference to specific query outputs and sample report_ids used).
- Assigned to: Report Compiler (final narrative) with Planner oversight.
- Status: pending (awaiting T1-T4 results).

## Immediate next actions (concrete order)
1. SQL Agent: Resolve the aborted transaction state by either clearing the session (ROLLBACK) or opening a fresh DB session/connection. Then run the simple health check: SELECT 1 AS ok; confirm it returns.
2. If health check passes, run the small sample reports query in T0 (LIMIT 10) to confirm filtering/visibility logic behaves as expected.
3. If (2) returns rows, run T1 (managed-care reports extraction) with LIMIT 200 for validation. Provide counts by state and the list of report_ids to the Analyst.
4. Once T1 is validated by the Analyst, run T2-T4 in staged/smaller batches: first run theme counts, then severity-by-state, then recommendation themes and co-occurrence (each limited to top N and with sample snippets). If queries still fail, break them down by state or per-theme keyword to reduce load.

## Notes on prior failures and mitigation
- Observed error: "current transaction is aborted, commands ignored until end of transaction block". This requires session reset/ROLLBACK or a new connection before additional queries can run.
- The SQL Agent should ensure queries run in a fresh session and avoid long multi-statement transactions in a single session. Use small LIMITs during initial validation.
- Where possible, use incremental aggregation (e.g., per-state batches) to reduce query complexity and memory/timeout pressure.

## Acceptance / Completion criteria
- Considered complete when:
  1. Top recurring finding themes identified (with counts and examples),
  2. States with the clearest high-severity patterns are listed with metrics and sample report_ids, and
  3. Recommendation themes are ranked with counts and a co-occurrence cross-tab that supports the narrative.
- All claims must be traceable to SQL outputs and sample report IDs.
