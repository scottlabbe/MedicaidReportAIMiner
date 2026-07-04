# Research Plan

## Question
Across Medicaid managed care reports, what recurring oversight findings appear, which states show highest severity patterns, and what recommendation themes are most common?

## Status
incomplete

## Tasks

T1 — Identify managed-care report corpus (assigned: SQL Agent)
- Goal: Produce the canonical set of active, non-hidden reports about Medicaid managed care to use as the master filter for downstream queries.
- Data needed: reports table fields: report_id, title, state, publication_date (and year), audit_organization, audit_scope (or llm_insight/potential_objective_summary), visibility/lifecycle fields, original_report_source_url. Filter for records that explicitly reference managed care / Medicaid managed care in title, audit_scope, summary, or llm_insight and are active/non-hidden.
- Output format required from SQL Agent: a single flat table (CSV-style) with columns: report_id, title, state, publication_date, audit_organization, visibility_flag, excerpt_match_field (which field matched the managed-care filter), and total_count metadata in a single-row summary (earliest_publication_date, latest_publication_date, total_reports).
- Constraints on SQL: single-statement retrieval; limit to top 500 rows sorted by publication_date desc if needed. Do not run multi-statement SQL. Keep results compact and machine-readable.
- Success check: A validated list of report_ids (>=1) plus the requested summary row. When received, mark T1 complete and hand the report_id list to T2–T5.
- Status: needs_retry
- Next steps for SQL Agent: re-run the simplified single-statement retrieval. If the corpus returns >500 rows, return the top 500 and the total_count as metadata.

T2 — Extract recurring finding themes (assigned: SQL Agent -> Analyst)
- Goal: From findings linked to the managed-care report set (T1), extract and rank recurring finding themes. Provide counts by finding_category (if present) and top recurring text phrases/keywords with 2–3 representative excerpts each. Include severity_score and any questioned_cost fields per finding.
- Data needed: findings table fields: finding_id, report_id, finding_text, finding_category (if available), severity_score, severity_label, extracted_amount_cents or questioned_cost. Restrict to report_ids from T1.
- Output format required from SQL Agent: single-statement query returning up to 1,000 findings rows with the fields above. Also return a small aggregate table (finding_category, count, avg_severity, median_severity, sum_questioned_cost_present) limited to top 20 categories by count.
- Analyst deliverable: From the SQL output, generate: (a) top 10–20 recurring finding themes/categories with counts; (b) top textual phrases/keywords per theme (derived from finding_text) with 2–3 sample excerpts each; (c) severity distribution per theme (counts by severity bands and avg/median severity); (d) note any high-dollar questioned-cost clusters. Flag any themes that are dominated by a single report vs. multi-report recurrence.
- Success check: Top 10–20 themes with supporting excerpts and severity distributions sufficient to describe recurring oversight issues across the managed-care corpus.
- Status: needs_retry
- Next steps: After T1 returns report_ids, SQL Agent should run the single-statement retrieval restricted to those ids. Analyst will then perform textual grouping/labeling and produce the ranked-theme output.

T3 — State-level severity patterns (assigned: SQL Agent -> Analyst)
- Goal: Compute state-level metrics for managed-care findings: number of findings, average severity_score, median severity_score, count of high-severity findings (severity_score >= 8), sum of questioned_cost (and federal_share if available), and distinct managed-care reports per state. Identify top states by average severity and by count of high-severity findings.
- Data needed: findings(severity_score, extracted_amount_cents/questioned_cost), reports(state, report_id) filtered to managed-care reports from T1.
- Output format required from SQL Agent: single-statement aggregation keyed by state returning: state, num_findings, num_reports, avg_severity, median_severity (if median calculation supported; otherwise provide distribution percentiles e.g., 25/50/75), count_high_severity, sum_questioned_cost_cents, sample_report_ids (up to 5 representative report_ids per state). Limit to states with >=1 finding and return the full set (or top 50 by num_findings if platform limits apply).
- Analyst deliverable: Identify top 10 states by avg_severity and top 10 by count_high_severity; include numeric evidence and list contributing report_ids for each top state. Note missing financial fields (e.g., federal_share) if not returned.
- Success check: Clear ranked lists for states with numeric backing (counts, averages, sums) and sample report_ids to support claims about where severity concentrates.
- Status: needs_retry
- Next steps: After T1, SQL Agent runs the single-statement aggregation restricted to the report_id list. If median not available in SQL, return severity percentiles and Analyst will compute/interpret medians from the row-level severity data.

T4 — Recommendation theme analysis (assigned: SQL Agent -> Analyst)
- Goal: Aggregate recommendations in the managed-care report set by recommendation_category (if present) and derive the most-common recommendation themes/phrases with sample recommendation text.
- Data needed: recommendations table fields: recommendation_id, report_id, recommendation_text, recommendation_category/subcategory. Filter to report_ids from T1.
- Output format required from SQL Agent: single-statement retrieval returning up to 1,000 recommendation rows with the fields above, plus an aggregate table (recommendation_category, count) for top categories.
- Analyst deliverable: Produce a ranked list of top 10–15 recommendation themes/categories with counts and representative recommendation text samples (2–3 per theme). Where free-text categories exist, Analyst should cluster by first N words / phrase matching as provisional themes and note where category fields are missing or unhelpful.
- Success check: Top 10–15 recommendation themes with representative text supporting each theme.
- Status: needs_retry
- Next steps: After T1 returns report_ids, SQL Agent should run the single-statement query restricted to those ids and return the recommended outputs for Analyst clustering.

T5 — Map findings -> recommendations (co-occurrence) (assigned: SQL Agent -> Analyst)
- Goal: Identify which recommendation themes most frequently co-occur with specific recurring findings at the report level (i.e., finding->recommendation pairs appearing in the same report). Provide top pairs with counts and example report_ids.
- Data needed: findings (finding_text/finding_category, report_id) joined to recommendations (recommendation_text/category, report_id) restricted to managed-care reports from T1.
- Output format required from SQL Agent: single-statement query returning finding_theme (or finding_category), recommendation_theme (or recommendation_category), cooccurrence_count (number of reports where both appear), and up to 5 example report_ids per pair.
- Analyst deliverable: Top 10–15 finding->recommendation pairs with interpretation of which recommendations address which findings. Flag pairs that are corpus-wide vs. single-report dominated.
- Success check: Co-occurrence matrix with top pairs and sample report evidence sufficient to state which recommendation themes most often address recurring findings.
- Status: complete
- Notes: Partial T5 results are already available and indicate these patterns: (a) Contract-management / oversight findings map to recommendations for strengthening internal controls and monitoring (seen across at least two reports, example report_ids: 6, 26). (b) Large questioned-cost findings map to multi-pronged recommendations (payments/claims remediation, managed-care oversight, policy compliance), with strong evidence from report_id 89. These are documented in Findings and will be re-run against the validated T1 corpus to confirm extent.


## Overall plan / next steps
1. Re-run T1 using the simplified single-statement query and return the canonical managed-care report_id list and summary metadata. This is the gating task for all other analyses. (Assigned: SQL Agent; priority: high.)
2. Once T1 completes, run T2–T4 as single-statement queries restricted to the T1 report_id list with conservative row limits. (Assigned: SQL Agent -> Analyst.)
3. Re-run/expand T5 across the validated managed-care corpus to confirm and enlarge the co-occurrence mapping. (Assigned: SQL Agent -> Analyst.)
4. Analyst will synthesize T2–T5 outputs into an integrated interpretation describing recurring findings, state severity patterns, and recommendation themes. Reporter will compile final user-facing narrative from that synthesis.

## Risk mitigation and execution notes
- All SQL must be single-statement, avoid multi-statement or complex session-dependent operations. If any aggregate function (median) is not supported, return granular rows (severity_score per finding) so Analyst can compute medians offline.
- If dataset size triggers platform limits, return a representative top-n slice plus total counts and explain representativeness (e.g., top 500 by publication_date).
- Clearly include example report_ids in outputs to allow traceability of claims.

