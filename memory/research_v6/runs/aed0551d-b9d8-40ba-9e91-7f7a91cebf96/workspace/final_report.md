Title
Interim Report: Managed Care Topics in the Active+Visible Audit Corpus (keyword-driven discovery)

Executive Summary
This is an interim, evidence-limited report based on a completed curated-keyword discovery step. Curated keywords show that managed-care topics (MCO / MCOs) appear repeatedly across multiple active+visible audit reports; more granular analysis of findings, severity patterns by state, and recommendation themes is pending because report- and finding-level retrievals have not yet completed.

Key Findings (thematic)
1) Recurring managed-care topics (strongest signal)
- A consistent pattern across multiple reports shows that MCO-related topics are frequently present in the active+visible corpus: the keywords "MCO" and "MCOs" together account for the majority of the managed-care keyword hits returned by the discovery step.

2) Distinct subtopics flagged by curated keywords
- Contractual and parity oversight: the keyword "MCO contracts" (sampled) indicates contract- and parity-related review appears in the corpus.
- Denials and utilization controls: the keyword "mco denials" (sampled) points to reviews of prior authorization/denial compliance in at least one report.
- Provider enrollment / regional MCO structures: the keyword "LME-MCOs" (sampled) indicates at least one report touching enrollment/performance for regionally-organized MCOs.

3) Evidence strength and scope
- Because the evidence currently derives only from curated-keyword associations (not from extracted findings), strength varies by keyword count:
  - "MCO" (keyword id 187): 11 associated active+visible reports — supports a robust signal (5+ reports).
  - "MCOs" (keyword id 262): 9 associated active+visible reports — robust signal.
  - "mco": 4 associated active+visible reports — limited-to-moderate signal (fewer than 5 but >1).
  - "LME-MCOs", "MCO contracts", "mco denials": each 1 associated active+visible report — limited sample evidence.

Supporting Data (traceable to Task task_007 output)
- Keyword id 187 — "MCO": 11 associated active+visible reports. Sample report ids and truncated titles: 28, 59, 82, 84, 92, 111, 115, 120, 121, 123, 126. Example sample title fragment: "Medicaid Program: Oversight of Managed Care Provider Networks".
- Keyword id 262 — "MCOs": 9 associated active+visible reports. Sample report ids: 40, 42, 50, 62, 65, 72, 96, 104, 105. Sample titles include audits of capitation payments and managed care programs.
- Keyword id 2 — "mco": 4 associated active+visible reports. Sample report ids: 6, 7, 8, 10. Sample titles reference audits of specific managed care organizations and program oversight.
- Keyword id 511 — "LME-MCOs": 1 associated active+visible report. Sample report id: 67. Title: "Medicaid Provider Enrollment Performance Audit" (sample context).
- Keyword id 285 — "MCO contracts": 1 associated active+visible report. Sample report id: 43. Title: "CMS Did Not Ensure That Selected States Complied With Medicaid Managed Care Mental Health and Substance Use Disorder Parity Requirements".
- Keyword id 52 — "mco denials": 1 associated active+visible report. Sample report id: 9. Title: "New York Did Not Ensure That A Managed Care Organization Complied With Requirements For Denying Prior Authorization Requests".

Limitations and caveats
- Interim status: The research plan is incomplete. Only Task task_007 (curated-keyword discovery) completed; Tasks task_008 through task_012 (report retrieval, finding extraction, severity analysis, recommendation aggregation, synthesis) are pending. This report is therefore interim and evidence-limited.
- Evidence type: Current conclusions are based solely on curated keyword associations at the report level, not on extracted finding texts, severity scores, or recommendation records. Keyword presence signals topic coverage but does not indicate finding severity, frequency of specific issues inside reports, or auditor conclusions.
- Coverage risk: Managed-care-related reports lacking these curated keywords will not be captured by this pass. A complementary title/scope text search or direct report-id batch retrieval is planned to reduce false negatives.
- No state-severity or recommendation-theme conclusions yet: The questions about which states show highest severity patterns and what recommendation themes are most common require completed Tasks task_009 through task_011; those data were not available at this stage.

Methodology note
- Data source and visibility filter: Active+visible reports were queried through the curated-keyword association table (visibility filter enforced: r.hidden = false AND r.lifecycle_status = 'active'). The discovery returned 6 keywords mapped to active+visible reports.
- Next steps planned: (1) Run Task task_008 to retrieve full report metadata for the reports associated with the identified keywords; (2) run Task task_009 to extract findings (finding texts, severity_score, extracted amounts); (3) run Task task_010 to compute state-level severity patterns; (4) run Task task_011 to aggregate recommendation themes; (5) synthesize final answers in Task task_012. These subsequent steps will allow evidence-based answers to the user sub-questions about severity by state and most-common recommendation themes.

Requested immediate actions (for the research team)
- Proceed with Task task_008 (report retrieval) in small batches using the sample report ids listed above to avoid prior SQL errors.
- Prioritize Task task_009 extraction for reports with keyword id 187 and 262 (the larger sets) to produce sufficient findings for state-severity analysis and recommendation-theme aggregation.

Status: Interim report — further analysis required to answer the user’s full question about severity patterns by state and recommendation themes.