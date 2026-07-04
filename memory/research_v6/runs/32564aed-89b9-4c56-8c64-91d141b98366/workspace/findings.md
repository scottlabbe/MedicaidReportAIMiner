# Research Findings

---

# Research Findings

- Completed mapping of findings to recommendation themes (T5).
  - Evidence: SQL co-occurrence output (top 15 pairs) shows the following reproducible patterns:
    - A recurring, cross-report finding about the Commission establishing processes/controls for managed care contract management is linked to recommendations for strengthening internal controls and improving oversight/monitoring. This pairing appears in 2 reports (example report_ids: 6, 26). (Source: T5 co-occurrence output.)
    - Several very large questioned-payment findings (phrases referencing $1.093M, $3.413M, and $35.7M) appear in the same report (example report_id: 89) and map to multiple recommendation themes: managed_care, payments_claims, oversight_monitoring, and policy_compliance. In other words, large-dollar questioned costs prompt multi-pronged recommendations addressing payment recovery, managed-care oversight, and policy compliance. (Source: T5 co-occurrence output; example rows referencing amounts and report_id 89.)

- Limitations / uncertainty (affecting the current answer quality):
  - Key upstream queries (T1: canonical managed-care report list; T2: full finding-theme extraction; T3: state severity aggregates; T4: full recommendation-theme aggregation) failed on the first attempt due to session and multi-statement SQL execution errors. Because those tasks did not complete, we cannot yet produce a comprehensive cross-report summary for recurring findings or a robust state-level severity ranking.
  - The current co-occurrence evidence is concentrated: most top finding->recommendation pairs are single-report linkages (many pointing to report_id 89), except for the Commission contract-management finding which recurs across two reports (6 and 26). This limits confidence in declaring corpus-wide recurring patterns beyond the items above.

- Immediate actionable conclusion (provisional):
  - Where a finding recurs across reports, auditors commonly recommend reinforcing internal controls and increasing oversight/monitoring of managed-care contract management. Large questioned-cost findings draw recommendations across payments/claims remediation, managed-care oversight, and policy compliance. These observations are supported by the T5 co-occurrence output but need fuller verification once T1–T4 queries complete successfully.

- Next data actions required to complete the answer:
  1. Re-run T1 to obtain the full, validated list of managed-care reports (single-statement, limited output).  
  2. Re-run T2–T4 restricted to that list to produce the recurring-finding themes, state severity rankings, and recommendation-theme frequencies.  
  3. Re-run/expand T5 across the validated corpus to confirm and extend the current co-occurrence findings.
