# Research Findings

---

# Research Findings

- Corpus identification: Using curated keywords and scope-text validation, we identified 23 active, visible audit reports about Medicaid managed care (report_ids: 11,12,54,56,21,37,32,95,27,43,39,53,112,9,17,114,10,33,7,79,26,28,23). These reports span federal and state auditors and publication years through 2025.

- Findings retrieval attempt: Two attempts to retrieve finding-level entries for these reports returned recommendation-level rows instead of the requested finding records. After two failed attempts, we are pausing further finding-level retrieval and pivoting to recommendation-level evidence as a practical proxy for recurring oversight topics (see Task 2 note).

- Preliminary recommendation-level evidence (from the attempted retrievals): 9 recommendation rows were returned across multiple reports. Early recurring topics visible in those recommendation texts include:
  - Inclusion of managed care payments in recovery audit programs / studies on RAC inclusion (appears in multiple GAO/OIG recommendations).
  - Overpayments and recovery actions, including reviewing and recovering overpayments and disenrolling members from managed care plans (several state comptroller reports cite specific dollar amounts in recommendations).
  - Identification and disenrollment of enrollees with concurrent out-of-state Medicaid enrollment.
  - Data, reporting, and coding gaps that impede tracking of services provided through managed care (for example, requests to require specific billing/reporting codes or managed-care reporting for program services).
  - Need for improved oversight guidance and removal of impediments to managed care audits (calls for expedited issuance of program integrity guidance and addressing audit impediments).

- Immediate implication: Because finding-level entries were not obtained, the next analytic step will synthesize themes from recommendation-level evidence (Task 3). We will quantify how many reports mention each theme, extract exemplar excerpts, and attempt to surface any monetary impacts tied to those recurring oversight topics.

---

# Research Findings — Update (Iteration 2)

---

- Recommendation-level retrieval (Task 003): Completed. We retrieved 9 recommendation rows across 7 distinct reports from the 23-report managed care corpus. These rows provided recommendation_id, report_id, full recommendation text, category/subcategory, related_finding_id where present, report title, audit organization, and publication_date. The 9 rows serve as the primary evidence for recurring oversight topics given finding-level rows were not available.

- Recurring oversight themes (synthesis of retrieved recommendations):
  1. Enrollment eligibility, disenrollment, and overpayment recoveries
     - Evidence: 3 recommendation rows across 3 distinct reports (report_ids 54, 53, 95).
     - Representative excerpts:
       - From report 54 (Office of the New York State Comptroller, 2025-06-18): "Review the $8.3 million in overpayments, disenroll the members from managed care plans, and make recoveries, as appropriate."
       - From report 53 (Office of the New York State Comptroller, 2024-02-01): "Recommendation 1: Review the $11.8 million in overpayments, disenroll the members from managed care plans, and make recoveries, as appropriate."
     - Notes: These recommendations explicitly connect recovery actions and disenrollment with quantified overpayments in two state reports.

  2. Consideration of managed care payments in Recovery Audit Contractor (RAC) activity / study cost-effectiveness
     - Evidence: 2 recommendation rows across 2 federal reports (report_ids 12 and 17).
     - Representative excerpts:
       - From report 12 (U.S. GAO, 2025-06-26): "CMS should conduct a cost-effectiveness study to determine whether to include payments to managed care plans in recovery audits."
       - From report 17 (U.S. GAO, 2023-06-28): "Conduct a study to determine the cost-effectiveness of including managed care payments in the RAC program."
     - Notes: These federal recommendations repeatedly urge study of RAC inclusion for managed care payments.

  3. Data, reporting, and coding gaps that impede tracking of managed-care-provided services
     - Evidence: 2 recommendation rows coming from a single California State Auditor report (report_id 39, 2024-02-15).
     - Representative excerpts:
       - "Establish or require exclusive CPSP-specific billing codes for managed care plans to enable accurate tracking of perinatal services..."
       - "Require managed care plans to report CPSP-related data and outcomes, and enable Health Care Services to analyze trends..."
     - Notes: These recs focus on creating billing/reporting mechanisms to improve oversight and measurement of program services.

  4. Audit impediments and need for program-integrity guidance
     - Evidence: 2 recommendation rows from one GAO report (report_id 28, 2018).
     - Representative excerpts:
       - "Address impediments to managed care audits."
       - "Expedite issuance of Medicaid managed care program integrity guidance."
     - Notes: This older GAO report highlights structural or policy barriers to effective managed care audits and calls for guidance issuance.

- Patterns by audit organization and year:
  - Federal auditors (GAO, OIG) emphasize systemic issues such as RAC inclusion and audit impediments (reports from 2018–2025).
  - State auditors (New York, California) emphasize concrete state-level issues: NY reports provide quantified overpayment recovery recommendations; CA report focuses on data/billing codes to track specific program services.

- Monetary amounts observed:
  - $8.3 million (recommendation in report_id 54 — NY, 2025)
  - $11.8 million (recommendation in report_id 53 — NY, 2024)
  - These amounts are mentioned in recommendation text as overpayments associated with managed-care enrollment and recovery actions.

- Limitations and provenance:
  - Sample size is small: 9 recommendation rows across 7 reports (from a 23-report corpus). Recommendations concentrated within some reports, which limits how representative these themes are across the entire managed care corpus.
  - Findings-level entries were not available after two retrieval attempts; recommendations are being used as a proxy for recurring oversight topics. This pivot should be explicitly stated when reporting conclusions.
  - All claims above are traceable to the retrieved recommendation rows (recommendation text, report title, audit organization, and publication_date). If the user requests, we can (a) reattempt finding-level retrieval with a narrowed schema mapping, or (b) expand keyword matching across the full corpus to increase N.

- Next step (Task 005): Draft the final user-facing narrative listing the recurring oversight findings/topics, include 1–2 exemplar citations per theme (report title + excerpt), numeric counts, and a limitations paragraph. Task 005 is pending.
