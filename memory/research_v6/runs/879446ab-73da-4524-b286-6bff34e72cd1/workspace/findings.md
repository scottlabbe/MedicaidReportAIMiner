# Research Findings

---

# Research Findings

1) Corpus retrieval status
- The SQL Agent retrieved 109 active+visible reports (full metadata) to serve as the working corpus for topical filtering and downstream retrieval.

2) Vetted managed-care reports (clear matches)
- report_id 23 — "Performance Audit of Medicaid Managed Care Organizations for Fiscal Year 2016" (IL)
- report_id 28 — "Medicaid Managed Care Improvements Needed to Better Oversee Payment Risks" (US GAO)
- report_id 6  — "An Audit Report on Medicaid Managed Care Contract Processes at the Health and Human Services Commission" (TX)
- report_id 26 — "Medicaid Managed Care Contract Processes at the Health and Human Services Commission" (TX)
- report_id 79 — "Medicaid Managed Care Program" (MO)

These five reports meet the success criterion (>=5) for a managed-care subset and will be included along with other reports whose scope text references managed care or MCOs.

3) Borderline cases
- Some reports have topics that overlap managed-care oversight (e.g., capitation payment errors, concurrent enrollment, encounter data reviews) but do not include "managed care" explicitly in the title; the Analyst recommends reviewing scope texts for additional matches.

4) Recommended keywords for findings/recommendation retrieval
- managed care, Medicaid managed care, MCO, capitation, capitation payments, encounter data, encounter data completeness, medical loss ratio, contract monitoring, provider network, prior authorization, network adequacy, provider enrollment, PBM, pharmacy benefit manager, death/concurrent enrollment.

5) Method note
- An initial targeted, keyword-filtered retrieval failed and was replaced by a successful full active+visible metadata retrieval. Downstream retrievals (finding and recommendation pulls) will use the vetted report_id list plus the recommended keywords to ensure comprehensive coverage.
