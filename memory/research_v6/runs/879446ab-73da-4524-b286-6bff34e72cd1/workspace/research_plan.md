# Research Plan

## Question
Across Medicaid managed care reports, what recurring oversight findings appear, which states show highest severity patterns, and what recommendation themes are most common?

## Status
incomplete

## Tasks

### Task 1
- **ID:** task_100
- **Description:** Initial targeted retrieval of active+visible reports filtered by managed-care keywords (attempted but failed). Purpose was to directly return reports whose title/scope match managed-care keywords.
- **Data need:** report identifier, report title, state code, audit organization, publication date, short scope text, lifecycle_status, hidden flag (active+visible only).
- **Status:** skipped
- **Notes:** The targeted query against the database failed repeatedly (syntax/engine issue in prior attempts). Replaced by a simpler retrieval that returns all active+visible report metadata (see task_101).
- **Depends on:** none

### Task 2
- **ID:** task_101
- **Description:** Retrieve metadata for all active+visible reports (no topical filtering) so the analyst can identify which reports are about Medicaid managed care.
- **Data need:** report identifier, report title, state code, audit organization, publication date, short scope text, lifecycle_status, hidden flag (active+visible only).
- **Status:** complete
- **Notes:** SQL Agent returned 109 active+visible report rows. This full listing is the source for identifying the managed-care subset. (Execution performed by SQL Agent; results available in task output.)
- **Depends on:** none

### Task 3
- **ID:** task_102
- **Description:** From the active+visible metadata, identify and vet which reports are directly about Medicaid managed care (explicit managed care in title or scope or strongly indicated by scope text).
- **Data need:** report_id, report_title, audit_scope text for each active+visible report; list of candidate managed-care report_ids; list of borderline cases; recommended keywords to guide findings/recommendations retrieval.
- **Status:** complete
- **Notes:** Analyst identified at least five clear managed-care reports and produced recommended keywords for downstream retrieval (see new findings). This satisfies the success criterion for having a vetted managed-care report list (>=5).
- **Depends on:** task_101

### Task 4
- **ID:** task_103
- **Description:** Retrieve finding-level records for the vetted managed-care reports (consolidated attempt - replaced by per-report subtasks after failures).
- **Data need:** finding identifier, report identifier (to map to report metadata), finding_text, severity_score (0-10), severity_label (categorical), extracted_amount_cents, financial_impact. Use the vetted report_id list to filter. Include NULL severity_score rows flagged separately.
- **Status:** skipped
- **Notes:** Multiple SQL retrieval attempts failed due to bind/connection errors. Per failure-handling rules, this consolidated retrieval is split into per-report retrieval subtasks (task_103a..task_103e). See notes and new tasks below.
- **Depends on:** task_102

### Task 5
- **ID:** task_103a
- **Description:** Retrieve finding-level records for vetted managed-care report_id 23 (single-report retrieval to avoid bind-array issues).
- **Data need:** finding identifier, report identifier (23), finding_text, severity_score, severity_label, extracted_amount_cents, financial_impact; include report title and state mapping for report_id 23; flag NULL severity_score rows.
- **Status:** pending
- **Notes:** Created after consolidated retrieval failed. Success criteria: return all finding rows for report_id 23 with listed fields.
- **Depends on:** task_102

### Task 6
- **ID:** task_103b
- **Description:** Retrieve finding-level records for vetted managed-care report_id 28 (single-report retrieval).
- **Data need:** finding identifier, report identifier (28), finding_text, severity_score, severity_label, extracted_amount_cents, financial_impact; include report title and state mapping for report_id 28; flag NULL severity_score rows.
- **Status:** pending
- **Notes:** Success criteria: return all finding rows for report_id 28 with listed fields.
- **Depends on:** task_102

### Task 7
- **ID:** task_103c
- **Description:** Retrieve finding-level records for vetted managed-care report_id 6 (single-report retrieval).
- **Data need:** finding identifier, report identifier (6), finding_text, severity_score, severity_label, extracted_amount_cents, financial_impact; include report title and state mapping for report_id 6; flag NULL severity_score rows.
- **Status:** pending
- **Notes:** Success criteria: return all finding rows for report_id 6 with listed fields.
- **Depends on:** task_102

### Task 8
- **ID:** task_103d
- **Description:** Retrieve finding-level records for vetted managed-care report_id 26 (single-report retrieval).
- **Data need:** finding identifier, report identifier (26), finding_text, severity_score, severity_label, extracted_amount_cents, financial_impact; include report title and state mapping for report_id 26; flag NULL severity_score rows.
- **Status:** pending
- **Notes:** Success criteria: return all finding rows for report_id 26 with listed fields.
- **Depends on:** task_102

### Task 9
- **ID:** task_103e
- **Description:** Retrieve finding-level records for vetted managed-care report_id 79 (single-report retrieval).
- **Data need:** finding identifier, report identifier (79), finding_text, severity_score, severity_label, extracted_amount_cents, financial_impact; include report title and state mapping for report_id 79; flag NULL severity_score rows.
- **Status:** pending
- **Notes:** Success criteria: return all finding rows for report_id 79 with listed fields.
- **Depends on:** task_102

### Task 10
- **ID:** task_104
- **Description:** Thematic analysis of recurring oversight findings across the managed-care findings corpus.
- **Data need:** for each finding: finding_text and report_id; aggregated counts of findings matching thematic buckets (e.g., payment/capitation errors, encounter data completeness, network adequacy, prior authorization/process controls, provider enrollment/credentialing, pharmacy/PBM oversight, death/concurrent enrollment errors); top example finding_text for each theme; frequency and share of total findings for each theme.
- **Status:** pending
- **Notes:** Success criteria: produce a ranked list of recurring oversight themes with example findings and counts that demonstrate recurrence.
- **Depends on:** task_103a, task_103b, task_103c, task_103d, task_103e

### Task 11
- **ID:** task_105
- **Description:** State-level severity analysis to identify which states show the highest severity patterns in managed-care findings.
- **Data need:** mapping of findings to report state (from report metadata), severity_score distributions by state (count, mean excluding NULLs, median excluding NULLs), count of high-severity findings (severity_score >= 8) by state, count of NULL severity_score by state, and number of findings per state (to contextualize severity rates).
- **Status:** pending
- **Notes:** Success criteria: identify top states by (a) absolute number of high-severity findings and (b) average/median severity (with NULL counts reported). Will flag small-sample states to avoid overinterpreting few observations.
- **Depends on:** task_103a, task_103b, task_103c, task_103d, task_103e, task_101

### Task 12
- **ID:** task_106
- **Description:** Retrieve recommendation-level records for the vetted managed-care reports (consolidated attempt - replaced by per-report subtasks after failures).
- **Data need:** recommendation identifier, report identifier, recommendation_text, category, subcategory, related_finding_id. Use the vetted report_id list to filter.
- **Status:** skipped
- **Notes:** Consolidated recommendation retrieval failed with bind/connection errors. Split into per-report retrieval subtasks (task_106a..task_106e) to avoid parameter-binding issues.
- **Depends on:** task_102

### Task 13
- **ID:** task_106a
- **Description:** Retrieve recommendation-level records for vetted managed-care report_id 23 (single-report retrieval).
- **Data need:** recommendation identifier, report identifier (23), recommendation_text, category, subcategory, related_finding_id (if available); include report title and state mapping for report_id 23.
- **Status:** pending
- **Notes:** Success criteria: return all recommendation rows for report_id 23 with the listed fields.
- **Depends on:** task_102

### Task 14
- **ID:** task_106b
- **Description:** Retrieve recommendation-level records for vetted managed-care report_id 28 (single-report retrieval).
- **Data need:** recommendation identifier, report identifier (28), recommendation_text, category, subcategory, related_finding_id (if available); include report title and state mapping for report_id 28.
- **Status:** pending
- **Notes:** Success criteria: return all recommendation rows for report_id 28 with the listed fields.
- **Depends on:** task_102

### Task 15
- **ID:** task_106c
- **Description:** Retrieve recommendation-level records for vetted managed-care report_id 6 (single-report retrieval).
- **Data need:** recommendation identifier, report identifier (6), recommendation_text, category, subcategory, related_finding_id (if available); include report title and state mapping for report_id 6.
- **Status:** pending
- **Notes:** Success criteria: return all recommendation rows for report_id 6 with the listed fields.
- **Depends on:** task_102

### Task 16
- **ID:** task_106d
- **Description:** Retrieve recommendation-level records for vetted managed-care report_id 26 (single-report retrieval).
- **Data need:** recommendation identifier, report identifier (26), recommendation_text, category, subcategory, related_finding_id (if available); include report title and state mapping for report_id 26.
- **Status:** pending
- **Notes:** Success criteria: return all recommendation rows for report_id 26 with the listed fields.
- **Depends on:** task_102

### Task 17
- **ID:** task_106e
- **Description:** Retrieve recommendation-level records for vetted managed-care report_id 79 (single-report retrieval).
- **Data need:** recommendation identifier, report identifier (79), recommendation_text, category, subcategory, related_finding_id (if available); include report title and state mapping for report_id 79.
- **Status:** pending
- **Notes:** Success criteria: return all recommendation rows for report_id 79 with the listed fields.
- **Depends on:** task_102

### Task 18
- **ID:** task_107
- **Description:** Aggregate and classify recommendation themes to determine which recommendation types are most common across managed-care reports.
- **Data need:** aggregated counts of recommendations by category and subcategory, sample recommendation_text for top categories, mapping between recommendation themes and finding themes where available.
- **Status:** pending
- **Notes:** Success criteria: ranked list of recommendation themes with counts and examples (e.g., strengthen contract monitoring, improve encounter data validation, tighten prior authorization controls, reconcile capitation payments, enhance provider enrollment controls, strengthen PBM oversight).
- **Depends on:** task_106a, task_106b, task_106c, task_106d, task_106e, task_103a, task_103b, task_103c, task_103d, task_103e

### Task 19
- **ID:** task_108
- **Description:** Synthesize results into the final answer: (1) recurring oversight findings, (2) states with highest severity patterns, and (3) most common recommendation themes; include example findings/recommendations and citations to report_ids.
- **Data need:** outputs from thematic finding analysis (task_104), state severity analysis (task_105), and recommendation themes aggregation (task_107); example texts and report citations to ground claims.
- **Status:** pending
- **Notes:** Success criteria: a grounded, traceable narrative that answers the user's question with counts, ranked lists, example excerpts, and references to specific report_ids.
- **Depends on:** task_104, task_105, task_107


# Next steps
- Execute the new per-report retrieval tasks (task_103a..task_103e for findings and task_106a..task_106e for recommendations). These single-report retrievals were created because the earlier consolidated retrievals (task_103 and task_106) failed repeatedly due to bind/connection errors.
- After the per-report retrievals return results, the Analyst will perform thematic (task_104) and state severity (task_105) analyses and aggregate recommendation themes (task_107). Finally, task_108 will synthesize the findings into the user's answer.
