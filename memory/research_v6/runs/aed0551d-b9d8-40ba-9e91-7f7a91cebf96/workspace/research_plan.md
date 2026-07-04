# Research Plan

## Question
Across Medicaid managed care reports, what recurring oversight findings appear, which states show highest severity patterns, and what recommendation themes are most common?

## Status
incomplete

## Tasks

### Task 1
- **ID:** task_001
- **Description:** Initial broad identification of reports that reference "Medicaid managed care" across title, scope, and curated keywords to define the analysis corpus.
- **Data need:** for matched reports: report unique id, title, state (or 'US'), audit organization, publication_date, scope/excerpt text, list of curated keywords/tags.
- **Status:** skipped
- **Notes:** Attempted but SQL retrieval failed repeatedly (syntax/limit error). Replaced with a more incremental approach (keyword discovery then targeted retrieval).
- **Depends on:** none

### Task 2
- **ID:** task_004
- **Description:** Retrieve active+visible reports explicitly tagged via curated keywords as related to managed care (curated-keyword based report list).
- **Data need:** report id, title, state, audit organization, publication_date, scope/excerpt, curated keywords.
- **Status:** skipped
- **Notes:** Multiple SQL attempts failed; pivoting to a two-step approach: (A) discover which curated keywords reference managed care, (B) fetch reports by those specific keywords.
- **Depends on:** none

### Task 3
- **ID:** task_007
- **Description:** Identify curated keywords that reference managed care and quantify how many active+visible reports are associated with each keyword (keyword discovery + counts).
- **Data need:** keyword id, keyword text, count of associated active+visible reports, sample list of associated report ids or titles (up to 10) for context.
- **Status:** complete
- **Notes:** Retrieval succeeded and returned 6 matching keywords with associated report counts and sample report titles/ids. Use these keywords to drive targeted report retrieval in the next task.
- **Depends on:** none

### Task 4
- **ID:** task_008
- **Description:** Retrieve full report metadata for reports associated with the managed-care-related curated keywords identified in Task 3.
- **Data need:** report id, title, state, audit organization, publication_date, scope/excerpt, full list of curated keywords for each returned report.
- **Status:** pending
- **Notes:** Will use the keyword ids/texts from Task 3 as the selection set. Success requires returning at least the set of reports listed as samples in Task 3; target retrieving all associated active+visible reports for those keywords.
- **Depends on:** task_007

### Task 5
- **ID:** task_009
- **Description:** Extract findings (issue-level evidence) from the managed-care report set identified in Task 4.
- **Data need:** finding id, report id, finding text, severity_score, severity_label, extracted_amount_cents (if present), financial_impact (if present).
- **Status:** pending
- **Notes:** Important to exclude NULL severity_scores from averages but report counts of NULLs. Success: retrieve all findings for the report set so we can do theme extraction and severity analysis.
- **Depends on:** task_008

### Task 6
- **ID:** task_010
- **Description:** Compute state-level severity patterns across findings from Task 5: counts and central tendency of severity, and counts of high-severity findings.
- **Data need:** for each state: number of findings, number of reports, mean severity_score, median severity_score, count of high-severity findings (severity_score >= 8), count of findings with NULL severity_score.
- **Status:** pending
- **Notes:** Success criteria: produce a ranked list of states by (a) count of high-severity findings and (b) median severity_score; report counts and sample report ids for the top states.
- **Depends on:** task_009

### Task 7
- **ID:** task_011
- **Description:** Aggregate recommendation themes across the managed-care report set and count prevalence by category/subcategory.
- **Data need:** recommendation id, report id, recommendation text, category, subcategory, related_finding_id (where present); counts per category/subcategory and sample recommendation texts for top themes.
- **Status:** pending
- **Notes:** Success: identify the top 5 recommendation themes and provide representative recommendation text examples.
- **Depends on:** task_009

### Task 8
- **ID:** task_012
- **Description:** Synthesize final answers: (1) recurring oversight finding themes across Medicaid managed care reports, (2) states showing the highest severity patterns, and (3) most common recommendation themes, with representative examples and mapping of recommendations to findings.
- **Data need:** aggregated theme counts from Task 5 and Task 11 results; top states from Task 6; representative finding and recommendation texts (1–3 examples per top theme), and counts linking themes to states.
- **Status:** pending
- **Notes:** This is the final synthesis step. Success: produce a clear, evidence-grounded narrative answering the user's three sub-questions with counts, state rankings, and representative text excerpts.
- **Depends on:** task_010, task_011, task_009


## Next steps / execution plan
1. Use Task 3 results (complete) to run Task 4 (retrieve full report metadata for the discovered keywords).  
2. After Task 4 completes, run Task 5 to extract findings from that report set.  
3. Then run Task 6 and Task 7 in parallel to compute state severity patterns and aggregate recommendations, respectively.  
4. Finally, run Task 8 to synthesize and produce the final, user-facing answer.

Notes on error handling and past failures:
- Early broad searches (Tasks 1 and 2) failed due to repeated SQL retrieval errors. I simplified to a focused keyword-discovery query (Task 3) which succeeded. If subsequent queries encounter similar SQL-level issues, we will further simplify selection steps (for example, work iteratively by specific keyword ids or small batches of report ids).

