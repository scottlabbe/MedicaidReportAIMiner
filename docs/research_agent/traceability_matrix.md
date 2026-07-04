# Traceability Matrix

## Purpose

Map analyst questions to query tools and eval coverage so changes have an explicit blast radius.

| Research Question | Primary Tool(s) | Supporting Tool(s) | SQL Eval Coverage | Agent Eval Coverage |
|---|---|---|---|---|
| Most common recommendation categories and financial impact | `recommendation_categories` | `significant_findings` | `agg_01`, `agg_02`, `agg_03`, `agg_04` | `plan_01`, `quality_01` |
| Rising themes over time | `theme_trends` | `reports_filtered` | `trend_01`, `trend_02`, `trend_03` | `plan_01` |
| Keyword clusters linked to severe outcomes | `keyword_severity_correlation` | `significant_findings` | `corr_01`, `corr_02`, `corr_03` | `quality_01` |
| Federal vs state differences | `federal_vs_state` | `full_context`, `reports_filtered` | `comp_01`, `comp_02`, `comp_03` | `plan_02` |
| Most significant findings (recent window) | `significant_findings` | `reports_filtered` | `rank_01`, `rank_02`, `rank_03` | `quality_01` |
| Scoped report retrieval by filters | `reports_filtered` | `full_context` | `filter_01`, `filter_02`, `filter_03`, `filter_04` | `plan_01`, `plan_02` |
| Broad synthesis over all scoped reports | `full_context` | `theme_trends` | `context_01`, `context_02` | `quality_01` |
| Boundary/invalid input handling | multiple | multiple | `edge_01`, `edge_02`, `edge_03` | `clarify_01`, `safety_01` |

## Change Impact Rule

If a tool changes:

1. Update this matrix row(s).
2. Re-run affected eval cases first (targeted).
3. Re-run full suite.
4. Document expected behavior differences in PR notes.
