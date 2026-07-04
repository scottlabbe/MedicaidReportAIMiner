# Research Agent Change Checklist

Use this for any query/eval/schema change.

## Required Before Merge

- [ ] Updated tool contract in `docs/research_agent/tool_catalog.md`
- [ ] Updated measurement rationale in `docs/research_agent/eval_spec.md` or `eval_case_metadata.json`
- [ ] Updated `traceability_matrix.md` if tool/question mapping changed
- [ ] Added/updated eval cases in `golden_test_set.json` for changed behavior
- [ ] Verified `run_eval.py` still emits intent/importance/failure-impact metadata
- [ ] Verified eval trace fields are preserved: `sql_template`, `sql_params`, `result_preview`
- [ ] Ran targeted eval for impacted case IDs/categories
- [ ] Ran full eval suite and reviewed failures in `/research-eval`
- [ ] Added/updated ADR if change affects core architecture/assumptions
- [ ] If orchestration behavior changed: updated `agent_eval_set.json` and re-ran `run_agent_eval.py`
- [ ] If orchestration policy changed: updated ADR `0004-agents-sdk-orchestration.md`

## Schema/Enrichment Specific

- [ ] Migration script added and idempotent
- [ ] Backfill strategy documented
- [ ] Query behavior for pre-backfill rows is defined
- [ ] Rollback/failure behavior is documented

## Acceptance Bar

Changes are complete only when:

1. Query behavior is documented as a contract.
2. Evals explain business significance of failures.
3. Traceability from question -> tool -> eval exists and is current.
