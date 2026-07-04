# Research Agent Documentation

This folder is the source of truth for research-agent query tools, evaluation intent, and safe change process.

## Documents

- `tool_catalog.md`: Query tools, enrichment tools, and their contracts.
- `eval_spec.md`: What each eval case measures, why it matters, and failure impact.
- `traceability_matrix.md`: Research questions -> tools -> eval coverage.
- `change_checklist.md`: Required updates when editing queries/evals/schema.
- `adr/`: Architecture Decision Records for key design choices.

## Scope

This documentation covers Phase 0.5 SQL/eval infrastructure:

- SQL query patterns in `services/research/query_patterns.py`
- Dispatch in `services/research/query_runner.py`
- Golden tests in `services/research/eval/golden_test_set.json`
- Eval runtime in `services/research/eval/run_eval.py`
- Enrichment jobs:
  - `services/research/eval/batch_enrich_dollars.py`
  - `services/research/eval/batch_categorize_recommendations.py`
- In-app evaluation UI at `/research-eval`

Research Agent v3 orchestration documentation:

- Agent architecture blueprint: `research_agent_blueprint.md`
- Agent evaluation spec: `agent_eval_spec.md`
- Orchestration ADR: `adr/0004-agents-sdk-orchestration.md`
- Agent eval artifacts:
  - `services/research/eval/agent_eval_set.json`
  - `services/research/eval/run_agent_eval.py`

## Operating Model

1. Query tools are treated as contracts (stable inputs/outputs).
2. Eval cases are treated as behavioral assertions with explicit business significance.
3. Orchestration behavior is evaluated separately from SQL tool correctness.
4. Any code change affecting contract behavior must update docs + evals in the same change.

## Fast Start

1. Run migrations and enrichment jobs.
2. Run eval suite.
3. Review `/research-eval` for pass/fail and case intent details.
4. Use `change_checklist.md` before merging any query/eval changes.

## Research Agent v4 (Narrative Reports)

`research_v4` now supports a narrative-first report surface with citations and an optional technical appendix.

### Endpoint

- `POST /api/research/v4/ask`

### Required Request Fields

- `query` (string)
- `report_mode` (`brief` or `deep`)

### Optional Request Fields

- `report_style` (`narrative` or `technical`, default `narrative`)
- `include_appendix` (boolean, default `true`)
- `user_filters` (object)
- `max_subquestions` (1..3, currently capped at 3)
- `debug` (boolean)

### Response Fields (v4)

- `report_markdown` (backward-compatible alias to public narrative body)
- `report_markdown_public` (canonical user-facing report body)
- `report_appendix_markdown` (methods/confidence/query trace; empty when `include_appendix=false`)
- `citations` (structured source metadata)
- `quotes` (optional source snippets)
- `claim_support` (claim-to-citation mapping)
- Existing fields retained: `subquestion_results`, `overall_confidence`, `limitations`, `trace_summary`, `run_id`, `correlation_id`

### Feature Flags

- `RESEARCH_AGENT_V4_ENABLED=true`
- `RESEARCH_AGENT_V4_NARRATIVE_REPORTS=true` (defaults to true; set false to force technical synthesizer path)

### Migrations

Run both migrations for a full v4 deployment:

```bash
python migrations/add_research_agent_v4_tables.py
python migrations/add_research_v4_narrative_fields.py
```

### Notes

- SQL/verifier internals are unchanged; presentation is what changed.
- Confidence and SQL process details are intended for appendix/debug, not core narrative sections.
