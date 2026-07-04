# Research Agent v5

Postgres-only, stand-alone research runtime for Medicaid audit corpus analysis.

This agent replaces the runtime behavior behind `POST /api/research/v4/ask` while preserving endpoint compatibility in the app interface.

## Goals

- Keep research strictly scoped to the local Postgres Medicaid audit corpus.
- Run autonomous research with exactly 3 parallel researchers.
- Produce factual, citation-backed output with explicit relevance bands:
  - `adequate` when score `> 55`
  - `sparse` when score `> 20` and `<= 55`
  - `none` when score `<= 20`
- Return useful sparse/none responses instead of forcing a full narrative.
- Enforce a hard estimated per-run budget cap (default `$3.00`).
- Maintain reviewable learning and run memory in JSON/Markdown files.
- Support optional topic-agnostic LLM loop orchestration for iterative task expansion.

## Where It Is Wired

- Endpoint: `POST /api/research/v4/ask`
  - Route implementation: `/Users/scottlabbe/Projects/MedicaidReportAIMiner/app/routes/report_routes.py`
- Run history pages:
  - `/research-v4-runs` (now v5-backed)
  - `/research-v5-runs` (alias)

## Module Map

- `config.py`
  - Environment-driven runtime knobs (parallelism, retries, thresholds, budget, memory root).
- `types.py`
  - Pydantic contracts for request, plan, attempts, question results, report response, grounding objects.
- `planner.py`
  - Deterministic question planner; always emits exactly 3 research questions (`Q1..Q3`).
- `llm_agents.py`
  - Topic-agnostic LLM director, SQL planner, reflector, and writer used by optional loop mode.
  - Writer now emits optional structured artifacts:
    - `report_outline`
    - `report_sections`
    - `claim_audit`
- `researcher.py`
  - Deterministic corpus retrieval worker with retry loop and relevance scoring.
- `composer.py`
  - Builds report body (`none`, `sparse`, `adequate`) + appendix and grounding payloads.
- `orchestrator.py`
  - Coordinates planner -> parallel workers -> grounding -> composer -> response.
- `memory.py`
  - Writes run artifact files under `memory/research_v5/runs/<run_id>/...`.
- `learning.py`
  - Maintains append-only learning logs and rule promotion files in `memory/research_v5/learning`.
- `persistence.py`
  - Writes full v5 run trace to DB tables.
- `json_utils.py`
  - JSON serialization helpers.

## Runtime Workflow

1. Route validates request (`query`, `report_mode`, `include_appendix`, `debug`, optional `user_filters`).
2. Orchestrator starts with correlation ID and budget tracker.
3. Active learning rules + compact recent run summaries (last 20) are loaded.
4. Planner emits exactly 3 questions.
5. Three researchers run in parallel:
  - each branch: max `1 initial + 3 retries` (4 attempts max)
  - each attempt reserves estimated budget
  - branch exits early when relevance `> 55`
6. Grounding is built from matched reports/evidence:
  - citations
  - optional quotes/snippets
  - claim support links
7. Report-level relevance score is computed as:
  - `max(best_relevance_score across 3 questions)`
8. Report band is assigned (`none`/`sparse`/`adequate`) from thresholds.
9. Composer generates:
  - public report markdown
  - optional appendix markdown
10. Route persists DB trace, writes run memory files, applies learning updates, and returns JSON response.

### Optional LLM Loop Mode

When `RESEARCH_AGENT_V5_LLM_LOOP=true`, orchestration switches to iterative task-graph mode:

1. Director creates topic-agnostic initial tasks from the query.
2. Up to 3 tasks run in parallel per iteration.
3. SQL planner proposes safe read-only SQL per task.
4. SQL is safety-validated and executed.
5. Reflector evaluates sufficiency and can add follow-up tasks.
6. Dependency-aware scheduler runs only ready tasks (parent tasks must complete first).
7. Loop continues until coverage is sufficient, task/budget/time limits hit, or no useful ready tasks remain.
8. Grounding gate downgrades output if report-level citations are insufficient.
9. Writer can produce dynamic report structure from accumulated evidence.

## Research Strategy (Deterministic)

Per question attempt, worker combines:

- Lexical report matching (title/insight/scope/objective fields).
- Findings/recommendations text matching.
- Optional semantic chunk search (pgvector) if `OPENAI_API_KEY` is present for query embedding.
- Active-only corpus filter:
  - `hidden = false`
  - `lifecycle_status = 'active'`

Scoring is heuristic and bounded to 0..100:

- lexical signal
- finding/recommendation bonuses
- semantic similarity bonus (if available)

## Response Contract (v5 additions)

Returned from `POST /api/research/v4/ask`:

- `report_band`: `none | sparse | adequate`
- `report_relevance_score`: `0..100`
- `observations`: list of grounded observations
- `matched_reports`: report metadata with per-report relevance
- `run_memory_paths`: absolute file paths for main run artifacts
- `learning_updates`: applied/new/promoted rule IDs

Compatibility fields retained:

- `report_markdown`
- `report_markdown_public`
- `report_appendix_markdown`
- `subquestion_results` (compat projection from v5 `question_results`)
- `citations`, `quotes`, `claim_support`
- `overall_confidence`, `limitations`, `trace_summary`

Additional phase-2 synthesis fields:

- `report_outline`: ordered section titles
- `report_sections`: structured section payloads for auditor review
- `claim_audit`: per-claim support status, references, and rationale
- `grounding_warnings`: normalization warnings from citation/quote validation
- `grounding_stats`: distinct report count, citation count, grounding ratio
- `task_diagnostics`: per-task diagnostics (`row_count`, `matched_report_count`, `grounding_ratio`, `skip_reason`, `error_class`)

## Band Behavior

- `none`:
  - brief “no sufficiently related reports found” response
  - no speculative claims
- `sparse`:
  - brief observational output
  - mentions low corpus relevance explicitly
  - includes closest reports/citations when available
- `adequate`:
  - fuller narrative with grounded findings and source discussion

## Budget and Retry Controls

- Hard estimated run budget default: `$3.00`
- Budget is reserved before planner/research attempts/synthesizer.
- If projected spend exceeds cap:
  - stop further retries
  - synthesize best available result
  - mark run `partial` with `budget_stop_reason = "cost_cap"`

Note: budget is estimated, not provider-billed actuals.

## Memory and Context

### Runtime context loading

Prompt inputs are intentionally bounded to:

- active rules (`rules.active.json`)
- compact summaries from last 20 runs
- current run artifacts

Full historical scratchpads are not loaded into prompts.

### Run artifact files

Under `memory/research_v5/runs/<run_id>/`:

- `run_manifest.json`
- `planner.json`
- `scratchpad.md`
- `researchers/R1.json`
- `researchers/R2.json`
- `researchers/R3.json`
- `evidence_ledger.json`
- `final_report.md`
- `final_report.json`

### Learning files

Under `memory/research_v5/learning/`:

- `learning_log.jsonl` (append-only)
- `rules.candidates.json`
- `rules.active.json`
- `review.md`

Promotion rule: candidate is promoted after at least 3 supporting runs with non-degrading relevance trend.

## Persistence Model

Tables added by migration `add_research_agent_v5_tables.py`:

- `research_agent_v5_runs`
- `research_agent_v5_questions`
- `research_agent_v5_attempts`
- `research_agent_v5_events`
- `research_agent_v5_learning_updates`

Phase-2 persistence (`add_research_v5_phase2_reporting.py`):

- New columns on `research_agent_v5_runs`:
  - `report_outline_payload`
  - `report_sections_payload`
  - `claim_audit_payload`
  - `grounding_warnings_payload`
- New tables:
  - `research_agent_v5_sections`
  - `research_agent_v5_claim_audit`

v4 tables remain for historical inspection.

## Feature Flags and Key Env Vars

- `RESEARCH_AGENT_V5_ENABLED=true`
  - fallback compatibility: `RESEARCH_AGENT_V4_ENABLED=true` also enables route execution
- `RESEARCH_AGENT_V5_MAX_PARALLEL` (default `3`)
- `RESEARCH_AGENT_V5_MAX_RETRIES` (default `3`)
- `RESEARCH_AGENT_V5_PER_TASK_BUDGET_S` (default `45`)
- `RESEARCH_AGENT_V5_BUDGET_LIMIT_USD` (default `3.0`)
- `RESEARCH_AGENT_V5_ADEQUATE_THRESHOLD` (default `55`)
- `RESEARCH_AGENT_V5_SPARSE_THRESHOLD` (default `20`)
- `RESEARCH_AGENT_V5_MEMORY_ROOT` (default `memory/research_v5`)

## Operational Notes

- This is DB-only research. No web retrieval is executed in v5.
- Excluded/hidden reports are filtered out by design.
- If vector retrieval is unavailable (for example missing embedding key), lexical/finding/recommendation retrieval still runs.
- UI run views currently use the existing v4 templates but are populated from v5 tables/fields.

## Future Extension Seam

To add web search later without breaking current behavior:

- introduce source adapters in worker stage (`db`, `web`) with strict source tagging
- keep grounding contract unchanged (`citations`, `claim_support`)
- keep abstention/band policy unchanged so low-evidence behavior remains predictable
