# Simplified Research Agent Runtime

The active implementation is isolated under `services/research_agent/`. It reads
active, visible reports and their existing findings and recommendations. It does
not import or call report-ingestion, queue-processing, extraction, embedding, or
enrichment services.

## API

- `POST /api/research/v6/ask`
- Compatibility alias: `POST /api/research/ask`
- Required JSON field: `query`
- Optional JSON field: `debug`

Enable the route with:

```bash
RESEARCH_AGENT_SIMPLIFIED_ENABLED=true
```

`RESEARCH_AGENT_V6_ENABLED=true` is accepted as a compatibility fallback.

## Runtime flow

1. Parse topic, dates, jurisdictions, and requested analysis dimensions.
2. Discover the active, visible report population with deterministic read-only SQL.
3. Retrieve typed finding and recommendation evidence using independent database sessions.
4. Deduplicate evidence and reduce it into themes and requested metrics.
5. Write a readable, evidence-rich report, optionally using the explicitly enabled OpenAI writer.
6. Enforce citation, repetition, caveat, process-language, number-support, and length checks.
7. Fall back to the deterministic writer if model output fails validation.

Database errors and no-evidence results return short status messages instead of
being formatted as research reports. Internal diagnostics are written to
`memory/research_agent/runs/` by default and are never stored in ingestion tables.

## Quality controls

- Default maximum of five displayed themes.
- Evidence-rich reports target 1,200–1,800 words, with a 2,000-word ceiling.
- Reports with at least four themes and eight sources must contain at least 900 words.
- Maximum two caveat phrases.
- Maximum one scope note of 80 words.
- Inline report citations use `[R<report_id>]`.
- Reports require an H1 title plus Executive Summary, Key Findings, Financial Exposure,
  Priority Audit Procedures, Questions for Agency Leaders, Scope and Evidence, and Sources.
- Public reports reject internal task, SQL, retry, and database-session language.
- Public reports reject invalid control characters and null source placeholders.
- Monetary claims must match structured evidence or a cited evidence excerpt.

## Configuration

- `RESEARCH_AGENT_USE_LLM_WRITER` (default `false`; enabling it sends the reduced evidence bundle to OpenAI)
- `RESEARCH_AGENT_WRITER_MODEL` (default `gpt-5-mini`)
- `RESEARCH_AGENT_STATEMENT_TIMEOUT_MS` (default `30000`)
- `RESEARCH_AGENT_REPORT_LIMIT` (default `25`; ranked by topic-term matches)
- `RESEARCH_AGENT_EVIDENCE_LIMIT` (default `500`)
- `RESEARCH_AGENT_MAX_THEMES` (default `5`)
- `RESEARCH_AGENT_MIN_LONG_REPORT_WORDS` (default `900`)
- `RESEARCH_AGENT_MAX_REPORT_WORDS` (default `2000`)
- `RESEARCH_AGENT_MAX_SCOPE_NOTE_WORDS` (default `80`)
- `RESEARCH_AGENT_MAX_CAVEAT_PHRASES` (default `2`)
- `RESEARCH_AGENT_PERSIST_ARTIFACTS` (default `true`)
- `RESEARCH_AGENT_ARTIFACT_ROOT` (default `memory/research_agent/runs`)
