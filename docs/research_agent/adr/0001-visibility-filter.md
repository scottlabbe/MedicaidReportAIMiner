# ADR 0001: Active Visibility Filter

## Status
Accepted

## Context

Query tools need a consistent corpus definition for analysis outputs.
Routes and RAG features already rely on active lifecycle semantics.

## Decision

Use this filter for research query patterns:

- `hidden = false`
- `lifecycle_status = 'active'`

## Consequences

- Excluded/quarantined reports are not part of analysis by default.
- Eval expectations must assume active-only corpus.
- Any future deviation requires explicit query parameterization and eval coverage.

