# ADR 0004: Agents SDK Orchestration With Bounded Tool Execution

## Status
Accepted

## Context

The project has stable SQL query contracts and eval coverage but needs higher versatility than direct pattern dispatch.

A single-agent approach risks weak decomposition and lower citation discipline. Full DB exposure or freeform SQL would reduce safety and reliability.

## Decision

Adopt a multi-stage orchestration pipeline:

1. `PlannerAgent` for intent decomposition and step planning.
2. `PolicyGate` for tool/parameter validation.
3. `SearchAgent` for execution via a single adapter into existing query contracts.
4. `SynthesisAgent` for evidence-only answer drafting.
5. `Verifier` for citation and support checks.

Constraints:

- DB-only search scope in v1.
- No raw SQL generation/execution from model output.
- Allowed tools restricted to the 7 existing research query patterns.
- Hybrid clarification policy with confidence threshold 0.7 and cap of 2 questions.

## Consequences

- Preserves existing SQL/tool eval guarantees while improving retrieval versatility.
- Adds a second eval tier for orchestration quality and citation faithfulness.
- Keeps security posture predictable through bounded tool access.
- Defers web search and persistent agent memory writes to future phases.
