# ADR 0003: Eval Intent Contract

## Status
Accepted

## Context

Pass/fail alone is insufficient for safe iteration. Teams need to understand:

- what each case verifies,
- why it matters,
- what a failure means operationally.

## Decision

Define per-case intent metadata in `eval_case_metadata.json` and require the eval runner to:

1. Print intent/importance/failure-impact for every case.
2. Persist metadata in results JSON.
3. Surface metadata in app UI (`/research-eval`).

## Consequences

- Faster diagnosis and better prioritization during failures.
- Improved onboarding for new contributors.
- Documentation and eval become tightly coupled; both must be maintained together.

