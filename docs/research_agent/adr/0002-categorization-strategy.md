# ADR 0002: Recommendation Categorization Strategy

## Status
Accepted

## Context

Recommendation-category analytics require consistent `category/subcategory` values.
Raw recommendation text is too variable for stable aggregate reporting.

## Decision

Populate `recommendations.category` and `recommendations.subcategory` using:

1. LLM batch classification with fixed taxonomy.
2. Resilient fallback heuristics when LLM output fails validation.

## Consequences

- Aggregation queries rely on stored category fields, not runtime heuristics.
- Categorization jobs must be rerunnable and non-fatal on single-record failures.
- Coverage monitoring (categorized vs uncategorized counts) is required operationally.

