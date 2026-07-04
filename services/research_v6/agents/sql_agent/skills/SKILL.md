# SQL Skill Library

Use predefined query files in `queries/` first. This guidance is for both maintainers and SQL-agent behavior.

Selection policy:
- Match the task description to each query's `use_when` guidance.
- Prefer exact thematic alignment before falling back to the deterministic built-in query family.
- Use `schema.md` for table/column references.
- Use `examples.md` for task-to-query patterns.
- If only weak token overlap exists, prefer the deterministic built-in fallback instead of forcing a skill.

Execution policy:
- Always run read-only SQL.
- Keep outputs traceable to `report_id` whenever possible.
- Use short topical bind parameters (for example `%managed care%`), not full task sentences.
- Prefer curated report keywords for thematic report discovery.
- For finding and recommendation tasks, use keyword-scoped reports plus row-level text matching when direct evidence is needed.
- Broaden only when direct evidence fails: keyword-scoped contextual retrieval first, text-only fallback last.
- Include `r.hidden = false AND r.lifecycle_status = 'active'` for report-based queries.
