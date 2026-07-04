"""SQL skill loader for v6."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from ..types import PlannerTask
from .topic_resolution import tokenize_for_matching

HEADER_PATTERN = re.compile(r"^--\s*([a-z_]+)\s*:\s*(.+?)\s*$")
GENERIC_TOKENS = {"state", "states", "medicaid", "audit", "audits", "topic", "data"}
ANCHOR_TOKENS = {"severity", "finding", "findings", "recommendation", "recommendations", "report", "reports"}


def load_skill_queries(skills_root: str | Path) -> list[dict[str, Any]]:
    root = Path(skills_root)
    queries_dir = root / "queries"
    if not queries_dir.exists():
        return []

    skills: list[dict[str, Any]] = []
    for sql_file in sorted(queries_dir.glob("*.sql")):
        content = sql_file.read_text(encoding="utf-8")
        lines = content.splitlines()
        headers: dict[str, str] = {}
        body_start = 0
        for index, line in enumerate(lines):
            stripped = line.strip()
            if not stripped:
                continue
            if not stripped.startswith("--"):
                body_start = index
                break
            match = HEADER_PATTERN.match(stripped)
            if match:
                headers[match.group(1).strip().lower()] = match.group(2).strip()
        sql_body = "\n".join(lines[body_start:]).strip()
        if not sql_body:
            continue
        skills.append(
            {
                "name": headers.get("name", sql_file.stem),
                "description": headers.get("description", ""),
                "use_when": headers.get("use_when", ""),
                "parameters": headers.get("parameters", "none"),
                "sql": sql_body,
                "source_file": str(sql_file),
            }
        )
    return skills


def match_skill_query_from_catalog(task: PlannerTask | str, skills: list[dict[str, Any]]) -> dict[str, Any] | None:
    description = task.description if isinstance(task, PlannerTask) else str(task)
    query_tokens = tokenize_for_matching(description)
    if not query_tokens:
        return None

    best_score = 0
    best_specific_overlap = 0
    best_coverage = 0.0
    best_overlap_tokens: set[str] = set()
    best_skill: dict[str, Any] | None = None
    for skill in skills:
        skill_tokens = tokenize_for_matching(
            f"{skill['name']} {skill['description']} {skill['use_when']}"
        )
        overlap = query_tokens & skill_tokens
        score = len(overlap)
        if score == 0:
            continue
        specific_overlap = len({token for token in overlap if token not in GENERIC_TOKENS})
        coverage = score / max(len(query_tokens), 1)
        if (
            score > best_score
            or (score == best_score and specific_overlap > best_specific_overlap)
            or (score == best_score and specific_overlap == best_specific_overlap and coverage > best_coverage)
        ):
            best_score = score
            best_specific_overlap = specific_overlap
            best_coverage = coverage
            best_overlap_tokens = set(overlap)
            best_skill = skill

    strong_overlap = best_score >= 2
    anchored_single_overlap = (
        best_score == 1 and bool(best_overlap_tokens & ANCHOR_TOKENS) and best_coverage >= 0.15
    )
    meaningful_single_overlap = best_score == 1 and best_specific_overlap >= 1 and best_coverage >= 0.34
    return best_skill if best_skill and (strong_overlap or meaningful_single_overlap or anchored_single_overlap) else None
