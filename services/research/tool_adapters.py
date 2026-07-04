"""Tool adapter surface for research-agent orchestration."""
from __future__ import annotations

from typing import Any

from .json_utils import to_json_safe
from .policy import validate_step
from .query_runner import run_query
from .types import EvidenceItem, PlannedStep, ToolName


def run_research_query(db_session, pattern_name: ToolName, params: dict[str, Any] | None = None) -> dict:
    step = PlannedStep(
        tool_name=pattern_name,
        params=params or {},
        purpose="validated tool call",
        expected_signal="query results",
    )
    validate_step(step)
    return run_query(db_session, pattern_name.value, step.params)



def to_evidence_item(evidence_id: str, tool_name: ToolName, params: dict[str, Any], result: dict) -> EvidenceItem:
    return EvidenceItem(
        evidence_id=evidence_id,
        tool_name=tool_name,
        tool_params=to_json_safe(params),
        row_count=result.get("row_count", 0),
        result_preview=to_json_safe(result.get("result_preview", [])),
        sql_template=result.get("sql_template"),
        sql_params=to_json_safe(result.get("sql_params", {})),
        error=result.get("error"),
    )
