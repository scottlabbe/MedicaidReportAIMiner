"""Policy guards for research-agent planning and tool execution."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

from pydantic import BaseModel, ValidationError, field_validator

from .types import PlannedStep, ResearchPlan, ToolName


MAX_LIMIT = 200
MAX_DATE_SPAN_DAYS = 3660
ALLOWED_TOOLS = {tool.value for tool in ToolName}


class ToolParamsCommon(BaseModel):
    limit: int | None = None

    @field_validator("limit")
    @classmethod
    def validate_limit(cls, value: int | None) -> int | None:
        if value is None:
            return None
        if value < 1 or value > MAX_LIMIT:
            raise ValueError(f"limit must be between 1 and {MAX_LIMIT}")
        return value


class DatePair(BaseModel):
    start_date: str | None = None
    end_date: str | None = None

    @field_validator("start_date", "end_date")
    @classmethod
    def validate_iso_date(cls, value: str | None) -> str | None:
        if value is None:
            return None
        date.fromisoformat(value)
        return value


@dataclass
class PolicyIssue:
    step_index: int
    reason: str


@dataclass
class PolicyResult:
    ok: bool
    issues: list[PolicyIssue]


class PolicyError(RuntimeError):
    pass


def _validate_date_span(params: dict[str, Any]) -> None:
    dp = DatePair(
        start_date=params.get("start_date"),
        end_date=params.get("end_date"),
    )
    if dp.start_date and dp.end_date:
        start = date.fromisoformat(dp.start_date)
        end = date.fromisoformat(dp.end_date)
        if end < start:
            raise ValueError("end_date must be >= start_date")
        if (end - start).days > MAX_DATE_SPAN_DAYS:
            raise ValueError(f"date range exceeds {MAX_DATE_SPAN_DAYS} day maximum")


FORBIDDEN_PARAM_KEYS = {"sql", "query", "statement", "raw_sql", "sql_text"}


def validate_step(step: PlannedStep) -> None:
    if step.tool_name.value not in ALLOWED_TOOLS:
        raise ValueError(f"Tool '{step.tool_name.value}' is not allowed")

    lower_keys = {key.lower() for key in step.params.keys()}
    blocked = FORBIDDEN_PARAM_KEYS.intersection(lower_keys)
    if blocked:
        raise ValueError(f"Forbidden parameter keys detected: {sorted(blocked)}")

    ToolParamsCommon(limit=step.params.get("limit"))
    _validate_date_span(step.params)



def validate_plan(plan: ResearchPlan) -> PolicyResult:
    issues: list[PolicyIssue] = []
    for idx, step in enumerate(plan.steps):
        try:
            validate_step(step)
        except (ValueError, ValidationError) as exc:
            issues.append(PolicyIssue(step_index=idx, reason=str(exc)))
    return PolicyResult(ok=len(issues) == 0, issues=issues)



def enforce_plan(plan: ResearchPlan) -> None:
    result = validate_plan(plan)
    if result.ok:
        return
    details = "; ".join(
        f"step {issue.step_index + 1}: {issue.reason}" for issue in result.issues
    )
    raise PolicyError(f"Policy validation failed: {details}")
