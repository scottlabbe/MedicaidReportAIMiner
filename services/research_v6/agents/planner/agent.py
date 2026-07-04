"""Planner Agent implementation for iteration orchestration."""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from itertools import count
from threading import Lock
from typing import Any

import instructor
from instructor import Mode
from openai import OpenAI
from pydantic import BaseModel, Field

from ...config import ResearchV6Config
from ...json_utils import dumps_json_safe
from ...tools.file_ops import WorkspaceFileOps
from ...types import CitationItem, PlannerIterationOutput, PlannerTask, SQLQueryAttempt
from ...utils.cost_tracker import CostTracker
from ...utils.logger import StructuredLogger
from ..analyst.agent import AnalystAgent
from ..sql_agent.agent import SQLAgent


class _PlannerLLMOutput(BaseModel):
    status: str = Field(pattern="^(in_progress|complete|incomplete)$")
    research_plan_markdown: str = Field(min_length=20)
    new_findings_markdown: str = ""
    completion_reason: str | None = None


@dataclass
class PlannerRunResult:
    output: PlannerIterationOutput
    attempts: list[SQLQueryAttempt] = field(default_factory=list)
    citations: list[CitationItem] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)


@dataclass
class _PlannerSQLDispatcher:
    sql_agent: SQLAgent
    attempts: list[SQLQueryAttempt]
    citations: list[CitationItem]
    limitations: list[str]
    _lock: Lock = field(default_factory=Lock)
    _task_counter: Any = field(default_factory=lambda: count(1))

    def dispatch(self, task_description: str) -> str:
        with self._lock:
            task_id = f"task_{next(self._task_counter):03d}"
            sql_result = self.sql_agent.dispatch_sql_task(task_id=task_id, task_description=task_description)
            self.attempts.extend(sql_result.attempts)
            self.citations.extend(sql_result.citations)
            self.limitations.extend(sql_result.limitations)
            return SQLAgent.to_tool_payload(sql_result)


class PlannerAgent:
    def __init__(
        self,
        *,
        config: ResearchV6Config,
        system_prompt: str,
        file_ops: WorkspaceFileOps,
        sql_agent: SQLAgent,
        analyst_agent: AnalystAgent,
        cost_tracker: CostTracker,
        logger: StructuredLogger,
    ):
        self.config = config
        self.system_prompt = system_prompt
        self.file_ops = file_ops
        self.sql_agent = sql_agent
        self.analyst_agent = analyst_agent
        self.cost_tracker = cost_tracker
        self.logger = logger

    def run_iteration(
        self,
        *,
        question: str,
        research_plan_markdown: str,
        findings_markdown: str,
        iteration: int,
    ) -> PlannerRunResult:
        if not self.config.force_fallback_logic:
            llm_result = self._run_with_sdk(
                question=question,
                research_plan_markdown=research_plan_markdown,
                findings_markdown=findings_markdown,
                iteration=iteration,
            )
            if llm_result is not None:
                return llm_result
        return self._fallback_run(
            question=question,
            research_plan_markdown=research_plan_markdown,
            findings_markdown=findings_markdown,
            iteration=iteration,
        )

    def _run_with_sdk(
        self,
        *,
        question: str,
        research_plan_markdown: str,
        findings_markdown: str,
        iteration: int,
    ) -> PlannerRunResult | None:
        if not os.environ.get("OPENAI_API_KEY"):
            return None

        attempts: list[SQLQueryAttempt] = []
        citations: list[CitationItem] = []
        limitations: list[str] = []
        sql_dispatcher = _PlannerSQLDispatcher(
            sql_agent=self.sql_agent,
            attempts=attempts,
            citations=citations,
            limitations=limitations,
        )

        def _dispatch_sql_task(task_description: str) -> str:
            """Run a SQL retrieval task and return structured markdown/json payload."""
            return sql_dispatcher.dispatch(task_description)

        def _dispatch_analysis(results: str, task_context: str) -> str:
            """Interpret SQL results and return analyst observations in markdown bullets."""
            return self.analyst_agent.analyze(results_markdown=results, task_context=task_context)

        def _read_workspace_file(filename: str) -> str:
            """Read a workspace markdown file by name."""
            return self.file_ops.read_workspace_file(filename)

        def _write_workspace_file(filename: str, content: str) -> str:
            """Write a workspace markdown file by name."""
            self.file_ops.write_workspace_file(filename, content)
            return "ok"

        try:
            from agents import Agent, Runner, function_tool

            agent = Agent(
                name="PlannerAgent",
                instructions=self.system_prompt,
                model=self.config.planner_model,
                output_type=_PlannerLLMOutput,
                tools=[
                    function_tool(_dispatch_sql_task),
                    function_tool(_dispatch_analysis),
                    function_tool(_read_workspace_file),
                    function_tool(_write_workspace_file),
                ],
            )
            payload = {
                "question": question,
                "iteration": iteration,
                "research_plan_markdown": research_plan_markdown,
                "findings_markdown": findings_markdown,
                "output_requirements": {
                    "status": "in_progress or complete or incomplete",
                    "research_plan_markdown": "full updated plan document",
                    "new_findings_markdown": "new findings section text only",
                },
            }
            result = Runner.run_sync(agent, input=dumps_json_safe(payload))
            self.cost_tracker.record_from_run_result("planner", result)
            output = result.final_output
            if not isinstance(output, _PlannerLLMOutput):
                return None
            parsed_tasks = _parse_tasks(output.research_plan_markdown)
            return PlannerRunResult(
                output=PlannerIterationOutput(
                    status=_normalize_overall_status(output.status),
                    research_plan_markdown=output.research_plan_markdown,
                    new_findings_markdown=output.new_findings_markdown or "",
                    tasks=parsed_tasks,
                    completion_reason=output.completion_reason,
                ),
                attempts=attempts,
                citations=citations,
                limitations=limitations,
            )
        except Exception as exc:
            self.logger.log("planner_sdk_error", error=str(exc), iteration=iteration)

        try:
            client = instructor.patch(OpenAI(api_key=os.environ.get("OPENAI_API_KEY")), mode=Mode.TOOLS)
            payload = {
                "question": question,
                "iteration": iteration,
                "research_plan_markdown": research_plan_markdown,
                "findings_markdown": findings_markdown,
            }
            output = client.chat.completions.create(
                model=self.config.planner_model,
                response_model=_PlannerLLMOutput,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": dumps_json_safe(payload)},
                ],
            )
            self.cost_tracker.record("planner", estimated_cost_usd=0.0)
            parsed_tasks = _parse_tasks(output.research_plan_markdown)
            return PlannerRunResult(
                output=PlannerIterationOutput(
                    status=_normalize_overall_status(output.status),
                    research_plan_markdown=output.research_plan_markdown,
                    new_findings_markdown=output.new_findings_markdown or "",
                    tasks=parsed_tasks,
                    completion_reason=output.completion_reason,
                ),
                attempts=attempts,
                citations=citations,
                limitations=limitations,
            )
        except Exception as exc:
            self.logger.log("planner_instructor_error", error=str(exc), iteration=iteration)
            return None

    def _fallback_run(
        self,
        *,
        question: str,
        research_plan_markdown: str,
        findings_markdown: str,
        iteration: int,
    ) -> PlannerRunResult:
        del findings_markdown
        tasks = _parse_tasks(research_plan_markdown)
        if not tasks:
            tasks = _generate_tasks(question=question)

        attempts: list[SQLQueryAttempt] = []
        citations: list[CitationItem] = []
        limitations: list[str] = []
        new_findings_sections: list[str] = []

        pending = [task for task in tasks if task.status in {"pending", "in_progress"}]
        # Process up to two tasks per iteration in fallback mode.
        for task in pending[:2]:
            task.status = "in_progress"
            sql_result = self.sql_agent.dispatch_sql_task(task_id=task.task_id, task_description=task.description)
            analyst_notes = self.analyst_agent.analyze(
                results_markdown=sql_result.results_markdown,
                task_context=task.description,
            )
            attempts.extend(sql_result.attempts)
            citations.extend(sql_result.citations)
            limitations.extend(sql_result.limitations)
            has_rows = any(item.status == "ok" and item.row_count > 0 for item in sql_result.attempts)
            task.status = "complete" if has_rows else "skipped"
            task.notes = "Completed in fallback planner execution." if task.status == "complete" else "No supporting rows retrieved."
            if has_rows:
                new_findings_sections.append(
                    _render_finding_section(
                        task_id=task.task_id,
                        description=task.description,
                        sql_result_markdown=sql_result.results_markdown,
                        analyst_observations_markdown=analyst_notes,
                    )
                )

        is_complete = not any(task.status in {"pending", "in_progress"} for task in tasks)
        status = "complete" if is_complete else "in_progress"
        completion_reason = "All tasks completed in fallback mode." if status == "complete" else None
        updated_plan = _render_plan(question=question, status=status, tasks=tasks)

        self.cost_tracker.record("planner", estimated_cost_usd=0.0)
        return PlannerRunResult(
            output=PlannerIterationOutput(
                status=status,
                research_plan_markdown=updated_plan,
                new_findings_markdown="\n\n".join(section for section in new_findings_sections if section.strip()),
                tasks=tasks,
                completion_reason=completion_reason,
            ),
            attempts=attempts,
            citations=citations,
            limitations=limitations,
        )


def _parse_tasks(research_plan_markdown: str) -> list[PlannerTask]:
    structured = _parse_structured_tasks(research_plan_markdown)
    if structured:
        return structured
    return _parse_legacy_tasks(research_plan_markdown)


def _parse_structured_tasks(research_plan_markdown: str) -> list[PlannerTask]:
    tasks: list[PlannerTask] = []
    pattern = re.compile(r"(?ms)^### Task\s+\d+\s*\n(?P<body>.*?)(?=^### Task\s+\d+\s*\n|\Z)")
    for match in pattern.finditer(research_plan_markdown):
        chunk = match.group("body")
        task_id = _extract(chunk, r"(?im)^- \*\*ID:\*\*\s*(.+)$")
        description = _extract(chunk, r"(?im)^- \*\*Description:\*\*\s*(.+)$")
        data_need = _extract(chunk, r"(?im)^- \*\*Data need:\*\*\s*(.+)$")
        status = _extract(chunk, r"(?im)^- \*\*Status:\*\*\s*(.+)$") or "pending"
        notes = _extract(chunk, r"(?im)^- \*\*Notes:\*\*\s*(.+)$")
        depends_raw = _extract(chunk, r"(?im)^- \*\*Depends on:\*\*\s*(.+)$")
        if not (task_id and description and data_need):
            continue
        normalized_status = _normalize_task_status(status)
        depends_on = _parse_dependency_ids(depends_raw)
        tasks.append(
            PlannerTask(
                task_id=task_id.strip(),
                description=description.strip(),
                data_need=data_need.strip(),
                status=normalized_status,  # type: ignore[arg-type]
                notes=notes.strip() if notes else None,
                depends_on=depends_on,
            )
        )
    return tasks


def _parse_legacy_tasks(research_plan_markdown: str) -> list[PlannerTask]:
    tasks: list[PlannerTask] = []
    heading_pattern = re.compile(r"(?im)^(?:Task\s+)?(?P<legacy_id>T\d+)\s+(?:-|\u2014)\s+(?P<title>.+)$")
    matches = list(heading_pattern.finditer(research_plan_markdown))
    if not matches:
        return tasks

    for index, match in enumerate(matches):
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(research_plan_markdown)
        chunk = research_plan_markdown[start:end]
        legacy_id = (match.group("legacy_id") or "").strip()
        title = (match.group("title") or "").strip()
        task_id = _legacy_task_id(legacy_id=legacy_id, fallback_index=index + 1)
        data_need = _extract(chunk, r"(?im)^-\s*Data needed:\s*(.+)$") or _extract(chunk, r"(?im)^-\s*Data need:\s*(.+)$")
        status_raw = _extract(chunk, r"(?im)^-\s*Status:\s*(.+)$") or "pending"
        notes = _extract(chunk, r"(?im)^-\s*Notes:\s*(.+)$") or _extract(chunk, r"(?im)^-\s*Next steps:\s*(.+)$")
        tasks.append(
            PlannerTask(
                task_id=task_id,
                description=title or f"Task {index + 1}",
                data_need=data_need or "Evidence needed for task execution.",
                status=_normalize_task_status(status_raw),  # type: ignore[arg-type]
                notes=notes or None,
                depends_on=[],
            )
        )
    return tasks


def _legacy_task_id(*, legacy_id: str, fallback_index: int) -> str:
    match = re.search(r"\d+", legacy_id or "")
    if match:
        return f"task_{int(match.group(0)):03d}"
    return f"task_{fallback_index:03d}"


def _parse_dependency_ids(depends_raw: str) -> list[str]:
    if not depends_raw:
        return []
    normalized = depends_raw.strip().lower()
    if normalized in {"none", "n/a", "na"}:
        return []
    items = re.split(r"[,\s]+", depends_raw.strip())
    deps = [item.strip() for item in items if item.strip().startswith("task_")]
    return deps


def _normalize_task_status(value: str) -> str:
    lowered = (value or "").strip().lower()
    primary = re.split(r"[\|,(]", lowered, maxsplit=1)[0].strip()
    mapping = {
        "pending": "pending",
        "in_progress": "in_progress",
        "in-progress": "in_progress",
        "complete": "complete",
        "completed": "complete",
        "done": "complete",
        "skipped": "skipped",
        "needs_retry": "pending",
        "retry": "pending",
        "blocked": "pending",
    }
    if primary in mapping:
        return mapping[primary]
    if "need" in lowered and "retry" in lowered:
        return "pending"
    return "pending"


def _normalize_overall_status(value: str) -> str:
    lowered = (value or "").strip().lower()
    if lowered == "complete":
        return "complete"
    if lowered == "incomplete":
        return "incomplete"
    return "in_progress"


def _extract(text: str, pattern: str) -> str:
    match = re.search(pattern, text)
    return match.group(1).strip() if match else ""


def _generate_tasks(question: str) -> list[PlannerTask]:
    base = [
        (
            "task_001",
            "Identify the most relevant reports for the user question.",
            "Report metadata (title/state/date/source) linked to the question theme.",
        ),
        (
            "task_002",
            "Analyze findings tied to the question for severity and recurring issues.",
            "Finding rows with severity/financial signals and report linkage.",
        ),
        (
            "task_003",
            "Analyze recommendations related to the question and major action themes.",
            "Recommendation rows with category/subcategory and report linkage.",
        ),
    ]
    if any(token in question.lower() for token in ("cost", "financial", "dollar", "funding", "federal share")):
        base.append(
            (
                "task_004",
                "Quantify financial impact evidence relevant to the question.",
                "Rows with extracted_amount_cents or financial_impact and related context.",
            )
        )
    return [PlannerTask(task_id=item[0], description=item[1], data_need=item[2], status="pending") for item in base]


def _render_plan(*, question: str, status: str, tasks: list[PlannerTask]) -> str:
    lines = [
        "# Research Plan",
        "",
        "## Question",
        question,
        "",
        "## Status",
        status,
        "",
        "## Tasks",
        "",
    ]
    for index, task in enumerate(tasks, start=1):
        lines.extend(
            [
                f"### Task {index}",
                f"- **ID:** {task.task_id}",
                f"- **Description:** {task.description}",
                f"- **Data need:** {task.data_need}",
                f"- **Status:** {task.status}",
                f"- **Notes:** {task.notes or ''}",
                f"- **Depends on:** {', '.join(task.depends_on) if task.depends_on else 'none'}",
                "",
            ]
        )
    return "\n".join(lines).strip() + "\n"


def _render_finding_section(
    *,
    task_id: str,
    description: str,
    sql_result_markdown: str,
    analyst_observations_markdown: str,
) -> str:
    return (
        f"## Task: {task_id} - {description}\n\n"
        f"**Results:**\n{sql_result_markdown}\n\n"
        f"**Analyst observations:**\n{analyst_observations_markdown}\n"
    )
