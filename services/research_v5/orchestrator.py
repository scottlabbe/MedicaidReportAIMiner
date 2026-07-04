"""Research Agent v5 orchestrator with optional topic-agnostic LLM task loop."""
from __future__ import annotations

import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy import bindparam, text
from sqlalchemy.orm import sessionmaker

from services.research_v4.schema_catalog import load_schema_catalog
from services.research_v4.sql_executor import execute_readonly_sql
from services.research_v4.sql_safety import validate_and_normalize_sql

from .composer import NarrativeComposerV5
from .config import ResearchV5Config
from .learning import LearningMemoryManager
from .llm_agents import LLMReportWriter, LLMSQLPlanner, LLMTaskDirector, LLMTaskReflector
from .planner import QuestionPlannerAgentV5
from .researcher import DeterministicResearchWorker, WorkerOutcome
from .types import (
    ClaimAuditItem,
    ClaimSupportItem,
    CitationItem,
    CoverageSnapshot,
    GroundingStats,
    LearningUpdates,
    MatchedReportItem,
    QuestionAttemptResult,
    QuestionResult,
    QuoteItem,
    ResearchTask,
    ReportSection,
    ResearchV5Request,
    ResearchV5Response,
    RunMemoryPaths,
    RunTraceEvent,
    TaskDiagnosticItem,
    TaskReflectionOutput,
)


@dataclass
class BudgetTracker:
    limit_usd: float
    spent_estimated_usd: float = 0.0

    def __post_init__(self):
        self._lock = threading.Lock()

    def try_reserve(self, stage: str, estimated_cost: float) -> bool:
        del stage
        with self._lock:
            next_total = self.spent_estimated_usd + max(0.0, float(estimated_cost))
            if next_total > self.limit_usd:
                return False
            self.spent_estimated_usd = round(next_total, 6)
            return True


@dataclass
class TaskOutcome:
    task: ResearchTask
    question_result: QuestionResult
    attempts: list[QuestionAttemptResult]
    events: list[dict[str, Any]]
    reflection: TaskReflectionOutput
    followups: list[ResearchTask]
    row_count: int = 0
    matched_report_count: int = 0
    grounding_ratio: float = 0.0
    skip_reason: str | None = None
    error_class: str = "none"
    error_message: str | None = None
    budget_stopped: bool = False


class ResearchAgentV5Orchestrator:
    def __init__(self, config: ResearchV5Config | None = None):
        self.config = config or ResearchV5Config()
        self.planner = QuestionPlannerAgentV5()
        self.worker = DeterministicResearchWorker(self.config)
        self.composer = NarrativeComposerV5()
        self.learning_manager = LearningMemoryManager(self.config.memory_root)

        self.task_director = LLMTaskDirector(self.config)
        self.sql_planner = LLMSQLPlanner(self.config)
        self.reflector = LLMTaskReflector(self.config)
        self.writer = LLMReportWriter(self.config)

    def run(self, db_session, request: ResearchV5Request) -> dict:
        if self.config.llm_loop_enabled:
            return self._run_llm_loop(db_session, request)
        return self._run_deterministic(db_session, request)

    def _run_deterministic(self, db_session, request: ResearchV5Request) -> dict:
        started = time.perf_counter()
        correlation_id = str(uuid.uuid4())
        events: list[RunTraceEvent] = [
            RunTraceEvent(event_type="run_started", payload={"correlation_id": correlation_id, "mode": "deterministic"})
        ]

        budget = BudgetTracker(limit_usd=self.config.budget_limit_usd)
        if not budget.try_reserve("planner", self.config.estimate_planner_usd):
            raise RuntimeError("Budget cap reached before planning stage.")

        active_rules = self.learning_manager.load_active_rules()
        recent_runs = self._load_recent_run_summaries(db_session, limit=20)

        plan = self.planner.plan(request, active_rules=active_rules, recent_run_summaries=recent_runs)
        events.append(
            RunTraceEvent(
                event_type="planner_completed",
                payload={"question_count": len(plan.questions), "active_rules": len(active_rules)},
            )
        )

        SessionLocal = sessionmaker(bind=db_session.get_bind())
        outcomes_by_id: dict[str, WorkerOutcome] = {}
        budget_stop_reason: str | None = None

        with ThreadPoolExecutor(max_workers=self.config.max_parallel_researchers) as pool:
            future_map = {
                pool.submit(
                    self.worker.run_question,
                    question=question.model_dump(),
                    request_query=request.query,
                    required_filters=request.user_filters or {},
                    session_factory=SessionLocal,
                    budget_manager=budget,
                ): question.question_id
                for question in plan.questions
            }

            for future in as_completed(future_map):
                question_id = future_map[future]
                try:
                    outcome = future.result(timeout=self.config.global_run_budget_s)
                    outcomes_by_id[question_id] = outcome
                    for event in outcome.events:
                        events.append(RunTraceEvent(event_type=event.get("event_type", "event"), payload=event))
                    if outcome.budget_stopped and budget_stop_reason is None:
                        budget_stop_reason = "cost_cap"
                except Exception as exc:
                    outcomes_by_id[question_id] = self._build_failed_outcome(question_id=question_id, reason=str(exc), plan=plan)
                    events.append(
                        RunTraceEvent(
                            event_type="question_failed",
                            payload={"question_id": question_id, "error": str(exc)},
                        )
                    )

                if (time.perf_counter() - started) > self.config.global_run_budget_s:
                    budget_stop_reason = "time_cap"
                    events.append(RunTraceEvent(event_type="global_timeout", payload={}))
                    break

        for question in plan.questions:
            if question.question_id not in outcomes_by_id:
                outcomes_by_id[question.question_id] = self._build_timeout_outcome(question=question.model_dump())

        ordered_outcomes = [outcomes_by_id[question.question_id] for question in plan.questions]
        question_results = [item.question_result for item in ordered_outcomes]
        attempts = [attempt for item in ordered_outcomes for attempt in item.attempts]

        return self._finalize_run(
            request=request,
            correlation_id=correlation_id,
            started=started,
            plan_obj=plan,
            events=events,
            question_results=question_results,
            attempts=attempts,
            outcomes=ordered_outcomes,
            budget=budget,
            budget_stopped=budget_stop_reason is not None,
            budget_stop_reason=budget_stop_reason,
            mode="deterministic",
        )

    def _run_llm_loop(self, db_session, request: ResearchV5Request) -> dict:
        started = time.perf_counter()
        correlation_id = str(uuid.uuid4())
        events: list[RunTraceEvent] = [
            RunTraceEvent(event_type="run_started", payload={"correlation_id": correlation_id, "mode": "llm_loop"})
        ]

        budget = BudgetTracker(limit_usd=self.config.budget_limit_usd)
        if not budget.try_reserve("planner", self.config.estimate_planner_usd):
            raise RuntimeError("Budget cap reached before planning stage.")

        active_rules = self.learning_manager.load_active_rules()
        recent_runs = self._load_recent_run_summaries(db_session, limit=20)
        schema_catalog = load_schema_catalog(db_session)

        plan = self.task_director.create_initial_plan(
            query=request.query,
            user_filters=request.user_filters or {},
            active_rules=active_rules,
            recent_runs=recent_runs,
            schema_payload=schema_catalog.as_prompt_payload(),
        )
        events.append(
            RunTraceEvent(
                event_type="planner_completed",
                payload={"task_count": len(plan.tasks), "active_rules": len(active_rules)},
            )
        )

        SessionLocal = sessionmaker(bind=db_session.get_bind())
        tasks_by_id: dict[str, ResearchTask] = {item.task_id: item for item in plan.tasks[: self.config.max_total_tasks]}
        for task in tasks_by_id.values():
            if task.parent_task_id and task.parent_task_id not in task.depends_on:
                task.depends_on = [task.parent_task_id, *task.depends_on]
        outcomes_by_task_id: dict[str, TaskOutcome] = {}
        budget_stop_reason: str | None = None
        iterations = 0
        ready_task_count_by_iteration: list[dict[str, Any]] = []
        skipped_dependency_count = 0

        while iterations < self.config.max_iterations:
            iterations += 1
            if (time.perf_counter() - started) > self.config.global_run_budget_s:
                budget_stop_reason = "time_cap"
                events.append(RunTraceEvent(event_type="global_timeout", payload={"iteration": iterations}))
                break

            skipped_now = self._apply_dependency_skips(tasks_by_id=tasks_by_id, outcomes_by_task_id=outcomes_by_task_id)
            skipped_dependency_count += skipped_now
            ready = self._ready_tasks(tasks_by_id=tasks_by_id, outcomes_by_task_id=outcomes_by_task_id)
            pending = [item for item in tasks_by_id.values() if item.status == "pending"]
            ready_task_count_by_iteration.append({"iteration": iterations, "ready_count": len(ready), "pending_count": len(pending)})
            if not ready:
                events.append(
                    RunTraceEvent(
                        event_type="loop_no_ready_tasks",
                        payload={"iteration": iterations, "pending_count": len(pending)},
                    )
                )
                break

            ready.sort(key=lambda item: (item.priority, item.task_id))
            batch = ready[: self.config.max_parallel_researchers]
            for task in batch:
                task.status = "running"

            coverage = self._compute_coverage(outcomes_by_task_id)
            events.append(
                RunTraceEvent(
                    event_type="iteration_started",
                    payload={
                        "iteration": iterations,
                        "batch_size": len(batch),
                        "coverage": coverage.model_dump(),
                    },
                )
            )

            with ThreadPoolExecutor(max_workers=self.config.max_parallel_researchers) as pool:
                future_map = {
                    pool.submit(
                        self._execute_task_llm,
                        task=task,
                        request=request,
                        schema_catalog=schema_catalog,
                        session_factory=SessionLocal,
                        budget=budget,
                        coverage=coverage,
                        candidate_report_ids=self._candidate_report_ids_for_task(
                            task=task,
                            outcomes_by_task_id=outcomes_by_task_id,
                        ),
                    ): task.task_id
                    for task in batch
                }

                for future in as_completed(future_map):
                    task_id = future_map[future]
                    task = tasks_by_id[task_id]
                    try:
                        outcome = future.result(timeout=self.config.global_run_budget_s)
                        outcomes_by_task_id[task_id] = outcome
                        if outcome.question_result.status in {"adequate_answered", "sparse_answered", "no_evidence"}:
                            task.status = "completed"
                        elif outcome.question_result.status in {"skipped_dependency", "skipped_budget", "skipped_time"}:
                            task.status = outcome.question_result.status
                        else:
                            task.status = "failed"
                        if outcome.budget_stopped and budget_stop_reason is None:
                            budget_stop_reason = "cost_cap"
                        for event in outcome.events:
                            events.append(RunTraceEvent(event_type=event.get("event_type", "event"), payload=event))

                        # Add topic-agnostic followups while respecting global task cap.
                        capacity = self.config.max_total_tasks - len(tasks_by_id)
                        if capacity > 0:
                            for followup in outcome.followups[:capacity]:
                                normalized_followup = self._normalize_followup_task(
                                    parent_task=task,
                                    followup=followup,
                                )
                                if normalized_followup.task_id in tasks_by_id:
                                    continue
                                normalized_followup.status = "pending"
                                tasks_by_id[normalized_followup.task_id] = normalized_followup
                    except Exception as exc:
                        task.status = "failed"
                        outcomes_by_task_id[task_id] = self._build_failed_task_outcome(task=task, reason=str(exc))
                        events.append(
                            RunTraceEvent(
                                event_type="task_failed",
                                payload={"task_id": task_id, "error": str(exc)},
                            )
                        )

            if budget.spent_estimated_usd >= self.config.budget_limit_usd:
                budget_stop_reason = "cost_cap"
                events.append(
                    RunTraceEvent(
                        event_type="budget_exhausted",
                        payload={"iteration": iterations, "spent": budget.spent_estimated_usd},
                    )
                )
                break

            # Director expansion after each completed batch.
            if budget.try_reserve("reflection", self.config.estimate_reflection_usd):
                coverage = self._compute_coverage(outcomes_by_task_id)
                capacity = self.config.max_total_tasks - len(tasks_by_id)
                if capacity > 0:
                    expanded = self.task_director.expand_plan(
                        query=request.query,
                        coverage=coverage,
                        open_tasks=[item for item in tasks_by_id.values() if item.status in {"pending", "running"}],
                        completed_tasks=[
                            {
                                "task_id": item.task.task_id,
                                "status": item.question_result.status,
                                "best_relevance_score": item.question_result.best_relevance_score,
                                "observations": item.question_result.observations,
                            }
                            for item in outcomes_by_task_id.values()
                        ],
                        task_limit_remaining=capacity,
                    )
                    added = 0
                    for task in expanded:
                        if task.task_id in tasks_by_id:
                            continue
                        if task.parent_task_id and task.parent_task_id not in task.depends_on:
                            task.depends_on = [task.parent_task_id, *task.depends_on]
                        task.status = "pending"
                        tasks_by_id[task.task_id] = task
                        added += 1
                    if added:
                        events.append(
                            RunTraceEvent(
                                event_type="tasks_expanded",
                                payload={"iteration": iterations, "added": added},
                            )
                        )
            else:
                budget_stop_reason = "cost_cap"
                events.append(RunTraceEvent(event_type="budget_exhausted", payload={"stage": "reflection"}))
                break

            if self._coverage_sufficient(self._compute_coverage(outcomes_by_task_id)):
                events.append(RunTraceEvent(event_type="coverage_sufficient", payload={"iteration": iterations}))
                break

        for task in tasks_by_id.values():
            if task.task_id in outcomes_by_task_id:
                continue
            if budget_stop_reason == "cost_cap":
                skip_status = "skipped_budget"
                reason = "Task remained pending when the run hit the cost cap."
            elif budget_stop_reason == "time_cap" or task.status == "running":
                skip_status = "skipped_time"
                reason = "Run ended before this task completed."
            else:
                dep_ids = self._task_dependencies(task)
                answered_dep_count = self._answered_dependency_count(dep_ids=dep_ids, outcomes_by_task_id=outcomes_by_task_id)
                if dep_ids and answered_dep_count == 0:
                    skip_status = "skipped_dependency"
                    reason = "Task remained pending because dependencies did not produce usable evidence."
                else:
                    skip_status = "skipped_time"
                    reason = "Run ended before this task executed."
            task.status = skip_status
            outcomes_by_task_id[task.task_id] = self._build_skipped_task_outcome(
                task=task,
                skip_status=skip_status,
                reason=reason,
            )

        ordered_task_ids = sorted(outcomes_by_task_id.keys())
        ordered_outcomes = [outcomes_by_task_id[task_id] for task_id in ordered_task_ids]
        question_results = [item.question_result for item in ordered_outcomes]
        attempts = [attempt for item in ordered_outcomes for attempt in item.attempts]

        if not question_results:
            # Ensure stable response when no task finished.
            placeholder = QuestionResult(
                question_id="T-0",
                hypothesis="No task completed.",
                question=request.query,
                status="no_evidence",
                best_relevance_score=0.0,
                observations=["No research task completed before stop conditions."],
                matched_reports=[],
                attempt_ids=[],
                limitations=["Execution stopped before evidence collection completed."],
            )
            question_results = [placeholder]

        return self._finalize_run(
            request=request,
            correlation_id=correlation_id,
            started=started,
            plan_obj=plan,
            events=events,
            question_results=question_results,
            attempts=attempts,
            outcomes=ordered_outcomes,
            budget=budget,
            budget_stopped=budget_stop_reason is not None,
            budget_stop_reason=budget_stop_reason,
            mode="llm_loop",
            iteration_count=iterations,
            task_count=len(tasks_by_id),
            ready_task_count_by_iteration=ready_task_count_by_iteration,
            skipped_dependency_count=skipped_dependency_count,
            all_tasks=list(tasks_by_id.values()),
        )

    def _execute_task_llm(
        self,
        *,
        task: ResearchTask,
        request: ResearchV5Request,
        schema_catalog,
        session_factory,
        budget: BudgetTracker,
        coverage: CoverageSnapshot,
        candidate_report_ids: list[int] | None = None,
    ) -> TaskOutcome:
        attempts: list[QuestionAttemptResult] = []
        events: list[dict[str, Any]] = []
        budget_stopped = False
        task_timed_out = False
        last_reflection: TaskReflectionOutput | None = None
        last_error_class = "none"
        last_error_message: str | None = None
        no_improve_streak = 0
        no_grounding_streak = 0
        shape_error_count = 0
        best_score_seen = 0.0
        task_started = time.perf_counter()
        max_row_count = 0

        max_attempts = self.config.max_retries_per_researcher + 1
        for attempt_index in range(1, max_attempts + 1):
            if (time.perf_counter() - task_started) > self.config.per_task_budget_s:
                task_timed_out = True
                events.append(
                    {
                        "event_type": "task_time_cap",
                        "task_id": task.task_id,
                        "attempt_index": attempt_index,
                    }
                )
                break
            if not budget.try_reserve("research_attempt", self.config.estimate_research_attempt_usd):
                budget_stopped = True
                events.append(
                    {
                        "event_type": "budget_stopped",
                        "task_id": task.task_id,
                        "attempt_index": attempt_index,
                    }
                )
                break

            candidate = self.sql_planner.plan_sql(
                task=task,
                query=request.query,
                user_filters=request.user_filters or {},
                schema_payload=schema_catalog.as_prompt_payload(),
                prior_attempts=[item.model_dump() for item in attempts],
                candidate_report_ids=candidate_report_ids or [],
            )

            check = validate_and_normalize_sql(
                sql=candidate.sql,
                catalog=schema_catalog,
                row_limit_default=500,
                row_limit_hard_max=2000,
                required_filters=request.user_filters or {},
                sql_params=candidate.sql_params,
            )

            if not check.approved or not check.normalized_sql:
                attempt = QuestionAttemptResult(
                    attempt_id=f"QA-{uuid.uuid4()}",
                    question_id=task.task_id,
                    attempt_index=attempt_index,
                    query_variant=candidate.sql,
                    relevance_score=0.0,
                    row_count=0,
                    matched_reports=[],
                    evidence_items=[],
                    duration_ms=0,
                    error=f"SQL rejected: {', '.join(check.reasons)}",
                )
                attempts.append(attempt)
                shape_error_count += 1
                last_error_class = "sql_shape"
                last_error_message = attempt.error
                events.append(
                    {
                        "event_type": "sql_rejected",
                        "task_id": task.task_id,
                        "attempt_id": attempt.attempt_id,
                        "reasons": check.reasons,
                    }
                )
                if shape_error_count >= self._shape_error_retry_limit(attempt.error):
                    events.append(
                        {
                            "event_type": "early_stop_sql_shape",
                            "task_id": task.task_id,
                            "attempt_index": attempt_index,
                        }
                    )
                    break
                continue

            started = time.perf_counter()
            with session_factory() as worker_session:
                exec_result = execute_readonly_sql(
                    worker_session,
                    sql=check.normalized_sql,
                    params=candidate.sql_params,
                    statement_timeout_ms=15000,
                )
                matched_reports, evidence_items = self._rows_to_evidence(
                    worker_session,
                    rows=exec_result.get("sample_rows") or [],
                    task=task,
                )
            row_count = int(exec_result.get("row_count") or 0)
            max_row_count = max(max_row_count, row_count)
            runtime_error = exec_result.get("error")
            error_class = self._classify_error(runtime_error)
            if runtime_error:
                last_error_class = error_class
                last_error_message = str(runtime_error)
                if error_class == "sql_shape":
                    shape_error_count += 1
            if row_count > 0 and not matched_reports:
                no_grounding_streak += 1
                runtime_error = runtime_error or "Ungrounded result: no scalar/expandable report identifiers in result rows."
                last_error_class = "validation"
                last_error_message = runtime_error
                attempt = QuestionAttemptResult(
                    attempt_id=f"QA-{uuid.uuid4()}",
                    question_id=task.task_id,
                    attempt_index=attempt_index,
                    query_variant=check.normalized_sql,
                    relevance_score=0.0,
                    row_count=row_count,
                    matched_reports=[],
                    evidence_items=[],
                    duration_ms=int((time.perf_counter() - started) * 1000),
                    error=runtime_error,
                )
                attempts.append(attempt)
                events.append(
                    {
                        "event_type": "grounding_rejected",
                        "task_id": task.task_id,
                        "attempt_id": attempt.attempt_id,
                        "attempt_index": attempt_index,
                        "row_count": row_count,
                        "error": runtime_error,
                    }
                )
                if no_grounding_streak >= 2:
                    events.append(
                        {
                            "event_type": "early_stop_no_grounding",
                            "task_id": task.task_id,
                            "attempt_index": attempt_index,
                        }
                    )
                    break
                continue
            relevance_score = self._estimate_relevance(
                rows=exec_result.get("sample_rows") or [],
                matched_reports=matched_reports,
                evidence_items=evidence_items,
                task=task,
            )
            no_grounding_streak = 0

            if relevance_score > (best_score_seen + 0.5):
                best_score_seen = relevance_score
                no_improve_streak = 0
            else:
                no_improve_streak += 1
            attempt = QuestionAttemptResult(
                attempt_id=f"QA-{uuid.uuid4()}",
                question_id=task.task_id,
                attempt_index=attempt_index,
                query_variant=check.normalized_sql,
                relevance_score=relevance_score,
                row_count=row_count,
                matched_reports=matched_reports,
                evidence_items=evidence_items,
                duration_ms=int((time.perf_counter() - started) * 1000),
                error=runtime_error,
            )
            attempts.append(attempt)
            events.append(
                {
                    "event_type": "attempt_completed",
                    "task_id": task.task_id,
                    "attempt_id": attempt.attempt_id,
                    "attempt_index": attempt_index,
                    "relevance_score": relevance_score,
                    "row_count": row_count,
                    "error": runtime_error,
                    "error_class": error_class,
                    "matched_report_count": len(matched_reports),
                }
            )

            if budget.try_reserve("reflection", self.config.estimate_reflection_usd):
                reflection = self.reflector.reflect(
                    task=task,
                    attempts=[
                        {
                            "attempt_id": item.attempt_id,
                            "attempt_index": item.attempt_index,
                            "relevance_score": item.relevance_score,
                            "row_count": item.row_count,
                            "error": item.error,
                        }
                        for item in attempts
                    ],
                    coverage=coverage,
                )
            else:
                budget_stopped = True
                reflection = TaskReflectionOutput(
                    task_id=task.task_id,
                    answered=False,
                    relevance_score=max((item.relevance_score for item in attempts), default=0.0),
                    evidence_summary="Budget reached before reflection pass.",
                    missing_evidence=["Budget reached before reflection pass."],
                    followup_tasks=[],
                )

            events.append(
                {
                    "event_type": "reflection_completed",
                    "task_id": task.task_id,
                    "answered": reflection.answered,
                    "relevance_score": reflection.relevance_score,
                    "followup_count": len(reflection.followup_tasks),
                }
            )
            last_reflection = reflection
            if reflection.answered or relevance_score > self.config.adequate_threshold:
                break
            if no_grounding_streak >= 2:
                events.append(
                    {
                        "event_type": "early_stop_no_grounding",
                        "task_id": task.task_id,
                        "attempt_index": attempt_index,
                    }
                )
                break
            if no_improve_streak >= 2 and not self._is_recoverable_sql_issue(last_error_message):
                events.append(
                    {
                        "event_type": "early_stop_no_improvement",
                        "task_id": task.task_id,
                        "attempt_index": attempt_index,
                    }
                )
                break
            if shape_error_count >= self._shape_error_retry_limit(last_error_message):
                events.append(
                    {
                        "event_type": "early_stop_sql_shape",
                        "task_id": task.task_id,
                        "attempt_index": attempt_index,
                    }
                )
                break

        best = max(attempts, key=lambda item: item.relevance_score) if attempts else None
        best_score = best.relevance_score if best else 0.0
        best_matched_reports = len(best.matched_reports) if best else 0

        if best_score > self.config.adequate_threshold and best_matched_reports >= 2:
            status = "adequate_answered"
        elif best_score > self.config.sparse_threshold and best_matched_reports >= 1:
            status = "sparse_answered"
        elif task_timed_out:
            status = "skipped_time"
        elif budget_stopped and not attempts:
            status = "skipped_budget"
        else:
            status = "no_evidence"

        observations: list[str] = []
        if best and best.matched_reports:
            top = best.matched_reports[0]
            observations.append(
                f"Relevant report evidence includes '{top.title}' (report_id={top.report_id})."
            )
            observations.append(f"Matched evidence spans {len(best.matched_reports)} report(s).")
        else:
            observations.append("Report-level evidence remained limited for this task.")

        if last_reflection is not None:
            reflection_final = last_reflection
        else:
            reflection_final = TaskReflectionOutput(
                task_id=task.task_id,
                answered=False,
                relevance_score=best_score,
                evidence_summary="No reflection output was produced in this task run.",
                missing_evidence=["No reflection output was produced in this task run."],
                followup_tasks=[],
            )

        limitations: list[str] = []
        if budget_stopped:
            limitations.append("Budget cap reached before all retries were attempted.")
        if task_timed_out:
            limitations.append("Task stopped due to per-task wall-clock cap.")
        if status == "no_evidence":
            limitations.append("Task evidence remained below sparse relevance threshold.")
        if no_grounding_streak >= 2:
            limitations.append("Repeated attempts returned rows without grounded report identifiers.")

        result = QuestionResult(
            question_id=task.task_id,
            hypothesis=task.sql_hypothesis or task.rationale,
            question=task.question,
            status=status,
            best_relevance_score=best_score,
            observations=observations,
            matched_reports=best.matched_reports if best else [],
            attempt_ids=[item.attempt_id for item in attempts],
            limitations=limitations,
        )

        return TaskOutcome(
            task=task,
            question_result=result,
            attempts=attempts,
            events=events,
            reflection=reflection_final,
            followups=reflection_final.followup_tasks,
            row_count=max_row_count,
            matched_report_count=max((len(item.matched_reports) for item in attempts), default=0),
            grounding_ratio=round(
                (max((len(item.matched_reports) for item in attempts), default=0) / max(max_row_count, 1))
                if max_row_count
                else 0.0,
                4,
            ),
            skip_reason=(
                "dependency"
                if status == "skipped_dependency"
                else "budget"
                if status == "skipped_budget"
                else "time"
                if status == "skipped_time"
                else None
            ),
            error_class=last_error_class,
            error_message=last_error_message,
            budget_stopped=budget_stopped,
        )

    def _finalize_run(
        self,
        *,
        request: ResearchV5Request,
        correlation_id: str,
        started: float,
        plan_obj: Any,
        events: list[RunTraceEvent],
        question_results: list[QuestionResult],
        attempts: list[QuestionAttemptResult],
        outcomes: list[Any],
        budget: BudgetTracker,
        budget_stopped: bool,
        budget_stop_reason: str | None,
        mode: str,
        iteration_count: int | None = None,
        task_count: int | None = None,
        ready_task_count_by_iteration: list[dict[str, Any]] | None = None,
        skipped_dependency_count: int = 0,
        all_tasks: list[ResearchTask] | None = None,
    ) -> dict:
        citations, quotes, claim_support, matched_reports = self.composer.build_grounding(
            question_results=question_results,
            attempts=attempts,
            max_quotes_total=self.config.max_quotes_total,
        )
        task_diagnostics = self._build_task_diagnostics(
            question_results=question_results,
            attempts=attempts,
            outcomes=outcomes,
            citations=citations,
        )

        report_relevance_score = self._derive_report_relevance_score(
            question_results=question_results,
            outcomes=outcomes,
            plan_obj=plan_obj,
            all_tasks=all_tasks or [],
            mode=mode,
        )
        distinct_cited_reports = len({item.report_id for item in citations})
        distinct_matched_reports = len({item.report_id for item in matched_reports})
        grounding_ratio = round(
            (distinct_cited_reports / max(distinct_matched_reports, 1)) if distinct_matched_reports else 0.0,
            4,
        )
        report_band = self._score_to_band_with_grounding(
            score=report_relevance_score,
            citation_report_count=distinct_cited_reports,
        )
        overall_confidence = round(report_relevance_score / 100.0, 4)
        if report_band == "none" and report_relevance_score > self.config.sparse_threshold:
            overall_confidence = min(overall_confidence, 0.2)

        limitations: list[str] = []
        for item in question_results:
            limitations.extend(item.limitations)
        limitations = sorted(set([line for line in limitations if line]))

        substantive_dims = {"findings", "severity", "financial", "trend", "recency", "geography"}
        planned_substantive = any(
            hasattr(item, "task") and getattr(item.task, "coverage_dimension", "") in substantive_dims
            for item in outcomes
        )
        substantive_answered = any(
            hasattr(item, "task")
            and getattr(item.task, "coverage_dimension", "") in substantive_dims
            and item.question_result.status in {"adequate_answered", "sparse_answered"}
            for item in outcomes
        )
        if report_band == "adequate" and planned_substantive and not substantive_answered:
            report_band = "sparse"
            overall_confidence = min(overall_confidence, 0.55)
            limitations.append(
                "Report band downgraded because no substantive findings/trend/financial analysis task completed successfully."
            )

        if mode == "llm_loop" and all_tasks:
            unresolved_citation_tasks = [
                task.task_id
                for task in all_tasks
                if task.task_kind == "citation" and task.status != "completed"
            ]
            completion_ratio = self._task_completion_ratio(all_tasks)
            if report_band == "adequate" and (completion_ratio < 0.6 or unresolved_citation_tasks):
                report_band = "sparse"
                overall_confidence = min(overall_confidence, 0.55)
                limitations.append(
                    "Report band downgraded because the llm-loop plan remained materially incomplete."
                )
            if completion_ratio < 1.0:
                limitations.append("Run ended with planned tasks still unresolved.")

        if budget_stopped:
            limitations.append("Run stopped early due to budget or global time cap.")
        if report_band == "none" and report_relevance_score > self.config.sparse_threshold:
            limitations.append("Grounding gate downgraded report band due to insufficient report-level citations.")

        llm_written = None
        if budget.try_reserve("synthesizer", self.config.estimate_synthesizer_usd):
            llm_written = self.writer.write_report(
                query=request.query,
                report_mode=request.report_mode,
                report_band=report_band,
                task_results=[
                    {
                        "question_id": item.question_id,
                        "status": item.status,
                        "best_relevance_score": item.best_relevance_score,
                        "observations": self.composer.filter_public_observations(item.observations),
                        "matched_reports": [row.model_dump() for row in item.matched_reports],
                        "limitations": item.limitations,
                    }
                    for item in question_results
                ],
                citations=[item.model_dump() for item in citations],
                quotes=[item.model_dump() for item in quotes],
                limitations=limitations,
            )
        else:
            budget_stopped = True
            limitations.append("Budget cap reached before full synthesis; generated fallback response.")

        report_outline: list[str] = []
        report_sections: list[ReportSection] = []
        claim_audit: list[ClaimAuditItem] = []

        if llm_written is not None:
            synthesized_public = llm_written.public_report_markdown
            synthesized_appendix = llm_written.appendix_markdown
            if self._contains_public_process_language(synthesized_public):
                synthesized = self.composer.synthesize(
                    query=request.query,
                    report_mode=request.report_mode,
                    report_band=report_band,
                    question_results=question_results,
                    matched_reports=matched_reports,
                    citations=citations,
                    claim_support=claim_support,
                    limitations=limitations,
                )
                synthesized_public = synthesized.public_report_markdown
                synthesized_appendix = synthesized.appendix_markdown
            observations = self.composer.filter_public_observations(
                llm_written.observations or [obs for q in question_results for obs in q.observations][:8]
            )
            limitations = sorted(set(limitations + llm_written.limitations))
            report_outline, report_sections, claim_audit = self._coerce_writer_artifacts(
                writer_outline=llm_written.report_outline,
                writer_sections=llm_written.report_sections,
                writer_claim_audit=llm_written.claim_audit,
                question_results=question_results,
                claim_support=claim_support,
            )
        else:
            synthesized = self.composer.synthesize(
                query=request.query,
                report_mode=request.report_mode,
                report_band=report_band,
                question_results=question_results,
                matched_reports=matched_reports,
                citations=citations,
                claim_support=claim_support,
                limitations=limitations,
            )
            synthesized_public = synthesized.public_report_markdown
            synthesized_appendix = synthesized.appendix_markdown
            observations = synthesized.observations or self.composer.filter_public_observations(
                [obs for q in question_results for obs in q.observations][:8]
            )
            report_outline, report_sections, claim_audit = self._build_fallback_structured_outputs(
                query=request.query,
                report_band=report_band,
                question_results=question_results,
                claim_support=claim_support,
            )

        claim_audit, grounding_warnings = self._validate_claim_audit(
            claim_audit=claim_audit,
            citations=citations,
            quotes=quotes,
        )
        if not report_outline:
            report_outline = [section.title for section in report_sections[:8]]
        if grounding_warnings:
            limitations = sorted(set(limitations + grounding_warnings[:4]))

        subquestion_results = [
            {
                "subquestion_id": item.question_id,
                "hypothesis": item.hypothesis,
                "question": item.question,
                "status": self._map_status_for_compat(item.status),
                "confidence": round(item.best_relevance_score / 100.0, 4),
                "verifier_approved": item.status in {"adequate_answered", "sparse_answered"},
                "verifier_rationale": f"Band status: {item.status}",
                "evidence_summary": item.observations[0] if item.observations else "Evidence remained limited.",
                "key_points": item.observations[:3],
                "attempt_ids": item.attempt_ids,
                "limitations": item.limitations,
            }
            for item in question_results
        ]

        run_memory_paths = RunMemoryPaths(
            manifest=str((Path(self.config.memory_root) / "runs" / correlation_id / "run_manifest.json").resolve()),
            final_report_md=str((Path(self.config.memory_root) / "runs" / correlation_id / "final_report.md").resolve()),
            final_report_json=str((Path(self.config.memory_root) / "runs" / correlation_id / "final_report.json").resolve()),
        )

        response = ResearchV5Response(
            correlation_id=correlation_id,
            report_markdown=synthesized_public,
            report_markdown_public=synthesized_public,
            report_appendix_markdown=synthesized_appendix if request.include_appendix else "",
            question_results=question_results,
            subquestion_results=subquestion_results,
            report_band=report_band,
            report_relevance_score=report_relevance_score,
            observations=observations,
            matched_reports=matched_reports,
            run_memory_paths=run_memory_paths,
            learning_updates=LearningUpdates(
                applied_rules=[item.get("rule_id", "") for item in self.learning_manager.load_active_rules() if item.get("rule_id")],
                new_candidates=[],
                promoted_rules=[],
            ),
            overall_confidence=overall_confidence,
            limitations=limitations,
            trace_summary={
                "mode": mode,
                "question_count": len(question_results),
                "attempt_count": len(attempts),
                "section_count": len(report_sections),
                "supported_claim_count": sum(1 for item in claim_audit if item.supported),
                "skipped_dependency_count": skipped_dependency_count,
                "ungrounded_task_count": sum(1 for item in task_diagnostics if item.grounding_ratio == 0.0),
                "ready_task_count_by_iteration": ready_task_count_by_iteration or [],
                "budget_spent_estimated_usd": budget.spent_estimated_usd,
                "plan_intent": getattr(plan_obj, "intent", ""),
                "iteration_count": iteration_count,
                "task_count": task_count,
                "task_completion_ratio": self._task_completion_ratio(all_tasks or []),
            },
            citations=citations,
            quotes=quotes,
            claim_support=claim_support,
            report_outline=report_outline,
            report_sections=report_sections,
            claim_audit=claim_audit,
            grounding_warnings=grounding_warnings,
            grounding_stats=GroundingStats(
                distinct_report_count=distinct_cited_reports,
                citation_count=len(citations),
                grounding_ratio=grounding_ratio,
            ),
            task_diagnostics=task_diagnostics,
        )

        latency_ms = int((time.perf_counter() - started) * 1000)
        events.append(RunTraceEvent(event_type="run_completed", payload={"latency_ms": latency_ms, "mode": mode}))

        return {
            "response": response,
            "plan": plan_obj,
            "outcomes": outcomes,
            "events": events,
            "attempts": attempts,
            "budget_spent_estimated_usd": budget.spent_estimated_usd,
            "budget_stop_reason": budget_stop_reason,
            "latency_ms": latency_ms,
        }

    def _apply_dependency_skips(
        self,
        *,
        tasks_by_id: dict[str, ResearchTask],
        outcomes_by_task_id: dict[str, TaskOutcome],
    ) -> int:
        skipped = 0
        terminal_without_evidence = {
            "no_evidence",
            "failed",
            "timeout",
            "skipped_dependency",
            "skipped_budget",
            "skipped_time",
        }
        for task in tasks_by_id.values():
            if task.status != "pending":
                continue
            dep_ids = self._task_dependencies(task)
            if not dep_ids:
                continue
            if any(dep_id not in outcomes_by_task_id for dep_id in dep_ids):
                continue
            blocking: list[str] = []
            answered_count = 0
            for dep_id in dep_ids:
                dep_outcome = outcomes_by_task_id.get(dep_id)
                dep_task = tasks_by_id.get(dep_id)
                dep_status = dep_outcome.question_result.status if dep_outcome else (dep_task.status if dep_task else "missing")
                if dep_status in {"adequate_answered", "sparse_answered"}:
                    answered_count += 1
                    continue
                if dep_status in terminal_without_evidence or dep_status in {"failed", "skipped_dependency", "skipped_budget", "skipped_time"}:
                    blocking.append(f"{dep_id}:{dep_status}")
            if answered_count > 0 or len(blocking) != len(dep_ids):
                continue
            task.status = "skipped_dependency"
            outcomes_by_task_id[task.task_id] = self._build_skipped_task_outcome(
                task=task,
                skip_status="skipped_dependency",
                reason=f"Dependency chain did not produce evidence ({', '.join(blocking[:4])}).",
            )
            skipped += 1
        return skipped

    def _ready_tasks(
        self,
        *,
        tasks_by_id: dict[str, ResearchTask],
        outcomes_by_task_id: dict[str, TaskOutcome],
    ) -> list[ResearchTask]:
        ready: list[ResearchTask] = []
        terminal_statuses = {
            "adequate_answered",
            "sparse_answered",
            "no_evidence",
            "failed",
            "timeout",
            "skipped_dependency",
            "skipped_budget",
            "skipped_time",
        }
        for task in tasks_by_id.values():
            if task.status != "pending":
                continue
            dep_ids = self._task_dependencies(task)
            if not dep_ids:
                ready.append(task)
                continue
            if any(dep_id not in outcomes_by_task_id for dep_id in dep_ids):
                continue
            dep_statuses = [outcomes_by_task_id[dep_id].question_result.status for dep_id in dep_ids]
            if not all(status in terminal_statuses for status in dep_statuses):
                continue
            if any(status in {"adequate_answered", "sparse_answered"} for status in dep_statuses):
                ready.append(task)
        return ready

    def _candidate_report_ids_for_task(
        self,
        *,
        task: ResearchTask,
        outcomes_by_task_id: dict[str, TaskOutcome],
    ) -> list[int]:
        dep_ids = self._task_dependencies(task)
        candidate_ids: list[int] = []
        for dep_id in dep_ids:
            dep_outcome = outcomes_by_task_id.get(dep_id)
            if dep_outcome is None:
                continue
            if dep_outcome.question_result.status not in {"adequate_answered", "sparse_answered"}:
                continue
            for item in dep_outcome.question_result.matched_reports:
                if item.report_id not in candidate_ids:
                    candidate_ids.append(item.report_id)
        if candidate_ids:
            return candidate_ids[:500]

        discovery_ids: list[int] = []
        for dep_outcome in outcomes_by_task_id.values():
            if dep_outcome.task.task_kind != "discovery":
                continue
            if dep_outcome.question_result.status not in {"adequate_answered", "sparse_answered"}:
                continue
            for item in dep_outcome.question_result.matched_reports:
                if item.report_id not in discovery_ids:
                    discovery_ids.append(item.report_id)
        return discovery_ids[:500]

    @staticmethod
    def _answered_dependency_count(
        *,
        dep_ids: list[str],
        outcomes_by_task_id: dict[str, TaskOutcome],
    ) -> int:
        count = 0
        for dep_id in dep_ids:
            dep_outcome = outcomes_by_task_id.get(dep_id)
            if dep_outcome is None:
                continue
            if dep_outcome.question_result.status in {"adequate_answered", "sparse_answered"}:
                count += 1
        return count

    @staticmethod
    def _task_dependencies(task: ResearchTask) -> list[str]:
        deps = [dep for dep in task.depends_on if dep]
        if task.parent_task_id and task.parent_task_id not in deps:
            deps.insert(0, task.parent_task_id)
        return deps

    @staticmethod
    def _normalize_followup_task(*, parent_task: ResearchTask, followup: ResearchTask) -> ResearchTask:
        normalized = followup.model_copy(deep=True)
        if ResearchAgentV5Orchestrator._looks_like_recovery_task(normalized):
            normalized.parent_task_id = None
            normalized.depends_on = list(dict.fromkeys([*parent_task.depends_on, *normalized.depends_on]))
        else:
            normalized.parent_task_id = parent_task.task_id
            if normalized.parent_task_id not in normalized.depends_on:
                normalized.depends_on = [normalized.parent_task_id, *normalized.depends_on]
        return normalized

    @staticmethod
    def _looks_like_recovery_task(task: ResearchTask) -> bool:
        text_value = f"{task.question} {task.rationale} {task.sql_hypothesis or ''}".lower()
        return any(
            token in text_value
            for token in ("fix", "cast", "type", "schema", "smoke test", "validate", "repair", "retry", "re-run", "debug")
        )

    @staticmethod
    def _shape_error_retry_limit(error: str | None) -> int:
        return 3 if ResearchAgentV5Orchestrator._is_recoverable_sql_issue(error) else 2

    @staticmethod
    def _is_recoverable_sql_issue(error: str | None) -> bool:
        if not error:
            return False
        lowered = str(error).lower()
        recoverable_markers = (
            "operator does not exist",
            "type casts",
            "cast(",
            "invalidcolumnreference",
            "order by expressions must appear in argument list",
            "string_agg(distinct",
            "anti-pattern detected",
        )
        return any(marker in lowered for marker in recoverable_markers)

    def _build_task_diagnostics(
        self,
        *,
        question_results: list[QuestionResult],
        attempts: list[QuestionAttemptResult],
        outcomes: list[Any],
        citations: list[CitationItem],
    ) -> list[TaskDiagnosticItem]:
        citation_counts: dict[str, int] = {}
        for item in citations:
            citation_counts[item.question_id] = citation_counts.get(item.question_id, 0) + 1
        attempts_by_question: dict[str, list[QuestionAttemptResult]] = {}
        for attempt in attempts:
            attempts_by_question.setdefault(attempt.question_id, []).append(attempt)
        outcome_by_question = {
            item.question_result.question_id: item
            for item in outcomes
            if hasattr(item, "question_result")
        }

        diagnostics: list[TaskDiagnosticItem] = []
        for question in question_results:
            task_outcome = outcome_by_question.get(question.question_id)
            qa_attempts = attempts_by_question.get(question.question_id, [])
            max_row_count = max((int(getattr(item, "row_count", 0) or 0) for item in qa_attempts), default=0)
            if not max_row_count:
                max_row_count = max((len(item.evidence_items) for item in qa_attempts), default=0)
            max_matched = max((len(item.matched_reports) for item in qa_attempts), default=len(question.matched_reports))
            grounding_ratio = round(
                (max_matched / max(max_row_count, 1)) if max_row_count else 0.0,
                4,
            )
            error_message = next((item.error for item in reversed(qa_attempts) if item.error), None)
            error_class = self._classify_error(error_message)
            skip_reason = None
            if question.status == "skipped_dependency":
                skip_reason = "dependency"
            elif question.status == "skipped_budget":
                skip_reason = "budget"
            elif question.status == "skipped_time":
                skip_reason = "time"
            if task_outcome is not None:
                max_row_count = max(max_row_count, int(getattr(task_outcome, "row_count", 0)))
                max_matched = max(max_matched, int(getattr(task_outcome, "matched_report_count", 0)))
                grounding_ratio = max(grounding_ratio, float(getattr(task_outcome, "grounding_ratio", 0.0)))
                error_class = str(getattr(task_outcome, "error_class", error_class))
                error_message = getattr(task_outcome, "error_message", error_message)
                skip_reason = getattr(task_outcome, "skip_reason", skip_reason)
            task_kind = getattr(getattr(task_outcome, "task", None), "task_kind", "analysis")
            diagnostics.append(
                TaskDiagnosticItem(
                    question_id=question.question_id,
                    task_kind=task_kind,
                    status=question.status,
                    row_count=max_row_count,
                    matched_report_count=max_matched,
                    citation_count=citation_counts.get(question.question_id, 0),
                    grounding_ratio=max(0.0, min(1.0, grounding_ratio)),
                    skip_reason=skip_reason,
                    error_class=error_class,
                    error_message=error_message,
                )
            )
        return diagnostics

    def _derive_report_relevance_score(
        self,
        *,
        question_results: list[QuestionResult],
        outcomes: list[Any],
        plan_obj: Any,
        all_tasks: list[ResearchTask],
        mode: str,
    ) -> float:
        max_score = max((item.best_relevance_score for item in question_results), default=0.0)
        if mode != "llm_loop":
            return round(max_score, 2)

        coverage = self._compute_coverage(
            {
                item.question_result.question_id: item
                for item in outcomes
                if hasattr(item, "task") and hasattr(item, "question_result")
            }
        )
        coverage_map = {
            "trend": coverage.trend_coverage,
            "source": coverage.source_coverage,
            "findings": coverage.findings_coverage,
            "severity": coverage.severity_coverage,
            "financial": coverage.financial_coverage,
            "recency": coverage.recency_coverage,
            "geography": coverage.geography_coverage,
        }
        target_dims = [
            dim
            for dim in getattr(plan_obj, "coverage_targets", []) or list(coverage_map)
            if dim in coverage_map
        ]
        if not target_dims:
            return round(max_score, 2)
        average_coverage = sum(coverage_map[dim] for dim in target_dims) / max(len(target_dims), 1)
        completion_ratio = self._task_completion_ratio(all_tasks)
        score = max_score * average_coverage * max(0.5, completion_ratio)
        return round(min(100.0, score), 2)

    @staticmethod
    def _task_completion_ratio(tasks: list[ResearchTask]) -> float:
        if not tasks:
            return 1.0
        completed = sum(1 for task in tasks if task.status == "completed")
        return round(completed / max(len(tasks), 1), 4)

    def _score_to_band_with_grounding(self, *, score: float, citation_report_count: int) -> str:
        if score > self.config.adequate_threshold and citation_report_count >= 2:
            return "adequate"
        if score > self.config.sparse_threshold and citation_report_count >= 1:
            return "sparse"
        return "none"

    def _coerce_writer_artifacts(
        self,
        *,
        writer_outline: list[str],
        writer_sections: list[dict[str, Any]],
        writer_claim_audit: list[dict[str, Any]],
        question_results: list[QuestionResult],
        claim_support: list[ClaimSupportItem],
    ) -> tuple[list[str], list[ReportSection], list[ClaimAuditItem]]:
        outline = [
            self._fallback_section_title(index=index, status="adequate_answered")
            if self._looks_like_internal_section_title(item)
            else item
            for index, item in enumerate(self._normalize_string_list(writer_outline, max_items=12), start=1)
        ]
        sections: list[ReportSection] = []

        for index, payload in enumerate(writer_sections[:12], start=1):
            if not isinstance(payload, dict):
                continue
            section_id = str(payload.get("section_id") or f"S{index}")
            title = self._as_nonempty_str(
                payload.get("title"),
                fallback=self._fallback_section_title(index=index, status="adequate_answered"),
            )
            if self._looks_like_internal_section_title(title):
                title = self._fallback_section_title(index=index, status="adequate_answered")
            summary = self._as_nonempty_str(payload.get("summary"), fallback="Evidence summary was limited.")
            filtered_summary = self.composer.filter_public_observations([summary])
            summary = filtered_summary[0] if filtered_summary else "Evidence summary was limited."
            sections.append(
                ReportSection(
                    section_id=section_id,
                    title=title,
                    summary=summary,
                    key_points=self._normalize_string_list(payload.get("key_points"), max_items=6),
                    related_question_ids=self._normalize_string_list(payload.get("related_question_ids"), max_items=8),
                    citation_ids=self._normalize_string_list(payload.get("citation_ids"), max_items=12),
                    quote_ids=self._normalize_string_list(payload.get("quote_ids"), max_items=12),
                    confidence=self._coerce_float(payload.get("confidence"), default=0.0, minimum=0.0, maximum=1.0),
                )
            )

        if not sections:
            fallback_band = self._score_to_band(
                max((item.best_relevance_score for item in question_results), default=0.0)
            )
            return self._build_fallback_structured_outputs(
                query="",
                report_band=fallback_band,
                question_results=question_results,
                claim_support=claim_support,
            )

        section_by_question: dict[str, str] = {}
        for section in sections:
            for question_id in section.related_question_ids:
                section_by_question.setdefault(question_id, section.section_id)

        claims: list[ClaimAuditItem] = []
        known_sections = {item.section_id for item in sections}
        for index, payload in enumerate(writer_claim_audit[:20], start=1):
            if not isinstance(payload, dict):
                continue
            claim_id = self._as_nonempty_str(payload.get("claim_id"), fallback=f"CA-{index}")
            section_id_raw = payload.get("section_id")
            section_id = str(section_id_raw).strip() if section_id_raw is not None else None
            if section_id and section_id not in known_sections:
                section_id = None
            claim_text = self._as_nonempty_str(payload.get("claim_text"), fallback="")
            if not claim_text:
                continue
            claims.append(
                ClaimAuditItem(
                    claim_id=claim_id,
                    section_id=section_id,
                    claim_text=claim_text,
                    citation_ids=self._normalize_string_list(payload.get("citation_ids"), max_items=12),
                    quote_ids=self._normalize_string_list(payload.get("quote_ids"), max_items=12),
                    supported=bool(payload.get("supported", False)),
                    support_score=self._coerce_float(payload.get("support_score"), default=0.0, minimum=0.0, maximum=1.0),
                    rationale=self._as_optional_text(payload.get("rationale")),
                )
            )

        if claims:
            return outline, sections, claims

        for item in claim_support:
            section_id = section_by_question.get(item.question_id)
            support_score = self._estimate_support_score(len(item.citation_ids), len(item.quote_ids))
            claims.append(
                ClaimAuditItem(
                    claim_id=item.claim_id,
                    section_id=section_id,
                    claim_text=item.claim_text,
                    citation_ids=item.citation_ids,
                    quote_ids=item.quote_ids,
                    supported=bool(item.citation_ids or item.quote_ids),
                    support_score=support_score,
                    rationale="Derived from deterministic claim-support mapping.",
                )
            )
        return outline, sections, claims

    def _build_fallback_structured_outputs(
        self,
        *,
        query: str,
        report_band: str,
        question_results: list[QuestionResult],
        claim_support: list[ClaimSupportItem],
    ) -> tuple[list[str], list[ReportSection], list[ClaimAuditItem]]:
        section_titles: list[str] = []
        sections: list[ReportSection] = []
        claim_by_question = {item.question_id: item for item in claim_support}

        for index, question in enumerate(question_results[:10], start=1):
            section_id = f"S{index}"
            claim = claim_by_question.get(question.question_id)
            title = self._fallback_section_title(index=index, status=question.status)
            filtered_observations = self.composer.filter_public_observations(question.observations)
            summary = filtered_observations[0] if filtered_observations else f"Evidence status: {question.status}."
            section = ReportSection(
                section_id=section_id,
                title=title,
                summary=summary,
                key_points=filtered_observations[:4] or [f"Best relevance score: {question.best_relevance_score:.1f}"],
                related_question_ids=[question.question_id],
                citation_ids=(claim.citation_ids if claim else []),
                quote_ids=(claim.quote_ids if claim else []),
                confidence=round(question.best_relevance_score / 100.0, 4),
            )
            section_titles.append(title)
            sections.append(section)

        if not sections:
            fallback_title = "Corpus Coverage"
            summary = (
                f"No sufficiently related evidence was available for '{query}'."
                if query
                else "No sufficiently related evidence was available."
            )
            sections.append(
                ReportSection(
                    section_id="S1",
                    title=fallback_title,
                    summary=summary,
                    key_points=["No completed task produced report-level evidence above threshold."],
                    related_question_ids=[],
                    citation_ids=[],
                    quote_ids=[],
                    confidence=0.0,
                )
            )
            section_titles = [fallback_title]

        claims: list[ClaimAuditItem] = []
        for item in claim_support:
            linked_section = next(
                (
                    section.section_id
                    for section in sections
                    if item.question_id in section.related_question_ids
                ),
                None,
            )
            support_score = self._estimate_support_score(len(item.citation_ids), len(item.quote_ids))
            claims.append(
                ClaimAuditItem(
                    claim_id=item.claim_id,
                    section_id=linked_section,
                    claim_text=item.claim_text,
                    citation_ids=item.citation_ids,
                    quote_ids=item.quote_ids,
                    supported=bool(item.citation_ids or item.quote_ids),
                    support_score=support_score,
                    rationale="Derived from deterministic claim-support mapping.",
                )
            )

        if not claims and sections:
            claims.append(
                ClaimAuditItem(
                    claim_id="CA-1",
                    section_id=sections[0].section_id,
                    claim_text=sections[0].summary,
                    citation_ids=sections[0].citation_ids,
                    quote_ids=sections[0].quote_ids,
                    supported=bool(sections[0].citation_ids or sections[0].quote_ids),
                    support_score=self._estimate_support_score(len(sections[0].citation_ids), len(sections[0].quote_ids)),
                    rationale="Fallback claim from first section summary.",
                )
            )

        if report_band == "none" and section_titles:
            section_titles = ["Evidence Availability", *section_titles[:4]]
        return section_titles[:10], sections, claims

    @staticmethod
    def _validate_claim_audit(
        *,
        claim_audit: list[ClaimAuditItem],
        citations: list[CitationItem],
        quotes: list[QuoteItem],
    ) -> tuple[list[ClaimAuditItem], list[str]]:
        citation_ids = {item.citation_id for item in citations}
        quote_ids = {item.quote_id for item in quotes}
        warnings: list[str] = []
        normalized: list[ClaimAuditItem] = []

        for item in claim_audit[:24]:
            valid_citations = [cid for cid in item.citation_ids if cid in citation_ids]
            valid_quotes = [qid for qid in item.quote_ids if qid in quote_ids]
            if len(valid_citations) != len(item.citation_ids) or len(valid_quotes) != len(item.quote_ids):
                warnings.append(
                    f"Claim '{item.claim_id}' referenced non-existent citation/quote IDs and was normalized."
                )

            has_grounding = bool(valid_citations or valid_quotes)
            supported = bool(item.supported and has_grounding)
            if item.supported and not has_grounding:
                warnings.append(f"Claim '{item.claim_id}' marked supported without grounding references.")
            if not item.supported and has_grounding and item.support_score >= 0.8:
                supported = True

            support_score = item.support_score
            if support_score <= 0:
                support_score = ResearchAgentV5Orchestrator._estimate_support_score(
                    len(valid_citations),
                    len(valid_quotes),
                )
            if not supported:
                support_score = min(0.49, support_score)

            rationale = item.rationale
            if not rationale:
                rationale = "Grounded by citations/quotes." if supported else "Insufficient grounded support."

            normalized.append(
                ClaimAuditItem(
                    claim_id=item.claim_id,
                    section_id=item.section_id,
                    claim_text=item.claim_text,
                    citation_ids=valid_citations,
                    quote_ids=valid_quotes,
                    supported=supported,
                    support_score=round(support_score, 4),
                    rationale=rationale,
                )
            )

        deduped_warnings = list(dict.fromkeys(warnings))
        return normalized, deduped_warnings

    @staticmethod
    def _normalize_string_list(value: Any, max_items: int) -> list[str]:
        if not isinstance(value, list):
            return []
        out: list[str] = []
        for item in value:
            text_value = str(item).strip()
            if text_value:
                out.append(text_value)
            if len(out) >= max_items:
                break
        return out

    @staticmethod
    def _as_nonempty_str(value: Any, *, fallback: str) -> str:
        text_value = str(value).strip() if value is not None else ""
        return text_value or fallback

    @staticmethod
    def _as_optional_text(value: Any) -> str | None:
        if value is None:
            return None
        text_value = str(value).strip()
        return text_value or None

    @staticmethod
    def _coerce_float(value: Any, *, default: float, minimum: float, maximum: float) -> float:
        try:
            parsed = float(value)
        except Exception:
            parsed = default
        return max(minimum, min(maximum, parsed))

    @staticmethod
    def _estimate_support_score(citation_count: int, quote_count: int) -> float:
        score = 0.3 + (min(citation_count, 3) * 0.2) + (min(quote_count, 2) * 0.1)
        return round(min(1.0, score), 4)

    def _rows_to_evidence(self, db_session, *, rows: list[dict[str, Any]], task: ResearchTask) -> tuple[list[MatchedReportItem], list[Any]]:
        report_ids: set[int] = set()
        evidence_items: list[Any] = []

        for row in rows[:40]:
            extracted_ids = self._extract_report_ids(row)
            for rid in extracted_ids:
                report_ids.add(rid)
            snippet = self._extract_snippet(row)
            if extracted_ids and snippet:
                from .types import AttemptEvidenceItem

                for rid in extracted_ids[:3]:
                    evidence_items.append(
                        AttemptEvidenceItem(
                            report_id=rid,
                            snippet=snippet,
                            source_type="report",
                        )
                    )

        if not report_ids:
            return [], evidence_items[: self.config.max_reports_per_attempt]

        stmt = text(
            """
            SELECT id, report_title, audit_organization, state,
                   publication_date, publication_year, publication_month, original_report_source_url
            FROM reports
            WHERE id IN :report_ids
              AND hidden = false
              AND lifecycle_status = 'active'
            ORDER BY publication_date DESC NULLS LAST, publication_year DESC NULLS LAST, id ASC
            """
        ).bindparams(bindparam("report_ids", expanding=True))
        rows_meta = db_session.execute(stmt, {"report_ids": list(report_ids)}).mappings().all()

        matched: list[MatchedReportItem] = []
        for row in rows_meta:
            publication_date = None
            if row.get("publication_date") is not None:
                publication_date = str(row.get("publication_date"))
            elif row.get("publication_year"):
                month = row.get("publication_month") or 1
                publication_date = f"{int(row['publication_year']):04d}-{int(month):02d}-01"
            matched.append(
                MatchedReportItem(
                    report_id=int(row["id"]),
                    title=row.get("report_title") or f"Report {row['id']}",
                    state=row.get("state"),
                    publication_date=publication_date,
                    relevance_score=0.0,
                    audit_organization=row.get("audit_organization"),
                    original_report_source_url=row.get("original_report_source_url"),
                )
            )

        matched = matched[: self.config.max_reports_per_attempt]
        allowed_ids = {item.report_id for item in matched}
        evidence_items = [item for item in evidence_items if item.report_id in allowed_ids][: self.config.max_reports_per_attempt]
        return matched, evidence_items

    @staticmethod
    def _extract_report_ids(row: dict[str, Any]) -> list[int]:
        ids: list[int] = []
        for key in ("report_id", "report_pk", "id", "report", "reportId", "reportID"):
            if key not in row:
                continue
            try:
                value = int(str(row.get(key)))
                if value > 0:
                    ids.append(value)
            except Exception:
                continue
        for key in ("report_ids", "reportIds", "top_report_ids", "report_id_list"):
            value = row.get(key)
            if value is None:
                continue
            if isinstance(value, str):
                tokens = re.findall(r"\d+", value)
                for token in tokens:
                    parsed = int(token)
                    if parsed > 0:
                        ids.append(parsed)
                continue
            if isinstance(value, (list, tuple)):
                for item in value:
                    try:
                        parsed = int(str(item))
                        if parsed > 0:
                            ids.append(parsed)
                    except Exception:
                        continue
        deduped: list[int] = []
        seen: set[int] = set()
        for value in ids:
            if value in seen:
                continue
            seen.add(value)
            deduped.append(value)
        return deduped[:15]

    @classmethod
    def _extract_report_id(cls, row: dict[str, Any]) -> int | None:
        ids = cls._extract_report_ids(row)
        return ids[0] if ids else None

    @staticmethod
    def _extract_snippet(row: dict[str, Any]) -> str:
        for key in (
            "finding_text",
            "recommendation_text",
            "text",
            "llm_insight",
            "audit_scope",
            "potential_objective_summary",
            "report_title",
        ):
            value = row.get(key)
            if isinstance(value, str) and value.strip():
                collapsed = " ".join(value.split())
                return collapsed[:240] if len(collapsed) <= 240 else collapsed[:237].rstrip() + "..."
        return ""

    def _estimate_relevance(
        self,
        *,
        rows: list[dict[str, Any]],
        matched_reports: list[MatchedReportItem],
        evidence_items: list[Any],
        task: ResearchTask,
    ) -> float:
        if not rows and not matched_reports:
            return 0.0

        row_score = min(35.0, float(len(rows)) * 3.5)
        report_score = min(35.0, float(len(matched_reports)) * 8.0)
        evidence_score = min(15.0, float(len(evidence_items)) * 4.0)

        tokens = [token.lower() for token in re.findall(r"[A-Za-z0-9]{4,}", task.question)[:8]]
        bonus = 0.0
        if tokens and evidence_items:
            joined = " ".join((item.snippet or "") for item in evidence_items).lower()
            matched = sum(1 for token in tokens if token in joined)
            bonus = min(15.0, 15.0 * (matched / max(len(tokens), 1)))

        score = row_score + report_score + evidence_score + bonus
        if not matched_reports:
            score = min(score, self.config.sparse_threshold)
        # Write back same score across matched reports for ranking consistency.
        for item in matched_reports:
            item.relevance_score = round(min(100.0, score), 2)
        return round(min(100.0, score), 2)

    @staticmethod
    def _compute_coverage(outcomes_by_task_id: dict[str, TaskOutcome]) -> CoverageSnapshot:
        dims = {
            "trend": 0.0,
            "source": 0.0,
            "findings": 0.0,
            "severity": 0.0,
            "financial": 0.0,
            "recency": 0.0,
            "geography": 0.0,
        }
        for outcome in outcomes_by_task_id.values():
            dim = outcome.task.coverage_dimension
            if dim not in dims:
                continue
            score = outcome.question_result.best_relevance_score / 100.0
            dims[dim] = max(dims[dim], min(1.0, score))

        return CoverageSnapshot(
            trend_coverage=dims["trend"],
            source_coverage=dims["source"],
            findings_coverage=dims["findings"],
            severity_coverage=dims["severity"],
            financial_coverage=dims["financial"],
            recency_coverage=dims["recency"],
            geography_coverage=dims["geography"],
        )

    @staticmethod
    def _coverage_sufficient(snapshot: CoverageSnapshot) -> bool:
        core_dims = [
            snapshot.trend_coverage,
            snapshot.source_coverage,
            snapshot.findings_coverage,
            snapshot.severity_coverage,
            snapshot.financial_coverage,
            snapshot.recency_coverage,
        ]
        strong = sum(1 for value in core_dims if value >= 0.6)
        medium = sum(1 for value in core_dims if value >= 0.4)
        return strong >= 3 and medium >= 4

    def _load_recent_run_summaries(self, db_session, *, limit: int) -> list[dict]:
        try:
            rows = db_session.execute(
                text(
                    """
                    SELECT id, report_band, report_relevance_score, created_at
                    FROM research_agent_v5_runs
                    ORDER BY created_at DESC
                    LIMIT :limit
                    """
                ),
                {"limit": int(limit)},
            ).mappings().all()
            return [dict(row) for row in rows]
        except Exception:
            return []

    def _score_to_band(self, score: float) -> str:
        if score > self.config.adequate_threshold:
            return "adequate"
        if score > self.config.sparse_threshold:
            return "sparse"
        return "none"

    @staticmethod
    def _map_status_for_compat(status: str) -> str:
        if status in {"adequate_answered", "sparse_answered"}:
            return "approved"
        if status in {"no_evidence", "skipped_dependency", "skipped_budget", "skipped_time"}:
            return "unresolved"
        return status

    @staticmethod
    def _build_failed_outcome(*, question_id: str, reason: str, plan) -> WorkerOutcome:
        question = next((item for item in plan.questions if item.question_id == question_id), None)
        hypothesis = question.hypothesis if question else "Question failed before execution."
        qtext = question.question if question else "Question failed before execution."
        result = {
            "question_id": question_id,
            "hypothesis": hypothesis,
            "question": qtext,
            "status": "failed",
            "best_relevance_score": 0.0,
            "observations": ["Question branch failed before usable evidence was produced."],
            "matched_reports": [],
            "attempt_ids": [],
            "limitations": [f"Branch failure: {reason}"],
        }
        from .types import QuestionResult

        return WorkerOutcome(question_result=QuestionResult(**result), attempts=[], events=[])

    @staticmethod
    def _build_failed_task_outcome(*, task: ResearchTask, reason: str) -> TaskOutcome:
        result = QuestionResult(
            question_id=task.task_id,
            hypothesis=task.sql_hypothesis or task.rationale,
            question=task.question,
            status="failed",
            best_relevance_score=0.0,
            observations=["Task failed before producing usable evidence."],
            matched_reports=[],
            attempt_ids=[],
            limitations=[f"Task failure: {reason}"],
        )
        reflection = TaskReflectionOutput(
            task_id=task.task_id,
            answered=False,
            relevance_score=0.0,
            evidence_summary="Task failure prevented reflection.",
            missing_evidence=["Task failed."],
            followup_tasks=[],
        )
        return TaskOutcome(
            task=task,
            question_result=result,
            attempts=[],
            events=[],
            reflection=reflection,
            followups=[],
            error_class="unknown",
            error_message=reason,
        )

    @staticmethod
    def _build_skipped_task_outcome(*, task: ResearchTask, skip_status: str, reason: str) -> TaskOutcome:
        result = QuestionResult(
            question_id=task.task_id,
            hypothesis=task.sql_hypothesis or task.rationale,
            question=task.question,
            status=skip_status,
            best_relevance_score=0.0,
            observations=[reason],
            matched_reports=[],
            attempt_ids=[],
            limitations=[reason],
        )
        reflection = TaskReflectionOutput(
            task_id=task.task_id,
            answered=False,
            relevance_score=0.0,
            evidence_summary=reason,
            missing_evidence=[reason],
            followup_tasks=[],
        )
        return TaskOutcome(
            task=task,
            question_result=result,
            attempts=[],
            events=[],
            reflection=reflection,
            followups=[],
            skip_reason=(
                "dependency"
                if skip_status == "skipped_dependency"
                else "budget"
                if skip_status == "skipped_budget"
                else "time"
                if skip_status == "skipped_time"
                else None
            ),
            error_class="none",
        )

    @staticmethod
    def _classify_error(error: str | None) -> str:
        if not error:
            return "none"
        text_value = str(error).lower()
        if "timeout" in text_value or "statement timeout" in text_value:
            return "timeout"
        if "syntax error" in text_value or "undefinedfunction" in text_value or "operator does not exist" in text_value:
            return "sql_shape"
        if "connection" in text_value and ("closed" in text_value or "reset" in text_value):
            return "transient"
        if "database" in text_value or "psycopg2" in text_value:
            return "db"
        if "reject" in text_value or "validation" in text_value:
            return "validation"
        return "unknown"

    @staticmethod
    def _fallback_section_title(*, index: int, status: str) -> str:
        if status in {"skipped_dependency", "skipped_budget", "skipped_time", "no_evidence"}:
            return f"Evidence Gap {index}"
        return f"Finding {index}"

    @staticmethod
    def _looks_like_internal_section_title(title: str) -> bool:
        lowered = (title or "").strip().lower()
        if not lowered:
            return False
        prefixes = (
            "which ",
            "run the sql query",
            "export the query results",
            "validate that returned rows",
            "download or confirm",
            "review the extracted rows",
            "for the discovered reports",
            "after fixing",
            "fix the sql",
            "assess completeness",
        )
        return lowered.endswith("?") or any(lowered.startswith(prefix) for prefix in prefixes)

    def _contains_public_process_language(self, markdown: str) -> bool:
        lowered = (markdown or "").lower()
        markers = set(self.composer.PROCEDURAL_MARKERS) | {
            "task matched",
            "in this run",
            "the available audit search",
        }
        return any(marker in lowered for marker in markers)

    @staticmethod
    def _build_timeout_outcome(*, question: dict) -> WorkerOutcome:
        from .types import QuestionResult

        result = QuestionResult(
            question_id=question["question_id"],
            hypothesis=question["hypothesis"],
            question=question["question"],
            status="timeout",
            best_relevance_score=0.0,
            observations=["Question branch timed out before completion."],
            matched_reports=[],
            attempt_ids=[],
            limitations=["Global run budget exceeded before this branch completed."],
        )
        return WorkerOutcome(question_result=result, attempts=[], events=[], budget_stopped=True)
