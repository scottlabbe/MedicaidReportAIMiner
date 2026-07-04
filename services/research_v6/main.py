"""Canonical CLI entrypoint and Ralph Loop runner for v6."""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
import uuid
from collections import Counter
from pathlib import Path

from .agents.analyst.agent import AnalystAgent
from .agents.evaluator.agent import EvaluatorAgent
from .agents.planner.agent import PlannerAgent
from .agents.report_compiler.agent import ReportCompilerAgent
from .agents.sql_agent.agent import SQLAgent
from .config import ResearchV6Config
from .tools.file_ops import WorkspaceFileOps
from .types import CitationItem, PlannerTask, ResearchV6RunResult, SQLQueryAttempt
from .utils.cost_tracker import CostTracker
from .utils.logger import StructuredLogger


def assemble_system_prompt(shared_context_path: str, agent_prompt_path: str) -> str:
    shared = Path(shared_context_path).read_text(encoding="utf-8")
    role = Path(agent_prompt_path).read_text(encoding="utf-8")
    return f"{shared.strip()}\n\n---\n\n{role.strip()}"


class RalphLoopRunner:
    def __init__(self, config: ResearchV6Config | None = None):
        self.config = config or ResearchV6Config()

    def run(self, *, question: str, db_session=None) -> ResearchV6RunResult:
        started = time.perf_counter()
        correlation_id = str(uuid.uuid4())
        run_dir = Path(self.config.workspace_root) / correlation_id
        workspace_dir = run_dir / "workspace"
        if workspace_dir.exists():
            shutil.rmtree(workspace_dir)
        workspace_dir.mkdir(parents=True, exist_ok=True)

        file_ops = WorkspaceFileOps(workspace_dir)
        logger = StructuredLogger()
        cost_tracker = CostTracker()
        executed_queries: list[SQLQueryAttempt] = []
        citations: list[CitationItem] = []
        limitations: list[str] = []
        status = "completed"
        iterations_used = 0

        file_ops.write_workspace_file("research_plan.md", _initial_plan_markdown(question))
        file_ops.write_workspace_file("findings.md", "# Research Findings\n")
        file_ops.write_workspace_file("diagnostics.md", "# Execution Diagnostics\n")

        planner_prompt = assemble_system_prompt(
            self.config.shared_context_path,
            str(Path(self.config.agents_root) / "planner" / "prompt.md"),
        )
        sql_prompt = assemble_system_prompt(
            self.config.shared_context_path,
            str(Path(self.config.agents_root) / "sql_agent" / "prompt.md"),
        )
        analyst_prompt = assemble_system_prompt(
            self.config.shared_context_path,
            str(Path(self.config.agents_root) / "analyst" / "prompt.md"),
        )
        report_prompt = assemble_system_prompt(
            self.config.shared_context_path,
            str(Path(self.config.agents_root) / "report_compiler" / "prompt.md"),
        )
        evaluator_prompt = assemble_system_prompt(
            self.config.shared_context_path,
            str(Path(self.config.agents_root) / "evaluator" / "prompt.md"),
        )

        sql_agent = SQLAgent(
            config=self.config,
            system_prompt=sql_prompt,
            session_factory=_make_db_session_factory(db_session),
        )
        analyst_agent = AnalystAgent(config=self.config, system_prompt=analyst_prompt)
        planner_agent = PlannerAgent(
            config=self.config,
            system_prompt=planner_prompt,
            file_ops=file_ops,
            sql_agent=sql_agent,
            analyst_agent=analyst_agent,
            cost_tracker=cost_tracker,
            logger=logger,
        )
        report_compiler = ReportCompilerAgent(config=self.config, system_prompt=report_prompt)
        evaluator_agent = EvaluatorAgent(config=self.config, system_prompt=evaluator_prompt)

        for iteration in range(1, self.config.max_iterations + 1):
            if (time.perf_counter() - started) > self.config.run_timeout_s:
                status = "partial"
                limitations.append("Run stopped due to configured runtime timeout.")
                logger.log("runtime_timeout", iteration=iteration)
                break

            iterations_used = iteration
            current_plan = file_ops.read_workspace_file("research_plan.md")
            current_findings = file_ops.read_workspace_file("findings.md")
            logger.log("iteration_started", iteration=iteration)

            planner_result = planner_agent.run_iteration(
                question=question,
                research_plan_markdown=current_plan,
                findings_markdown=current_findings,
                iteration=iteration,
            )
            file_ops.write_workspace_file("research_plan.md", planner_result.output.research_plan_markdown)
            cleaned_new_findings = _strip_conversational_closers(planner_result.output.new_findings_markdown)
            has_evidence = any(item.status == "ok" and item.row_count > 0 for item in planner_result.attempts)
            if cleaned_new_findings.strip() and has_evidence:
                file_ops.append_workspace_file("findings.md", cleaned_new_findings)
            elif cleaned_new_findings.strip():
                file_ops.append_workspace_file(
                    "diagnostics.md",
                    _render_iteration_diagnostics(
                        iteration=iteration,
                        attempts=planner_result.attempts,
                        limitations=planner_result.limitations,
                        planner_findings=cleaned_new_findings,
                    ),
                )
            elif planner_result.limitations:
                file_ops.append_workspace_file(
                    "diagnostics.md",
                    _render_iteration_diagnostics(
                        iteration=iteration,
                        attempts=planner_result.attempts,
                        limitations=planner_result.limitations,
                        planner_findings="",
                    ),
                )

            executed_queries.extend(planner_result.attempts)
            citations.extend(planner_result.citations)
            limitations.extend(planner_result.limitations)
            logger.log(
                "iteration_completed",
                iteration=iteration,
                planner_status=planner_result.output.status,
                query_attempts=len(planner_result.attempts),
            )

            if planner_result.output.status == "complete":
                break
            if planner_result.output.status == "incomplete":
                status = "partial"
                limitations.append("Planner marked the run as incomplete before max iterations.")
                break
            if iteration == self.config.max_iterations:
                status = "partial"
                limitations.append("Reached max iteration limit before planner marked complete.")

        final_plan = file_ops.read_workspace_file("research_plan.md")
        if status in {"partial", "failed"}:
            final_plan = _set_plan_status(
                final_plan,
                "incomplete" if status == "partial" else "failed",
            )
            file_ops.write_workspace_file("research_plan.md", final_plan)
        findings_md = file_ops.read_workspace_file("findings.md")
        final_report = report_compiler.compile_report(
            question=question,
            research_plan_markdown=final_plan,
            findings_markdown=findings_md,
        )
        final_report = _strip_conversational_closers(final_report)
        file_ops.write_workspace_file("final_report.md", final_report)
        logger.log("report_compiled", report_chars=len(final_report))

        try:
            eval_comments = evaluator_agent.evaluate(
                question=question,
                final_report_markdown=final_report,
                findings_markdown=findings_md,
            )
        except Exception as exc:  # non-blocking evaluator
            eval_comments = (
                "# Evaluation Comments\n\n"
                "## Overall Assessment\n"
                f"Evaluator failed non-blockingly: {exc}"
            )
            limitations.append("Evaluator failed; report output still produced.")
            logger.log("evaluator_failed", error=str(exc))

        file_ops.write_workspace_file("eval_comments.md", eval_comments)
        output_paths = {
            "research_plan_md": str((workspace_dir / "research_plan.md").resolve()),
            "findings_md": str((workspace_dir / "findings.md").resolve()),
            "diagnostics_md": str((workspace_dir / "diagnostics.md").resolve()),
            "final_report_md": str((workspace_dir / "final_report.md").resolve()),
            "eval_comments_md": str((workspace_dir / "eval_comments.md").resolve()),
        }

        dedup_citations = _dedupe_citations(citations)
        latency_ms = int((time.perf_counter() - started) * 1000)
        if status == "completed" and _plan_status(final_plan) != "complete":
            status = "partial"
        run_summary = _build_run_summary(
            status=status,
            iterations_used=iterations_used,
            latency_ms=latency_ms,
            executed_queries=executed_queries,
            trace_events=logger.events,
        )
        file_ops.write_workspace_file("run_summary.json", json.dumps(run_summary, indent=2, ensure_ascii=True, default=str))
        file_ops.append_workspace_file("diagnostics.md", _render_run_summary_block(run_summary))
        output_paths["run_summary_json"] = str((workspace_dir / "run_summary.json").resolve())

        return ResearchV6RunResult(
            correlation_id=correlation_id,
            status=status,  # type: ignore[arg-type]
            iterations_used=iterations_used,
            workspace_dir=str(workspace_dir.resolve()),
            output_paths=output_paths,
            report_markdown_public=final_report,
            eval_comments_markdown=eval_comments,
            citations=dedup_citations,
            executed_queries=executed_queries,
            limitations=_dedupe_strings(limitations),
            latency_ms=latency_ms,
            cost_usage=cost_tracker.to_dict(),
            trace_events=logger.events,
        )


def _initial_plan_markdown(question: str) -> str:
    return (
        "# Research Plan\n\n"
        "## Question\n"
        f"{question}\n\n"
        "## Status\n"
        "in_progress\n\n"
        "## Tasks\n\n"
    )


def _plan_status(research_plan_markdown: str) -> str:
    match = re.search(r"## Status\s*\n([^\n]+)", research_plan_markdown, flags=re.MULTILINE)
    return match.group(1).strip().lower() if match else "in_progress"


def _set_plan_status(research_plan_markdown: str, status: str) -> str:
    if re.search(r"## Status\s*\n[^\n]+", research_plan_markdown, flags=re.MULTILINE):
        return re.sub(
            r"(## Status\s*\n)([^\n]+)",
            rf"\g<1>{status}",
            research_plan_markdown,
            count=1,
            flags=re.MULTILINE,
        )
    return research_plan_markdown.rstrip() + f"\n\n## Status\n{status}\n"


def _render_iteration_diagnostics(
    *,
    iteration: int,
    attempts: list[SQLQueryAttempt],
    limitations: list[str],
    planner_findings: str,
) -> str:
    lines = [f"## Iteration {iteration}"]
    if attempts:
        lines.append("")
        lines.append("### Query attempts")
        for item in attempts:
            lines.append(
                f"- {item.task_id}/{item.query_id} attempt {item.attempt_index}: "
                f"status={item.status}, rows={item.row_count}, duration_ms={item.duration_ms}, "
                f"fingerprint={item.sql_fingerprint or 'n/a'}, "
                f"error_class={item.error_class or 'n/a'}, "
                f"recovery={item.recovery_action or 'none'}"
            )
            if item.error:
                lines.append(f"  error: {item.error}")
    if limitations:
        lines.append("")
        lines.append("### Limitations")
        for limitation in limitations:
            lines.append(f"- {limitation}")
    if planner_findings.strip():
        lines.append("")
        lines.append("### Planner diagnostic notes")
        lines.append(planner_findings.strip())
    return "\n".join(lines).strip() + "\n"


def _strip_conversational_closers(markdown: str) -> str:
    lines = (markdown or "").splitlines()
    if not lines:
        return markdown
    patterns = (
        r"^\s*if you want,?\s+i can\b",
        r"^\s*which would you prefer",
        r"^\s*would you like me to\b",
    )
    cleaned = [
        line
        for line in lines
        if not any(re.search(pattern, line, flags=re.IGNORECASE) for pattern in patterns)
    ]
    return "\n".join(cleaned).strip() + ("\n" if markdown.endswith("\n") else "")


def _dedupe_strings(items: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        normalized = item.strip()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        out.append(normalized)
    return out


def _dedupe_citations(items: list[CitationItem]) -> list[CitationItem]:
    out: list[CitationItem] = []
    seen: set[int] = set()
    for citation in items:
        if citation.report_id in seen:
            continue
        seen.add(citation.report_id)
        out.append(citation)
    return out


def _get_db_session():
    # Delay import to avoid global app side effects during module import.
    from app import db

    return db.session


def _refresh_db_session():
    from app import db

    remove = getattr(db.session, "remove", None)
    if callable(remove):
        try:
            remove()
        except Exception:
            pass
    return db.session


def _make_db_session_factory(db_session):
    if db_session is None:
        return _refresh_db_session
    if callable(db_session):
        return db_session
    if hasattr(db_session, "new_session") and callable(getattr(db_session, "new_session")):
        return db_session.new_session
    return lambda: db_session


def _build_run_summary(
    *,
    status: str,
    iterations_used: int,
    latency_ms: int,
    executed_queries: list[SQLQueryAttempt],
    trace_events: list[dict[str, object]],
) -> dict[str, object]:
    total_attempts = len(executed_queries)
    success_count = sum(1 for item in executed_queries if item.status == "ok")
    error_count = total_attempts - success_count
    total_sql_duration_ms = sum(item.duration_ms for item in executed_queries)
    error_class_counts = Counter((item.error_class or "unknown") for item in executed_queries if item.status == "error")
    return {
        "status": status,
        "iterations_used": iterations_used,
        "latency_ms": latency_ms,
        "sql_metrics": {
            "total_attempts": total_attempts,
            "success_count": success_count,
            "error_count": error_count,
            "total_sql_duration_ms": total_sql_duration_ms,
            "average_sql_duration_ms": int(total_sql_duration_ms / total_attempts) if total_attempts else 0,
            "error_class_counts": dict(sorted(error_class_counts.items())),
        },
        "executed_queries": [item.model_dump() for item in executed_queries],
        "trace_events": trace_events,
    }


def _render_run_summary_block(run_summary: dict[str, object]) -> str:
    sql_metrics = run_summary.get("sql_metrics", {})
    if not isinstance(sql_metrics, dict):
        sql_metrics = {}
    lines = [
        "## Run summary",
        "",
        f"- status: {run_summary.get('status', 'unknown')}",
        f"- iterations_used: {run_summary.get('iterations_used', 0)}",
        f"- latency_ms: {run_summary.get('latency_ms', 0)}",
        f"- sql_attempts: {sql_metrics.get('total_attempts', 0)}",
        f"- sql_successes: {sql_metrics.get('success_count', 0)}",
        f"- sql_errors: {sql_metrics.get('error_count', 0)}",
        f"- total_sql_duration_ms: {sql_metrics.get('total_sql_duration_ms', 0)}",
        f"- average_sql_duration_ms: {sql_metrics.get('average_sql_duration_ms', 0)}",
    ]
    error_class_counts = sql_metrics.get("error_class_counts", {})
    if isinstance(error_class_counts, dict) and error_class_counts:
        rendered_counts = ", ".join(f"{key}={value}" for key, value in sorted(error_class_counts.items()))
        lines.append(f"- error_classes: {rendered_counts}")
    return "\n".join(lines)


def _read_question_from_stdin() -> str:
    text = sys.stdin.read().strip()
    return text


def cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Research Agent v6 PRD Ralph Loop.")
    parser.add_argument("question", nargs="?", help="Natural language research question.")
    args = parser.parse_args(argv)

    question = (args.question or "").strip()
    if not question:
        question = _read_question_from_stdin()
    if not question:
        print("Error: question is required via CLI arg or stdin.", file=sys.stderr)
        return 2

    from app import app, db

    runner = RalphLoopRunner()
    with app.app_context():
        result = runner.run(question=question, db_session=db.session)
    print(f"correlation_id: {result.correlation_id}")
    print(f"status: {result.status}")
    print(f"iterations_used: {result.iterations_used}")
    print(f"workspace_dir: {result.workspace_dir}")
    print("output_files:")
    print(f"  research_plan.md: {result.output_paths.get('research_plan_md', '')}")
    print(f"  findings.md: {result.output_paths.get('findings_md', '')}")
    print(f"  final_report.md: {result.output_paths.get('final_report_md', '')}")
    print(f"  eval_comments.md: {result.output_paths.get('eval_comments_md', '')}")
    print(f"latency_ms: {result.latency_ms}")
    return 0


if __name__ == "__main__":
    raise SystemExit(cli_main())
