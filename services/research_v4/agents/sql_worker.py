"""SQLResearchWorkerAgent for parallel sub-question execution."""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from typing import Any

import os

import instructor
from instructor import Mode
from openai import OpenAI
from pydantic import BaseModel, Field

from ..config import ResearchV4Config
from ..json_utils import dumps_json_safe
from ..schema_catalog import SchemaCatalog
from ..sql_executor import execute_readonly_sql
from ..sql_safety import validate_and_normalize_sql
from ..types import FollowupItem, SQLAttemptResult, SubQuestionResult, VerifierResult
from .verifier import AnswerVerifierAgent


class _SQLGenerationOutput(BaseModel):
    sql: str
    sql_params: dict[str, Any] = Field(default_factory=dict)
    rationale: str


class _FollowupOutput(BaseModel):
    question: str
    rationale: str = ""


@dataclass
class WorkerOutcome:
    subresult: SubQuestionResult
    attempts: list[SQLAttemptResult]
    followups: list[FollowupItem]
    events: list[dict[str, Any]]
    verifier: VerifierResult


class SQLResearchWorkerAgent:
    def __init__(self, config: ResearchV4Config):
        self.config = config
        self.verifier = AnswerVerifierAgent(config)

    def run_subquestion(
        self,
        *,
        subquestion: dict,
        schema_catalog: SchemaCatalog,
        required_filters: dict[str, Any],
        session_factory,
    ) -> WorkerOutcome:
        started = time.perf_counter()
        attempts: list[SQLAttemptResult] = []
        followups: list[FollowupItem] = []
        events: list[dict[str, Any]] = []

        current_question = subquestion["question"]
        verifier_result = VerifierResult(
            approved=False,
            confidence=0.0,
            rubric={"relevance": 0.0, "completeness": 0.0, "data_quality": 0.0, "consistency": 0.0},
            rationale="No verifier run executed.",
            missing_evidence=[],
        )

        status = "unresolved"
        limitations: list[str] = []
        key_points: list[str] = []
        evidence_summary = "No valid evidence generated."

        for round_index in range(1, self.config.max_followup_rounds_per_subquestion + 2):
            if (time.perf_counter() - started) > self.config.query_budget_per_subquestion_s:
                status = "timeout"
                limitations.append("Per-subquestion budget exceeded before reaching confidence threshold.")
                events.append({"event_type": "subquestion_timeout", "round": round_index})
                break

            followup_context = [item.model_dump() for item in followups]
            for attempt_index in range(1, self.config.max_sql_attempts_per_round + 1):
                attempt_id = f"A-{uuid.uuid4()}"
                generated = self._generate_sql(
                    question=current_question,
                    subquestion=subquestion,
                    schema_catalog=schema_catalog,
                    required_filters=required_filters,
                    prior_attempts=[a.model_dump() for a in attempts],
                    followups=followup_context,
                )

                check = validate_and_normalize_sql(
                    sql=generated.sql,
                    catalog=schema_catalog,
                    row_limit_default=self.config.row_limit_default,
                    row_limit_hard_max=self.config.row_limit_hard_max,
                    required_filters=required_filters,
                    sql_params=generated.sql_params,
                )

                attempt = SQLAttemptResult(
                    attempt_id=attempt_id,
                    subquestion_id=subquestion["subquestion_id"],
                    round_index=round_index,
                    attempt_index=attempt_index,
                    generated_sql=generated.sql,
                    normalized_sql=check.normalized_sql,
                    sql_params=generated.sql_params,
                    approved_by_sql_checker=check.approved,
                    sql_checker_reasons=check.reasons,
                    inferred_tables=check.inferred_tables,
                )

                if not check.approved or not check.normalized_sql:
                    attempt.error = "SQL rejected by safety checker"
                    attempts.append(attempt)
                    events.append(
                        {
                            "event_type": "sql_rejected",
                            "subquestion_id": subquestion["subquestion_id"],
                            "attempt_id": attempt_id,
                            "reasons": check.reasons,
                        }
                    )
                    continue

                with session_factory() as worker_session:
                    exec_result = execute_readonly_sql(
                        worker_session,
                        sql=check.normalized_sql,
                        params=generated.sql_params,
                        statement_timeout_ms=self.config.statement_timeout_ms,
                    )

                attempt.duration_ms = exec_result["duration_ms"]
                attempt.row_count = exec_result["row_count"]
                attempt.sample_rows = exec_result["sample_rows"]
                attempt.error = exec_result["error"]
                attempts.append(attempt)

                events.append(
                    {
                        "event_type": "sql_executed",
                        "subquestion_id": subquestion["subquestion_id"],
                        "attempt_id": attempt_id,
                        "row_count": attempt.row_count,
                        "error": attempt.error,
                    }
                )

                evidence_summary = self._build_evidence_summary(attempts)
                verifier_result = self.verifier.verify(
                    subquestion=subquestion,
                    attempts=[a.model_dump() for a in attempts],
                    evidence_summary=evidence_summary,
                )
                events.append(
                    {
                        "event_type": "verifier_scored",
                        "subquestion_id": subquestion["subquestion_id"],
                        "attempt_id": attempt_id,
                        "approved": verifier_result.approved,
                        "confidence": verifier_result.confidence,
                    }
                )
                if verifier_result.approved:
                    status = "approved"
                    key_points = self._extract_key_points(attempts)
                    break

            if status == "approved":
                break

            if round_index <= self.config.max_followup_rounds_per_subquestion:
                followup = self._generate_followup(
                    subquestion=subquestion,
                    current_question=current_question,
                    attempts=[a.model_dump() for a in attempts],
                    verifier=verifier_result.model_dump(),
                )
                followup_question, followup_rationale = self._sanitize_followup(
                    followup.question,
                    followup.rationale,
                )
                followups.append(
                    FollowupItem(
                        subquestion_id=subquestion["subquestion_id"],
                        round_index=round_index,
                        question=followup_question,
                        rationale=followup_rationale,
                        answer_summary="Generated for autonomous retry.",
                        linked_attempt_ids=[a.attempt_id for a in attempts if a.round_index == round_index],
                    )
                )
                current_question = followup_question
                events.append(
                    {
                        "event_type": "followup_generated",
                        "subquestion_id": subquestion["subquestion_id"],
                        "round": round_index,
                        "question": followup_question,
                    }
                )

        if status != "approved":
            if status not in {"timeout", "failed"}:
                status = "unresolved"
            limitations.append("Unable to reach verifier confidence threshold after retries.")
            limitations.extend(verifier_result.missing_evidence)

        subresult = SubQuestionResult(
            subquestion_id=subquestion["subquestion_id"],
            hypothesis=subquestion["hypothesis"],
            question=subquestion["question"],
            status=status,
            confidence=verifier_result.confidence,
            verifier_approved=verifier_result.approved,
            verifier_rationale=verifier_result.rationale,
            evidence_summary=evidence_summary,
            key_points=key_points,
            attempt_ids=[a.attempt_id for a in attempts],
            limitations=sorted(set(limitations)),
        )

        return WorkerOutcome(
            subresult=subresult,
            attempts=attempts,
            followups=followups,
            events=events,
            verifier=verifier_result,
        )

    def _generate_sql(
        self,
        *,
        question: str,
        subquestion: dict,
        schema_catalog: SchemaCatalog,
        required_filters: dict[str, Any],
        prior_attempts: list[dict[str, Any]],
        followups: list[dict[str, Any]],
    ) -> _SQLGenerationOutput:
        instructions = (
            "You are SQLResearchWorkerAgent. Generate a single read-only PostgreSQL SELECT statement for the sub-question. "
            "Never emit DDL/DML or multiple statements. Use only columns/tables present in schema catalog. "
            "Always include deterministic ordering for ranked output."
        )
        payload = {
            "question": question,
            "subquestion": subquestion,
            "required_filters": required_filters,
            "schema_catalog": schema_catalog.as_prompt_payload(),
            "prior_attempts": prior_attempts,
            "followups": followups,
            "output_schema": _SQLGenerationOutput.model_json_schema(),
            "rules": [
                "Represent all required_filters in SQL predicates and/or SQL params.",
                "If required filters cannot be represented with available schema, still return best SQL and explain in rationale.",
            ],
        }
        try:
            from agents import Agent, Runner
            agent = Agent(
                name="SQLResearchWorkerAgent",
                instructions=instructions,
                model=self.config.sql_model,
                output_type=_SQLGenerationOutput,
            )
            result = Runner.run_sync(agent, input=dumps_json_safe(payload))
            output = result.final_output
            if not isinstance(output, _SQLGenerationOutput):
                raise RuntimeError("SQLResearchWorkerAgent returned invalid output")
            return output
        except Exception:
            client = instructor.patch(OpenAI(api_key=os.environ.get("OPENAI_API_KEY")), mode=Mode.TOOLS)
            return client.chat.completions.create(
                model=self.config.sql_model,
                response_model=_SQLGenerationOutput,
                messages=[
                    {"role": "system", "content": instructions},
                    {"role": "user", "content": dumps_json_safe(payload)},
                ],
            )

    def _generate_followup(
        self,
        *,
        subquestion: dict,
        current_question: str,
        attempts: list[dict[str, Any]],
        verifier: dict[str, Any],
    ) -> _FollowupOutput:
        instructions = (
            "You generate one focused follow-up sub-question when evidence is insufficient. "
            "The follow-up should be answerable directly from SQL and should reduce uncertainty."
        )
        payload = {
            "subquestion": subquestion,
            "current_question": current_question,
            "attempts": attempts,
            "verifier": verifier,
            "output_schema": _FollowupOutput.model_json_schema(),
        }
        try:
            from agents import Agent, Runner
            agent = Agent(
                name="FollowupQuestionAgent",
                instructions=instructions,
                model=self.config.sql_model,
                output_type=_FollowupOutput,
            )
            result = Runner.run_sync(agent, input=dumps_json_safe(payload))
            output = result.final_output
            if not isinstance(output, _FollowupOutput):
                raise RuntimeError("FollowupQuestionAgent returned invalid output")
            return output
        except Exception:
            client = instructor.patch(OpenAI(api_key=os.environ.get("OPENAI_API_KEY")), mode=Mode.TOOLS)
            output = client.chat.completions.create(
                model=self.config.sql_model,
                response_model=_FollowupOutput,
                messages=[
                    {"role": "system", "content": instructions},
                    {"role": "user", "content": dumps_json_safe(payload)},
                ],
            )
            return output

    @staticmethod
    def _build_evidence_summary(attempts: list[SQLAttemptResult]) -> str:
        ok_attempts = [a for a in attempts if a.error is None and a.approved_by_sql_checker]
        if not ok_attempts:
            return "No successful SQL attempts yet."
        total_rows = sum(a.row_count for a in ok_attempts)
        return f"{len(ok_attempts)} successful SQL attempts; total rows returned: {total_rows}."

    @staticmethod
    def _extract_key_points(attempts: list[SQLAttemptResult]) -> list[str]:
        points: list[str] = []
        for attempt in attempts:
            if attempt.error is None and attempt.row_count > 0:
                points.append(
                    f"{attempt.attempt_id}: returned {attempt.row_count} rows from {', '.join(attempt.inferred_tables) or 'inferred tables'}"
                )
        return points[:5]

    @staticmethod
    def _sanitize_followup(question: str, rationale: str) -> tuple[str, str]:
        clean_question = (question or "").strip()
        if not clean_question:
            clean_question = "Refine the prior SQL into one SELECT query using available tables and required filters."
        if len(clean_question) > 500:
            clean_question = clean_question[:497].rstrip() + "..."

        clean_rationale = (rationale or "").strip()
        if not clean_rationale:
            clean_rationale = "Follow-up generated to improve evidence coverage after low-confidence verification."

        return clean_question, clean_rationale
