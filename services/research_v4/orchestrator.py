"""Research Agent v4 orchestrator with parallel sub-question execution."""
from __future__ import annotations

import logging
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date

from sqlalchemy.orm import sessionmaker

from .agents import (
    NarrativeReportSynthesizerAgent,
    QuestionPlannerAgent,
    ReportSynthesizerAgent,
    SQLResearchWorkerAgent,
    WorkerOutcome,
)
from .config import ResearchV4Config
from .schema_catalog import load_schema_catalog
from .source_grounding import build_grounding_bundle
from .types import ResearchV4Request, ResearchV4Response, RunTraceEvent, SubQuestionResult, VerifierResult

logger = logging.getLogger(__name__)


class ResearchAgentV4Orchestrator:
    def __init__(self, config: ResearchV4Config | None = None):
        self.config = config or ResearchV4Config()
        self.planner = QuestionPlannerAgent(self.config)
        self.worker = SQLResearchWorkerAgent(self.config)
        self.synthesizer = ReportSynthesizerAgent(self.config)
        self.narrative_synthesizer = NarrativeReportSynthesizerAgent(self.config)

    def run(self, db_session, request: ResearchV4Request) -> dict:
        started = time.perf_counter()
        correlation_id = str(uuid.uuid4())

        schema_catalog = load_schema_catalog(db_session)
        plan = self.planner.plan(request, today_iso=date.today().isoformat(), schema_catalog=schema_catalog)
        plan = self.planner.apply_capability_guardrails(plan, schema_catalog=schema_catalog)
        subquestions = [sq.model_dump() for sq in plan.subquestions]

        events: list[RunTraceEvent] = [
            RunTraceEvent(event_type="run_started", payload={"correlation_id": correlation_id}),
            RunTraceEvent(event_type="planner_completed", payload={"subquestion_count": len(subquestions)}),
        ]

        SessionLocal = sessionmaker(bind=db_session.get_bind())
        outcomes_by_id: dict[str, WorkerOutcome] = {}
        with ThreadPoolExecutor(max_workers=self.config.max_parallel_subquestions) as pool:
            future_map = {
                pool.submit(
                    self.worker.run_subquestion,
                    subquestion=subq,
                    schema_catalog=schema_catalog,
                    required_filters=request.user_filters or {},
                    session_factory=SessionLocal,
                ): subq["subquestion_id"]
                for subq in subquestions
            }

            for future in as_completed(future_map):
                subq_id = future_map[future]
                try:
                    outcome = future.result(timeout=self.config.query_budget_per_subquestion_s + 5)
                    outcomes_by_id[subq_id] = outcome
                    events.extend(
                        RunTraceEvent(event_type=event["event_type"], payload=event)
                        for event in outcome.events
                    )
                except Exception as exc:
                    logger.exception("[research-v4] subquestion failed: %s", subq_id)
                    outcomes_by_id[subq_id] = self._build_failed_outcome(
                        subquestion_id=subq_id,
                        subquestion_lookup={item["subquestion_id"]: item for item in subquestions},
                        reason=str(exc),
                    )
                    events.append(
                        RunTraceEvent(
                            event_type="subquestion_failed",
                            payload={"subquestion_id": subq_id, "error": str(exc)},
                        )
                    )

                if (time.perf_counter() - started) > self.config.global_run_budget_s:
                    events.append(RunTraceEvent(event_type="global_budget_exceeded", payload={}))
                    break

        for subq in subquestions:
            subq_id = subq["subquestion_id"]
            if subq_id in outcomes_by_id:
                continue
            timeout_outcome = self._build_timeout_outcome(
                subquestion=subq,
                reason="Global run budget exceeded before branch completed.",
            )
            outcomes_by_id[subq_id] = timeout_outcome
            events.append(
                RunTraceEvent(
                    event_type="subquestion_timeout",
                    payload={"subquestion_id": subq_id, "reason": "global_budget_exceeded"},
                )
            )

        ordered_outcomes = [outcomes_by_id[item["subquestion_id"]] for item in subquestions]
        subresults = [item.subresult for item in ordered_outcomes]
        verified = [item for item in subresults if item.verifier_approved]
        unresolved = [item for item in subresults if not item.verifier_approved]

        grounding = build_grounding_bundle(db_session, outcomes=ordered_outcomes)
        events.append(
            RunTraceEvent(
                event_type="grounding_completed",
                payload={
                    "citation_count": len(grounding.citations),
                    "quote_count": len(grounding.quotes),
                },
            )
        )

        use_narrative = self.config.narrative_reports_enabled and request.report_style == "narrative"
        if use_narrative:
            synthesized = self.narrative_synthesizer.synthesize(
                query=request.query,
                report_mode=request.report_mode,
                verified_subresults=[item.model_dump() for item in verified],
                unresolved_subresults=[item.model_dump() for item in unresolved],
                citations=grounding.citations,
                quotes=grounding.quotes,
                claim_support=grounding.claim_support,
            )
        else:
            synthesized = self.synthesizer.synthesize(
                query=request.query,
                report_mode=request.report_mode,
                verified_subresults=[item.model_dump() for item in verified],
                unresolved_subresults=[item.model_dump() for item in unresolved],
            )
            synthesized.public_report_markdown = synthesized.report_markdown
            synthesized.appendix_markdown = self._build_technical_appendix(subresults)
            synthesized.citations = grounding.citations
            synthesized.quotes = grounding.quotes
            synthesized.claim_support = grounding.claim_support

        overall_confidence = 0.0
        if subresults:
            overall_confidence = round(
                sum(item.confidence for item in subresults) / len(subresults),
                4,
            )

        trace_summary = {
            "intent": plan.intent,
            "subquestion_count": len(subresults),
            "verified_count": len(verified),
            "unresolved_count": len(unresolved),
            "event_count": len(events),
            "sql_attempt_count": sum(len(item.attempts) for item in ordered_outcomes),
            "followup_count": sum(len(item.followups) for item in ordered_outcomes),
        }

        response = ResearchV4Response(
            correlation_id=correlation_id,
            report_markdown=synthesized.public_report_markdown,
            report_markdown_public=synthesized.public_report_markdown,
            report_appendix_markdown=synthesized.appendix_markdown,
            subquestion_results=subresults,
            overall_confidence=overall_confidence,
            limitations=synthesized.limitations,
            trace_summary=trace_summary,
            citations=synthesized.citations,
            quotes=synthesized.quotes,
            claim_support=synthesized.claim_support,
        )

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        events.append(RunTraceEvent(event_type="run_completed", payload={"latency_ms": elapsed_ms}))

        return {
            "response": response,
            "plan": plan,
            "outcomes": ordered_outcomes,
            "events": events,
            "latency_ms": elapsed_ms,
        }

    @staticmethod
    def _build_technical_appendix(subresults: list[SubQuestionResult]) -> str:
        lines = [
            "## Methods and Verification Notes",
            "- Technical report mode selected.",
            "",
            "## Confidence Summary",
        ]
        for item in subresults:
            lines.append(f"- {item.subquestion_id}: {item.confidence:.4f} ({item.status})")
        lines.extend(
            [
                "",
                "## Query Trace IDs",
                *[
                    f"- {item.subquestion_id}: {', '.join(item.attempt_ids) if item.attempt_ids else 'no attempts'}"
                    for item in subresults
                ],
            ]
        )
        return "\n".join(lines)

    @staticmethod
    def _build_failed_outcome(
        *,
        subquestion_id: str,
        subquestion_lookup: dict[str, dict],
        reason: str,
    ) -> WorkerOutcome:
        subq = subquestion_lookup.get(subquestion_id, {})
        subresult = SubQuestionResult(
            subquestion_id=subquestion_id,
            hypothesis=subq.get("hypothesis", "Subquestion failed before execution."),
            question=subq.get("question", "Subquestion failed before execution."),
            status="failed",
            confidence=0.0,
            verifier_approved=False,
            verifier_rationale=f"Subquestion execution failed: {reason}",
            evidence_summary="No valid evidence generated due to branch failure.",
            key_points=[],
            attempt_ids=[],
            limitations=[f"Subquestion execution failed: {reason}"],
        )
        return WorkerOutcome(
            subresult=subresult,
            attempts=[],
            followups=[],
            events=[],
            verifier=VerifierResult(
                approved=False,
                confidence=0.0,
                rubric={"relevance": 0.0, "completeness": 0.0, "data_quality": 0.0, "consistency": 0.0},
                rationale=subresult.verifier_rationale,
                missing_evidence=[],
            ),
        )

    @staticmethod
    def _build_timeout_outcome(*, subquestion: dict, reason: str) -> WorkerOutcome:
        subresult = SubQuestionResult(
            subquestion_id=subquestion["subquestion_id"],
            hypothesis=subquestion["hypothesis"],
            question=subquestion["question"],
            status="timeout",
            confidence=0.0,
            verifier_approved=False,
            verifier_rationale=reason,
            evidence_summary="No valid evidence generated due to global timeout.",
            key_points=[],
            attempt_ids=[],
            limitations=[reason],
        )
        return WorkerOutcome(
            subresult=subresult,
            attempts=[],
            followups=[],
            events=[],
            verifier=VerifierResult(
                approved=False,
                confidence=0.0,
                rubric={"relevance": 0.0, "completeness": 0.0, "data_quality": 0.0, "consistency": 0.0},
                rationale=reason,
                missing_evidence=[],
            ),
        )
