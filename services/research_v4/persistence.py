"""Persistence helpers for Research Agent v4 traces."""
from __future__ import annotations

import uuid

from .json_utils import to_json_safe


class ResearchV4Persistence:
    def __init__(self, db_module):
        self.db = db_module

    def persist_run(
        self,
        *,
        models,
        correlation_id: str,
        query_text: str,
        request_payload: dict,
        report_mode: str,
        status: str,
        overall_confidence: float,
        report_markdown: str,
        report_markdown_public: str,
        report_appendix_markdown: str,
        citations_payload: list[dict],
        quotes_payload: list[dict],
        claim_support_payload: list[dict],
        limitations: list[str],
        latency_ms: int,
        error_message: str | None,
    ):
        row = models.ResearchAgentV4Run(
            correlation_id=uuid.UUID(correlation_id),
            query_text=query_text,
            request_payload=to_json_safe(request_payload),
            report_mode=report_mode,
            status=status,
            overall_confidence=overall_confidence,
            report_markdown=report_markdown,
            report_markdown_public=report_markdown_public,
            report_appendix_markdown=report_appendix_markdown,
            citations_payload=to_json_safe(citations_payload),
            quotes_payload=to_json_safe(quotes_payload),
            claim_support_payload=to_json_safe(claim_support_payload),
            limitations=to_json_safe(limitations),
            latency_ms=latency_ms,
            error_message=error_message,
        )
        self.db.session.add(row)
        self.db.session.flush()
        return row

    def persist_subquestion(self, *, models, run_id: int, subquestion: dict):
        row = models.ResearchAgentV4SubQuestion(
            run_id=run_id,
            subquestion_id=subquestion["subquestion_id"],
            hypothesis=subquestion["hypothesis"],
            question=subquestion["question"],
            priority=subquestion.get("priority", 3),
            intended_signal=subquestion.get("intended_signal"),
            expected_metric_types=to_json_safe(subquestion.get("expected_metric_types", [])),
            initial_confidence_target=subquestion.get("initial_confidence_target", 0.72),
            status=subquestion.get("status", "unresolved"),
            verifier_approved=subquestion.get("verifier_approved", False),
            verifier_confidence=subquestion.get("confidence", 0.0),
            verifier_rationale=subquestion.get("verifier_rationale"),
            evidence_summary=subquestion.get("evidence_summary"),
            key_points=to_json_safe(subquestion.get("key_points", [])),
            limitations=to_json_safe(subquestion.get("limitations", [])),
            trace_payload=to_json_safe(subquestion.get("trace_payload", {})),
        )
        self.db.session.add(row)
        self.db.session.flush()
        return row

    def persist_sql_attempt(self, *, models, run_id: int, subquestion_row_id: int, payload: dict):
        row = models.ResearchAgentV4SQLAttempt(
            run_id=run_id,
            subquestion_row_id=subquestion_row_id,
            subquestion_id=payload.get("subquestion_id"),
            attempt_id=payload.get("attempt_id"),
            round_index=payload.get("round_index", 1),
            attempt_index=payload.get("attempt_index", 1),
            generated_sql=payload.get("generated_sql"),
            normalized_sql=payload.get("normalized_sql"),
            sql_params=to_json_safe(payload.get("sql_params", {})),
            approved_by_sql_checker=payload.get("approved_by_sql_checker", False),
            sql_checker_reasons=to_json_safe(payload.get("sql_checker_reasons", [])),
            inferred_tables=to_json_safe(payload.get("inferred_tables", [])),
            duration_ms=payload.get("duration_ms"),
            row_count=payload.get("row_count", 0),
            sample_rows=to_json_safe(payload.get("sample_rows", [])),
            error=payload.get("error"),
        )
        self.db.session.add(row)

    def persist_followup(self, *, models, run_id: int, subquestion_row_id: int, payload: dict):
        row = models.ResearchAgentV4Followup(
            run_id=run_id,
            subquestion_row_id=subquestion_row_id,
            subquestion_id=payload.get("subquestion_id"),
            round_index=payload.get("round_index", 1),
            question=payload.get("question"),
            rationale=payload.get("rationale"),
            answer_summary=payload.get("answer_summary"),
            linked_attempt_ids=to_json_safe(payload.get("linked_attempt_ids", [])),
        )
        self.db.session.add(row)

    def persist_event(self, *, models, run_id: int, subquestion_id: str | None, event_type: str, payload: dict):
        row = models.ResearchAgentV4Event(
            run_id=run_id,
            subquestion_id=subquestion_id,
            event_type=event_type,
            payload=to_json_safe(payload),
        )
        self.db.session.add(row)
