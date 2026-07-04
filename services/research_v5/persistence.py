"""Persistence helpers for Research Agent v5 traces."""
from __future__ import annotations

from .json_utils import to_json_safe


class ResearchV5Persistence:
    def __init__(self, db_module):
        self.db = db_module

    def persist_run(
        self,
        *,
        models,
        correlation_id,
        query_text: str,
        request_payload: dict,
        report_mode: str,
        status: str,
        report_band: str,
        report_relevance_score: float,
        overall_confidence: float,
        report_markdown: str,
        report_markdown_public: str,
        report_appendix_markdown: str,
        observations_payload: list[dict] | list[str],
        matched_reports_payload: list[dict],
        citations_payload: list[dict],
        quotes_payload: list[dict],
        claim_support_payload: list[dict],
        report_outline_payload: list[str],
        report_sections_payload: list[dict],
        claim_audit_payload: list[dict],
        grounding_warnings_payload: list[str],
        learning_updates_payload: dict,
        run_memory_paths_payload: dict,
        limitations: list[str],
        budget_limit_usd: float,
        budget_estimated_usd: float,
        budget_stop_reason: str | None,
        memory_root_path: str | None,
        latency_ms: int,
        error_message: str | None,
    ):
        row = models.ResearchAgentV5Run(
            correlation_id=correlation_id,
            query_text=query_text,
            request_payload=to_json_safe(request_payload),
            report_mode=report_mode,
            status=status,
            report_band=report_band,
            report_relevance_score=report_relevance_score,
            overall_confidence=overall_confidence,
            report_markdown=report_markdown,
            report_markdown_public=report_markdown_public,
            report_appendix_markdown=report_appendix_markdown,
            observations_payload=to_json_safe(observations_payload),
            matched_reports_payload=to_json_safe(matched_reports_payload),
            citations_payload=to_json_safe(citations_payload),
            quotes_payload=to_json_safe(quotes_payload),
            claim_support_payload=to_json_safe(claim_support_payload),
            report_outline_payload=to_json_safe(report_outline_payload),
            report_sections_payload=to_json_safe(report_sections_payload),
            claim_audit_payload=to_json_safe(claim_audit_payload),
            grounding_warnings_payload=to_json_safe(grounding_warnings_payload),
            learning_updates_payload=to_json_safe(learning_updates_payload),
            run_memory_paths_payload=to_json_safe(run_memory_paths_payload),
            limitations=to_json_safe(limitations),
            budget_limit_usd=budget_limit_usd,
            budget_estimated_usd=budget_estimated_usd,
            budget_stop_reason=budget_stop_reason,
            memory_root_path=memory_root_path,
            latency_ms=latency_ms,
            error_message=error_message,
        )
        self.db.session.add(row)
        self.db.session.flush()
        return row

    def persist_question(self, *, models, run_id: int, payload: dict):
        row = models.ResearchAgentV5Question(
            run_id=run_id,
            question_id=payload.get("question_id"),
            hypothesis=payload.get("hypothesis"),
            question=payload.get("question"),
            intended_signal=payload.get("intended_signal"),
            status=payload.get("status", "no_evidence"),
            best_relevance_score=payload.get("best_relevance_score", 0.0),
            observations=to_json_safe(payload.get("observations", [])),
            limitations=to_json_safe(payload.get("limitations", [])),
            attempt_ids=to_json_safe(payload.get("attempt_ids", [])),
            matched_reports_payload=to_json_safe(payload.get("matched_reports", [])),
        )
        self.db.session.add(row)
        self.db.session.flush()
        return row

    def persist_section(self, *, models, run_id: int, payload: dict, position: int):
        row = models.ResearchAgentV5Section(
            run_id=run_id,
            section_id=payload.get("section_id"),
            title=payload.get("title") or "",
            summary=payload.get("summary") or "",
            key_points=to_json_safe(payload.get("key_points", [])),
            related_question_ids=to_json_safe(payload.get("related_question_ids", [])),
            citation_ids=to_json_safe(payload.get("citation_ids", [])),
            quote_ids=to_json_safe(payload.get("quote_ids", [])),
            confidence=payload.get("confidence", 0.0),
            position=int(position),
        )
        self.db.session.add(row)
        self.db.session.flush()
        return row

    def persist_claim_audit(
        self,
        *,
        models,
        run_id: int,
        section_row_id: int | None,
        payload: dict,
    ):
        row = models.ResearchAgentV5ClaimAudit(
            run_id=run_id,
            section_row_id=section_row_id,
            claim_id=payload.get("claim_id") or "",
            claim_text=payload.get("claim_text") or "",
            citation_ids=to_json_safe(payload.get("citation_ids", [])),
            quote_ids=to_json_safe(payload.get("quote_ids", [])),
            supported=bool(payload.get("supported", False)),
            support_score=payload.get("support_score", 0.0),
            rationale=payload.get("rationale"),
        )
        self.db.session.add(row)
        self.db.session.flush()
        return row

    def persist_attempt(self, *, models, run_id: int, question_row_id: int, payload: dict):
        row = models.ResearchAgentV5Attempt(
            run_id=run_id,
            question_row_id=question_row_id,
            question_id=payload.get("question_id"),
            attempt_id=payload.get("attempt_id"),
            attempt_index=payload.get("attempt_index", 1),
            query_variant=payload.get("query_variant"),
            relevance_score=payload.get("relevance_score", 0.0),
            matched_reports_payload=to_json_safe(payload.get("matched_reports", [])),
            evidence_payload=to_json_safe(payload.get("evidence_items", [])),
            duration_ms=payload.get("duration_ms"),
            error=payload.get("error"),
        )
        self.db.session.add(row)

    def persist_event(self, *, models, run_id: int, question_id: str | None, event_type: str, payload: dict):
        row = models.ResearchAgentV5Event(
            run_id=run_id,
            question_id=question_id,
            event_type=event_type,
            payload=to_json_safe(payload),
        )
        self.db.session.add(row)

    def persist_learning_update(
        self,
        *,
        models,
        run_id: int,
        update_type: str,
        rule_id: str | None,
        payload: dict,
    ):
        row = models.ResearchAgentV5LearningUpdate(
            run_id=run_id,
            update_type=update_type,
            rule_id=rule_id,
            payload=to_json_safe(payload),
        )
        self.db.session.add(row)
