"""Deterministic corpus researcher for v5."""
from __future__ import annotations

import os
import re
import time
import uuid
from dataclasses import dataclass
from typing import Any

from sqlalchemy import bindparam, text

from utils.report_visibility import LIFECYCLE_ACTIVE

from .config import ResearchV5Config
from .types import AttemptEvidenceItem, MatchedReportItem, QuestionAttemptResult, QuestionResult

_STOPWORDS = {
    "the", "and", "for", "that", "with", "from", "this", "what", "which", "into", "about", "using",
    "where", "when", "have", "has", "were", "been", "over", "across", "your", "their", "than", "then",
    "audit", "audits", "report", "reports", "medicaid",
}


@dataclass
class WorkerOutcome:
    question_result: QuestionResult
    attempts: list[QuestionAttemptResult]
    events: list[dict[str, Any]]
    budget_stopped: bool = False


class DeterministicResearchWorker:
    def __init__(self, config: ResearchV5Config):
        self.config = config

    def run_question(
        self,
        *,
        question: dict[str, Any],
        request_query: str,
        required_filters: dict[str, Any],
        session_factory,
        budget_manager,
    ) -> WorkerOutcome:
        attempts: list[QuestionAttemptResult] = []
        events: list[dict[str, Any]] = []
        best_attempt: QuestionAttemptResult | None = None
        budget_stopped = False

        max_attempts = self.config.max_retries_per_researcher + 1
        for attempt_index in range(1, max_attempts + 1):
            if not budget_manager.try_reserve("research_attempt", self.config.estimate_research_attempt_usd):
                budget_stopped = True
                events.append(
                    {
                        "event_type": "budget_stopped",
                        "question_id": question["question_id"],
                        "attempt_index": attempt_index,
                    }
                )
                break

            query_variant = self._build_query_variant(
                request_query=request_query,
                question_text=question["question"],
                attempt_index=attempt_index,
                required_filters=required_filters,
            )

            started = time.perf_counter()
            error: str | None = None
            matched_reports: list[MatchedReportItem] = []
            evidence_items: list[AttemptEvidenceItem] = []
            relevance_score = 0.0
            try:
                with session_factory() as worker_session:
                    matched_reports, evidence_items = self._search_corpus(
                        worker_session,
                        query_variant=query_variant,
                        required_filters=required_filters,
                    )
                relevance_score = round(max((item.relevance_score for item in matched_reports), default=0.0), 2)
            except Exception as exc:
                error = str(exc)

            attempt = QuestionAttemptResult(
                attempt_id=f"QA-{uuid.uuid4()}",
                question_id=question["question_id"],
                attempt_index=attempt_index,
                query_variant=query_variant,
                relevance_score=relevance_score,
                row_count=len(evidence_items),
                matched_reports=matched_reports,
                evidence_items=evidence_items,
                duration_ms=int((time.perf_counter() - started) * 1000),
                error=error,
            )
            attempts.append(attempt)
            events.append(
                {
                    "event_type": "attempt_completed",
                    "question_id": question["question_id"],
                    "attempt_id": attempt.attempt_id,
                    "attempt_index": attempt_index,
                    "relevance_score": attempt.relevance_score,
                    "match_count": len(attempt.matched_reports),
                    "error": error,
                }
            )

            if best_attempt is None or attempt.relevance_score > best_attempt.relevance_score:
                best_attempt = attempt

            if attempt.relevance_score > self.config.adequate_threshold:
                break

        if best_attempt is None:
            status = "timeout" if budget_stopped else "failed"
            question_result = QuestionResult(
                question_id=question["question_id"],
                hypothesis=question["hypothesis"],
                question=question["question"],
                status=status,
                best_relevance_score=0.0,
                observations=["No evidence retrieval attempts completed."],
                matched_reports=[],
                attempt_ids=[],
                limitations=["Research attempts did not complete."],
            )
            return WorkerOutcome(question_result=question_result, attempts=attempts, events=events, budget_stopped=budget_stopped)

        best_score = best_attempt.relevance_score
        if best_score > self.config.adequate_threshold:
            status = "adequate_answered"
        elif best_score > self.config.sparse_threshold:
            status = "sparse_answered"
        else:
            status = "no_evidence"

        limitations: list[str] = []
        if budget_stopped:
            limitations.append("Budget cap reached before all retries were attempted.")
        if best_score <= self.config.sparse_threshold:
            limitations.append("Evidence relevance stayed below sparse threshold.")

        observations = self._build_observations(
            question_id=question["question_id"],
            matched_reports=best_attempt.matched_reports,
            best_score=best_score,
        )

        question_result = QuestionResult(
            question_id=question["question_id"],
            hypothesis=question["hypothesis"],
            question=question["question"],
            status=status,
            best_relevance_score=best_score,
            observations=observations,
            matched_reports=best_attempt.matched_reports,
            attempt_ids=[item.attempt_id for item in attempts],
            limitations=limitations,
        )
        return WorkerOutcome(question_result=question_result, attempts=attempts, events=events, budget_stopped=budget_stopped)

    def _build_query_variant(
        self,
        *,
        request_query: str,
        question_text: str,
        attempt_index: int,
        required_filters: dict[str, Any],
    ) -> str:
        suffixes = {
            1: "",
            2: " findings recommendations compliance oversight",
            3: " payment integrity eligibility administration",
            4: " access quality timeliness fraud",
        }
        base = f"{request_query.strip()} {question_text.strip()}".strip()
        variant = f"{base}{suffixes.get(attempt_index, '')}".strip()

        state = (required_filters or {}).get("state")
        if state:
            variant += f" state {state}"
        year = (required_filters or {}).get("publication_year")
        if year:
            variant += f" year {year}"

        return " ".join(variant.split())[:450]

    def _tokenize(self, value: str) -> list[str]:
        tokens = [token.lower() for token in re.findall(r"[A-Za-z0-9]{3,}", value or "")]
        out: list[str] = []
        for token in tokens:
            if token in _STOPWORDS:
                continue
            if token not in out:
                out.append(token)
            if len(out) >= 10:
                break
        return out

    def _search_corpus(
        self,
        db_session,
        *,
        query_variant: str,
        required_filters: dict[str, Any],
    ) -> tuple[list[MatchedReportItem], list[AttemptEvidenceItem]]:
        tokens = self._tokenize(query_variant)
        if not tokens:
            tokens = [token.lower() for token in re.findall(r"[A-Za-z0-9]{3,}", query_variant or "")[:3]]

        reports = self._lexical_report_candidates(db_session, tokens=tokens, required_filters=required_filters)
        report_map: dict[int, dict[str, Any]] = {int(row["id"]): dict(row) for row in reports}

        semantic_chunks: list[dict[str, Any]] = []
        if os.environ.get("OPENAI_API_KEY"):
            try:
                semantic_chunks = self._semantic_chunk_candidates(
                    db_session,
                    query_variant=query_variant,
                    required_filters=required_filters,
                )
            except Exception:
                semantic_chunks = []

        findings = self._matching_findings(db_session, report_ids=list(report_map.keys()), tokens=tokens)
        recommendations = self._matching_recommendations(db_session, report_ids=list(report_map.keys()), tokens=tokens)

        semantic_by_report: dict[int, dict[str, Any]] = {}
        for item in semantic_chunks:
            rid = int(item["report_id"])
            if rid not in semantic_by_report or float(item["similarity"] or 0.0) > float(semantic_by_report[rid]["similarity"] or 0.0):
                semantic_by_report[rid] = item
            if rid not in report_map:
                report_map[rid] = {
                    "id": rid,
                    "report_title": item.get("report_title") or f"Report {rid}",
                    "state": item.get("state"),
                    "publication_date": item.get("publication_date"),
                    "publication_year": item.get("publication_year"),
                    "publication_month": item.get("publication_month"),
                    "audit_organization": item.get("audit_organization"),
                    "original_report_source_url": item.get("original_report_source_url"),
                    "llm_insight": "",
                    "audit_scope": "",
                    "potential_objective_summary": "",
                }

        matched_reports: list[MatchedReportItem] = []
        evidence_items: list[AttemptEvidenceItem] = []

        for rid, row in report_map.items():
            blob = " ".join(
                [
                    str(row.get("report_title") or ""),
                    str(row.get("llm_insight") or ""),
                    str(row.get("audit_scope") or ""),
                    str(row.get("potential_objective_summary") or ""),
                ]
            ).lower()
            matched_token_count = sum(1 for token in tokens if token in blob)
            token_ratio = (matched_token_count / max(len(tokens), 1))
            lexical_score = min(55.0, token_ratio * 55.0)

            finding_info = findings.get(rid, {})
            recommendation_info = recommendations.get(rid, {})
            finding_bonus = min(20.0, float(finding_info.get("count", 0)) * 4.0)
            recommendation_bonus = min(10.0, float(recommendation_info.get("count", 0)) * 3.0)
            semantic_bonus = min(35.0, float(semantic_by_report.get(rid, {}).get("similarity", 0.0)) * 35.0)

            relevance_score = round(min(100.0, lexical_score + finding_bonus + recommendation_bonus + semantic_bonus), 2)

            publication_date = None
            if row.get("publication_date") is not None:
                publication_date = str(row.get("publication_date"))
            elif row.get("publication_year"):
                month = row.get("publication_month") or 1
                publication_date = f"{int(row['publication_year']):04d}-{int(month):02d}-01"

            matched_reports.append(
                MatchedReportItem(
                    report_id=int(rid),
                    title=row.get("report_title") or f"Report {rid}",
                    state=row.get("state"),
                    publication_date=publication_date,
                    relevance_score=relevance_score,
                    audit_organization=row.get("audit_organization"),
                    original_report_source_url=row.get("original_report_source_url"),
                )
            )

            snippet = ""
            source_type = "report"
            chunk_item = semantic_by_report.get(rid)
            if chunk_item and (chunk_item.get("text") or "").strip():
                snippet = self._clamp_text(str(chunk_item.get("text")), 240)
                source_type = "chunk"
                evidence_items.append(
                    AttemptEvidenceItem(
                        report_id=int(rid),
                        chunk_id=chunk_item.get("chunk_id"),
                        snippet=snippet,
                        source_type="chunk",
                    )
                )
            elif finding_info.get("sample_text"):
                snippet = self._clamp_text(str(finding_info.get("sample_text")), 240)
                source_type = "finding"
                evidence_items.append(
                    AttemptEvidenceItem(
                        report_id=int(rid),
                        finding_id=finding_info.get("sample_id"),
                        snippet=snippet,
                        source_type="finding",
                    )
                )
            elif recommendation_info.get("sample_text"):
                snippet = self._clamp_text(str(recommendation_info.get("sample_text")), 240)
                source_type = "recommendation"
                evidence_items.append(
                    AttemptEvidenceItem(
                        report_id=int(rid),
                        recommendation_id=recommendation_info.get("sample_id"),
                        snippet=snippet,
                        source_type="recommendation",
                    )
                )
            else:
                snippet = self._clamp_text(str(row.get("llm_insight") or row.get("report_title") or ""), 240)
                if snippet:
                    evidence_items.append(
                        AttemptEvidenceItem(
                            report_id=int(rid),
                            snippet=snippet,
                            source_type=source_type,
                        )
                    )

        matched_reports.sort(key=lambda item: item.relevance_score, reverse=True)
        matched_reports = matched_reports[: self.config.max_reports_per_attempt]

        allowed_ids = {item.report_id for item in matched_reports}
        evidence_items = [item for item in evidence_items if item.report_id in allowed_ids][: self.config.max_reports_per_attempt]

        return matched_reports, evidence_items

    def _lexical_report_candidates(self, db_session, *, tokens: list[str], required_filters: dict[str, Any]) -> list[dict[str, Any]]:
        if not tokens:
            return []

        where_parts = [
            "r.hidden = false",
            "r.lifecycle_status = :lifecycle_active",
        ]
        params: dict[str, Any] = {"lifecycle_active": LIFECYCLE_ACTIVE}

        # Token matching across high-value text fields.
        token_clauses: list[str] = []
        for idx, token in enumerate(tokens):
            param_name = f"tok_{idx}"
            params[param_name] = f"%{token}%"
            token_clauses.append(
                "(" +
                " OR ".join(
                    [
                        f"LOWER(COALESCE(r.report_title, '')) LIKE :{param_name}",
                        f"LOWER(COALESCE(r.llm_insight, '')) LIKE :{param_name}",
                        f"LOWER(COALESCE(r.audit_scope, '')) LIKE :{param_name}",
                        f"LOWER(COALESCE(r.potential_objective_summary, '')) LIKE :{param_name}",
                    ]
                ) +
                ")"
            )
        where_parts.append("(" + " OR ".join(token_clauses) + ")")

        state_filter = (required_filters or {}).get("state")
        if state_filter:
            params["state_filter"] = str(state_filter).upper()
            where_parts.append("UPPER(COALESCE(r.state, '')) = :state_filter")

        year_filter = (required_filters or {}).get("publication_year")
        if year_filter:
            params["year_filter"] = int(year_filter)
            where_parts.append("r.publication_year = :year_filter")

        sql = f"""
            SELECT
                r.id,
                r.report_title,
                r.audit_organization,
                r.state,
                r.publication_date,
                r.publication_year,
                r.publication_month,
                r.original_report_source_url,
                r.llm_insight,
                r.audit_scope,
                r.potential_objective_summary
            FROM reports r
            WHERE {' AND '.join(where_parts)}
            ORDER BY r.publication_date DESC NULLS LAST, r.publication_year DESC NULLS LAST, r.id DESC
            LIMIT 40
        """
        return [dict(row) for row in db_session.execute(text(sql), params).mappings().all()]

    def _matching_findings(self, db_session, *, report_ids: list[int], tokens: list[str]) -> dict[int, dict[str, Any]]:
        if not report_ids or not tokens:
            return {}

        where_token_parts: list[str] = []
        params: dict[str, Any] = {}
        for idx, token in enumerate(tokens):
            pname = f"tok_{idx}"
            params[pname] = f"%{token}%"
            where_token_parts.append(f"LOWER(COALESCE(f.finding_text, '')) LIKE :{pname}")

        stmt = text(
            f"""
            SELECT
                f.report_id,
                COUNT(*) AS match_count,
                MIN(f.id) AS sample_id,
                MIN(f.finding_text) AS sample_text
            FROM findings f
            WHERE f.report_id IN :report_ids
              AND ({' OR '.join(where_token_parts)})
            GROUP BY f.report_id
            """
        ).bindparams(bindparam("report_ids", expanding=True))
        params["report_ids"] = report_ids

        rows = db_session.execute(stmt, params).mappings().all()
        return {
            int(row["report_id"]): {
                "count": int(row["match_count"] or 0),
                "sample_id": row.get("sample_id"),
                "sample_text": row.get("sample_text") or "",
            }
            for row in rows
        }

    def _matching_recommendations(self, db_session, *, report_ids: list[int], tokens: list[str]) -> dict[int, dict[str, Any]]:
        if not report_ids or not tokens:
            return {}

        where_token_parts: list[str] = []
        params: dict[str, Any] = {}
        for idx, token in enumerate(tokens):
            pname = f"tok_{idx}"
            params[pname] = f"%{token}%"
            where_token_parts.append(f"LOWER(COALESCE(rec.recommendation_text, '')) LIKE :{pname}")

        stmt = text(
            f"""
            SELECT
                rec.report_id,
                COUNT(*) AS match_count,
                MIN(rec.id) AS sample_id,
                MIN(rec.recommendation_text) AS sample_text
            FROM recommendations rec
            WHERE rec.report_id IN :report_ids
              AND ({' OR '.join(where_token_parts)})
            GROUP BY rec.report_id
            """
        ).bindparams(bindparam("report_ids", expanding=True))
        params["report_ids"] = report_ids

        rows = db_session.execute(stmt, params).mappings().all()
        return {
            int(row["report_id"]): {
                "count": int(row["match_count"] or 0),
                "sample_id": row.get("sample_id"),
                "sample_text": row.get("sample_text") or "",
            }
            for row in rows
        }

    def _semantic_chunk_candidates(self, db_session, *, query_variant: str, required_filters: dict[str, Any]) -> list[dict[str, Any]]:
        from ingest.embedder import get_embedding

        query_embedding = get_embedding(query_variant)
        query_vec_str = "[" + ",".join(str(x) for x in query_embedding) + "]"

        where_parts = [
            "r.hidden = false",
            "r.lifecycle_status = :lifecycle_active",
            "c.embedding IS NOT NULL",
        ]
        params: dict[str, Any] = {
            "query_vec": query_vec_str,
            "lifecycle_active": LIFECYCLE_ACTIVE,
            "limit": 30,
        }

        state_filter = (required_filters or {}).get("state")
        if state_filter:
            params["state_filter"] = str(state_filter).upper()
            where_parts.append("UPPER(COALESCE(r.state, '')) = :state_filter")

        year_filter = (required_filters or {}).get("publication_year")
        if year_filter:
            params["year_filter"] = int(year_filter)
            where_parts.append("r.publication_year = :year_filter")

        sql = f"""
            SELECT
                r.id AS report_id,
                r.report_title,
                r.audit_organization,
                r.state,
                r.publication_date,
                r.publication_year,
                r.publication_month,
                r.original_report_source_url,
                c.chunk_id,
                c.text,
                1 - (c.embedding <=> CAST(:query_vec AS vector)) AS similarity
            FROM chunks c
            JOIN reports r ON c.report_pk = r.id
            WHERE {' AND '.join(where_parts)}
            ORDER BY c.embedding <=> CAST(:query_vec AS vector)
            LIMIT :limit
        """

        return [dict(row) for row in db_session.execute(text(sql), params).mappings().all()]

    @staticmethod
    def _build_observations(*, question_id: str, matched_reports: list[MatchedReportItem], best_score: float) -> list[str]:
        if not matched_reports:
            return ["No report matched above sparse relevance threshold in this question branch."]

        top = matched_reports[0]
        observations = [
            (
                f"{question_id}: Top match is '{top.title}'"
                f" (report_id={top.report_id}) with relevance score {top.relevance_score:.1f}."
            ),
            f"{question_id}: {len(matched_reports)} report(s) were matched in this branch.",
        ]

        if best_score <= 55:
            observations.append(f"{question_id}: Evidence remains limited; results are treated as sparse observations.")

        if question_id == "Q2":
            states = sorted({item.state for item in matched_reports if item.state})
            years = sorted(
                {
                    item.publication_date[:4]
                    for item in matched_reports
                    if item.publication_date and len(item.publication_date) >= 4
                }
            )
            if states:
                observations.append(f"Q2: Coverage spans states: {', '.join(states[:6])}.")
            if years:
                observations.append(f"Q2: Coverage spans publication years: {', '.join(years[:6])}.")

        return observations[:4]

    @staticmethod
    def _clamp_text(value: str, max_len: int) -> str:
        text_value = " ".join((value or "").split())
        if len(text_value) <= max_len:
            return text_value
        return text_value[: max_len - 3].rstrip() + "..."
