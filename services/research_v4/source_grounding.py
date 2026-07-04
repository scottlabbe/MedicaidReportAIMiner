"""Build citation and quote payloads from SQL worker outcomes."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sqlalchemy import bindparam, text

from .types import CitationItem, ClaimSupportItem, QuoteItem

REPORT_ID_KEYS = (
    "report_id",
    "report_pk",
    "id",
    "report",
    "reportId",
    "reportID",
)


@dataclass
class GroundingBundle:
    citations: list[CitationItem]
    quotes: list[QuoteItem]
    claim_support: list[ClaimSupportItem]


def _coerce_int(value: Any) -> int | None:
    try:
        if value is None:
            return None
        return int(str(value))
    except Exception:
        return None


def _extract_report_ids(sample_rows: list[dict[str, Any]]) -> list[int]:
    ids: set[int] = set()
    for row in sample_rows:
        if not isinstance(row, dict):
            continue
        for key in REPORT_ID_KEYS:
            if key not in row:
                continue
            parsed = _coerce_int(row.get(key))
            if parsed is not None and parsed > 0:
                ids.add(parsed)
    return sorted(ids)


def _clamp_quote(value: str, max_len: int) -> str:
    text_value = " ".join((value or "").split())
    if len(text_value) <= max_len:
        return text_value
    return text_value[: max_len - 3].rstrip() + "..."


def build_grounding_bundle(
    db_session,
    *,
    outcomes: list[Any],
    max_citations_per_subquestion: int = 5,
    max_quotes_total: int = 8,
    quote_len_max: int = 240,
) -> GroundingBundle:
    citations: list[CitationItem] = []
    quotes: list[QuoteItem] = []
    claim_support: list[ClaimSupportItem] = []

    seen_citations: set[str] = set()
    quote_index = 0

    for outcome in outcomes:
        subq_id = outcome.subresult.subquestion_id
        report_ids: set[int] = set()
        for attempt in outcome.attempts:
            report_ids.update(_extract_report_ids(attempt.sample_rows or []))

        if not report_ids:
            claim_support.append(
                ClaimSupportItem(
                    claim_id=f"claim-{subq_id}-1",
                    subquestion_id=subq_id,
                    claim_text=outcome.subresult.evidence_summary or "Evidence remained sparse for this sub-question.",
                    citation_ids=[],
                    quote_ids=[],
                )
            )
            continue

        report_stmt = text(
            """
            SELECT id, report_title, audit_organization, state,
                   publication_date, publication_year, publication_month, original_report_source_url
            FROM reports
            WHERE id IN :report_ids
            ORDER BY publication_date DESC NULLS LAST, publication_year DESC NULLS LAST, id ASC
            """
        ).bindparams(bindparam("report_ids", expanding=True))
        report_rows = db_session.execute(
            report_stmt,
            {"report_ids": list(report_ids)},
        ).mappings().all()

        citation_ids_for_subq: list[str] = []
        quote_ids_for_subq: list[str] = []
        for row in report_rows[:max_citations_per_subquestion]:
            citation_id = f"c-{subq_id}-{row['id']}"
            if citation_id in seen_citations:
                continue
            seen_citations.add(citation_id)
            publication_date = None
            if row.get("publication_date") is not None:
                publication_date = str(row["publication_date"])

            citations.append(
                CitationItem(
                    citation_id=citation_id,
                    subquestion_id=subq_id,
                    report_id=int(row["id"]),
                    report_title=row.get("report_title") or f"Report {row['id']}",
                    audit_organization=row.get("audit_organization"),
                    state=row.get("state"),
                    publication_date=publication_date,
                    original_report_source_url=row.get("original_report_source_url"),
                )
            )
            citation_ids_for_subq.append(citation_id)

            if quote_index >= max_quotes_total:
                continue

            quote_row = db_session.execute(
                text(
                    """
                    SELECT finding_text AS quote_text, 'finding' AS source_type
                    FROM findings
                    WHERE report_id = :report_id
                    ORDER BY id ASC
                    LIMIT 1
                    """
                ),
                {"report_id": int(row["id"])},
            ).mappings().first()

            if quote_row is None:
                quote_row = db_session.execute(
                    text(
                        """
                        SELECT text AS quote_text, 'chunk' AS source_type
                        FROM chunks
                        WHERE report_pk = :report_id
                        ORDER BY page ASC NULLS LAST, chunk_id ASC
                        LIMIT 1
                        """
                    ),
                    {"report_id": int(row["id"])},
                ).mappings().first()

            if quote_row and (quote_row.get("quote_text") or "").strip():
                quote_index += 1
                quote_id = f"q-{quote_index}"
                quotes.append(
                    QuoteItem(
                        quote_id=quote_id,
                        citation_id=citation_id,
                        subquestion_id=subq_id,
                        text=_clamp_quote(quote_row["quote_text"], quote_len_max),
                        speaker_or_source=row.get("audit_organization"),
                        location_hint=f"report_id={row['id']}, source={quote_row.get('source_type')}",
                    )
                )
                quote_ids_for_subq.append(quote_id)

        claim_text = outcome.subresult.evidence_summary or f"Findings tied to sub-question {subq_id}."
        claim_support.append(
            ClaimSupportItem(
                claim_id=f"claim-{subq_id}-1",
                subquestion_id=subq_id,
                claim_text=claim_text,
                citation_ids=citation_ids_for_subq,
                quote_ids=quote_ids_for_subq,
            )
        )

    return GroundingBundle(citations=citations, quotes=quotes, claim_support=claim_support)
