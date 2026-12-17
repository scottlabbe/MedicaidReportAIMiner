"""Convert raw query rows into deduplicated, writer-ready evidence."""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

from .types import (
    Citation,
    EvidenceBundle,
    EvidenceItem,
    QueryExecution,
    ResearchIntent,
    ThemeSummary,
)


_THEMES: tuple[tuple[str, str, tuple[str, ...], str], ...] = (
    (
        "payments-capitation",
        "Payments and capitation",
        ("capitat", "payment", "overpayment", "rate setting", "medical loss ratio", "mlr"),
        "Oversight reports identified payment and capitation control weaknesses associated with financial exposure and corrective action.",
    ),
    (
        "eligibility-enrollment",
        "Eligibility and enrollment controls",
        ("eligib", "enroll", "deceased", "incarcer", "residen", "disenroll"),
        "Oversight reports identified eligibility and enrollment controls that allowed avoidable or improper managed-care activity.",
    ),
    (
        "provider-network",
        "Provider networks and access",
        ("network adequacy", "provider network", "provider enrollment", "access to care", "directory"),
        "Oversight reports found weaknesses in provider-network oversight, enrollment, or access monitoring.",
    ),
    (
        "data-reporting",
        "Data quality and reporting",
        ("data", "reporting", "encounter", "coding", "billing code", "t-msis", "record"),
        "Incomplete or unreliable data reduced agencies' ability to monitor services, payments, and outcomes.",
    ),
    (
        "contracts-oversight",
        "Contract management and oversight",
        ("contract", "oversight", "monitor", "internal control", "governance", "guidance"),
        "Contract-management and oversight weaknesses limited effective monitoring of managed-care performance.",
    ),
    (
        "program-integrity",
        "Program integrity and recovery",
        ("fraud", "program integrity", "recovery audit", "rac", "recover", "improper"),
        "Program-integrity reviews emphasized stronger detection, recovery, and audit mechanisms.",
    ),
    (
        "prior-authorization",
        "Prior authorization and denials",
        ("prior author", "denial", "denied", "utilization management"),
        "Oversight reports identified weaknesses in prior-authorization or denial controls.",
    ),
    (
        "pharmacy-pbm",
        "Pharmacy and PBM oversight",
        ("pharmacy", "drug", "pbm", "pharmacy benefit"),
        "Pharmacy and PBM evidence pointed to oversight, payment, or compliance concerns.",
    ),
    (
        "quality-outcomes",
        "Quality and outcomes",
        ("quality", "outcome", "hedis", "performance measure"),
        "Quality and outcome monitoring appeared as an area for stronger measurement and accountability.",
    ),
)


def reduce_evidence(intent: ResearchIntent, executions: list[QueryExecution]) -> EvidenceBundle:
    by_family = {item.family: item for item in executions}
    report_exec = by_family.get("reports")
    diagnostics = {
        "queries": [
            {
                "query_id": item.query_id,
                "family": item.family,
                "ok": item.ok,
                "row_count": item.row_count,
                "duration_ms": item.duration_ms,
                "error": item.error,
            }
            for item in executions
        ]
    }
    if report_exec is None or not report_exec.ok:
        return EvidenceBundle(
            intent=intent,
            status="failed",
            scope_note=None,
            diagnostics=diagnostics,
        )
    if not report_exec.rows:
        return EvidenceBundle(
            intent=intent,
            status="insufficient_evidence",
            scope_note=None,
            diagnostics=diagnostics,
        )

    citations = _build_citations(report_exec.rows)
    title_by_id = {item.report_id: item.report_title for item in citations}
    evidence = _build_report_evidence(report_exec.rows)
    detailed_evidence: list[EvidenceItem] = []
    for execution in executions:
        if not execution.ok:
            continue
        if execution.family == "findings":
            detailed_evidence.extend(_finding_evidence(execution.rows, title_by_id))
        elif execution.family == "recommendations":
            detailed_evidence.extend(_recommendation_evidence(execution.rows, title_by_id))
    detailed_evidence = _dedupe_evidence(detailed_evidence)
    evidence.extend(detailed_evidence)
    themes = _build_themes(detailed_evidence, intent)
    themes.extend(_build_dimension_themes(intent, citations, detailed_evidence, themes))

    requested_detail = bool(
        set(intent.requested_dimensions) & {"findings", "recommendations", "severity", "financial"}
    )
    failed_queries = [item for item in executions if not item.ok]
    if themes:
        status = "partial_with_evidence" if failed_queries else "complete"
        scope_note = (
            "One or more requested evidence queries did not complete. The findings use "
            "successfully retrieved evidence only."
            if failed_queries
            else None
        )
    elif requested_detail:
        status = "partial_with_evidence"
        scope_note = (
            "Relevant reports were identified, but no requested finding or recommendation "
            "records were available. The response is limited to report-level coverage."
        )
        themes = [_report_coverage_theme(citations)]
    else:
        status = "complete"
        scope_note = None
        themes = [_report_coverage_theme(citations)]

    return EvidenceBundle(
        intent=intent,
        status=status,
        themes=themes,
        evidence=evidence,
        citations=citations,
        scope_note=scope_note,
        diagnostics=diagnostics,
    )


def _build_citations(rows: list[dict[str, Any]]) -> list[Citation]:
    citations: list[Citation] = []
    seen: set[int] = set()
    for row in rows:
        report_id = _as_int(row.get("report_id"))
        if report_id is None or report_id in seen:
            continue
        seen.add(report_id)
        citations.append(
            Citation(
                report_id=report_id,
                report_title=str(row.get("report_title") or f"Report {report_id}"),
                audit_organization=_optional_text(row.get("audit_organization")),
                state=_optional_text(row.get("state")),
                publication_date=_optional_text(row.get("publication_date")),
                source_url=_optional_text(row.get("original_report_source_url")),
            )
        )
    return citations


def _build_report_evidence(rows: list[dict[str, Any]]) -> list[EvidenceItem]:
    items: list[EvidenceItem] = []
    for row in rows:
        report_id = _as_int(row.get("report_id"))
        if report_id is None:
            continue
        items.append(
            EvidenceItem(
                evidence_id=f"report-{report_id}",
                evidence_type="report",
                report_id=report_id,
                report_title=str(row.get("report_title") or f"Report {report_id}"),
                text=_optional_text(
                    row.get("overall_conclusion")
                    or row.get("llm_insight")
                    or row.get("audit_scope")
                ),
            )
        )
    return items


def _finding_evidence(
    rows: list[dict[str, Any]], title_by_id: dict[int, str]
) -> list[EvidenceItem]:
    items: list[EvidenceItem] = []
    for row in rows:
        report_id = _as_int(row.get("report_id"))
        finding_id = _as_int(row.get("finding_id"))
        text = _optional_text(row.get("finding_text"))
        if report_id is None or finding_id is None or not text:
            continue
        amount = None
        cents = _as_float(row.get("extracted_amount_cents"))
        financial = _as_float(row.get("financial_impact"))
        if cents is not None:
            amount = cents / 100.0
        elif financial is not None:
            amount = financial
        items.append(
            EvidenceItem(
                evidence_id=f"finding-{finding_id}",
                evidence_type="finding",
                report_id=report_id,
                report_title=str(row.get("report_title") or title_by_id.get(report_id) or f"Report {report_id}"),
                text=text,
                severity_score=_as_int(row.get("severity_score")),
                amount_dollars=amount,
                category=_optional_text(row.get("severity_label")),
            )
        )
    return items


def _recommendation_evidence(
    rows: list[dict[str, Any]], title_by_id: dict[int, str]
) -> list[EvidenceItem]:
    items: list[EvidenceItem] = []
    for row in rows:
        report_id = _as_int(row.get("report_id"))
        recommendation_id = _as_int(row.get("recommendation_id"))
        text = _optional_text(row.get("recommendation_text"))
        if report_id is None or recommendation_id is None or not text:
            continue
        category = " / ".join(
            part
            for part in (
                _optional_text(row.get("category")),
                _optional_text(row.get("subcategory")),
            )
            if part
        ) or None
        items.append(
            EvidenceItem(
                evidence_id=f"recommendation-{recommendation_id}",
                evidence_type="recommendation",
                report_id=report_id,
                report_title=str(row.get("report_title") or title_by_id.get(report_id) or f"Report {report_id}"),
                text=text,
                category=category,
            )
        )
    return items


def _dedupe_evidence(items: list[EvidenceItem]) -> list[EvidenceItem]:
    out: list[EvidenceItem] = []
    seen: set[tuple[int, str, str]] = set()
    for item in items:
        normalized = re.sub(r"\W+", " ", item.text or "").strip().lower()
        key = (item.report_id, item.evidence_type, normalized)
        if not normalized or key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out


def _build_themes(
    items: list[EvidenceItem],
    intent: ResearchIntent,
) -> list[ThemeSummary]:
    grouped: dict[str, list[EvidenceItem]] = defaultdict(list)
    metadata: dict[str, tuple[str, str]] = {}
    for item in items:
        theme_id, title, conclusion = _classify_theme(item)
        grouped[theme_id].append(item)
        metadata[theme_id] = (title, conclusion)

    themes: list[ThemeSummary] = []
    for theme_id, theme_items in grouped.items():
        report_ids = sorted({item.report_id for item in theme_items})
        amounts = sorted(
            {round(item.amount_dollars, 2) for item in theme_items if item.amount_dollars is not None},
            reverse=True,
        )[:3]
        confidence = "strong" if len(report_ids) >= 5 else "moderate" if len(report_ids) >= 2 else "limited"
        title, conclusion = metadata[theme_id]
        ranked = sorted(
            theme_items,
            key=lambda item: (
                _evidence_intent_score(item, intent),
                item.severity_score or 0,
                item.amount_dollars or 0,
                len(item.text or ""),
            ),
            reverse=True,
        )
        themes.append(
            ThemeSummary(
                theme_id=theme_id,
                title=title,
                conclusion=conclusion,
                report_ids=report_ids,
                report_count=len(report_ids),
                evidence_count=len(theme_items),
                key_amounts=amounts,
                supporting_evidence_ids=[item.evidence_id for item in ranked[:4]],
                confidence=confidence,
            )
        )
    return sorted(
        themes,
        key=lambda item: (
            _theme_intent_score(item, intent),
            item.report_count,
            item.evidence_count,
            max(item.key_amounts or [0]),
        ),
        reverse=True,
    )


def _evidence_intent_score(item: EvidenceItem, intent: ResearchIntent) -> int:
    searchable = f"{item.report_title} {item.category or ''} {item.text or ''}".lower()
    score = 0
    for term in intent.topic_terms:
        normalized = term.lower()
        if normalized in searchable:
            score += 4 if " " in normalized else 2
        score += sum(1 for token in normalized.split() if token in searchable)
    return score


def _theme_intent_score(theme: ThemeSummary, intent: ResearchIntent) -> int:
    searchable = f"{theme.title} {theme.conclusion}".lower()
    score = 0
    for term in intent.topic_terms:
        normalized = term.lower()
        if normalized in searchable:
            score += 5
        score += sum(1 for token in normalized.split() if token in searchable)
    return score


def _classify_theme(item: EvidenceItem) -> tuple[str, str, str]:
    searchable = f"{item.category or ''} {item.text or ''}".lower()
    best_match: tuple[str, str, str] | None = None
    best_score = 0
    for theme_id, title, keywords, conclusion in _THEMES:
        score = sum(
            2 if " " in keyword else 1
            for keyword in keywords
            if keyword in searchable
        )
        if score > best_score:
            best_match = (theme_id, title, conclusion)
            best_score = score
    if best_match:
        return best_match
    return (
        "other-controls",
        "Other control and compliance issues",
        "Additional audit evidence identified control or compliance issues outside the leading themes.",
    )


def _report_coverage_theme(citations: list[Citation]) -> ThemeSummary:
    report_ids = [item.report_id for item in citations]
    return ThemeSummary(
        theme_id="report-coverage",
        title="Relevant report coverage",
        conclusion="The search identified reports directly related to the requested topic and scope.",
        report_ids=report_ids,
        report_count=len(report_ids),
        evidence_count=len(report_ids),
        supporting_evidence_ids=[f"report-{report_id}" for report_id in report_ids[:4]],
        confidence="strong" if len(report_ids) >= 5 else "moderate" if len(report_ids) >= 2 else "limited",
    )


def _build_dimension_themes(
    intent: ResearchIntent,
    citations: list[Citation],
    evidence: list[EvidenceItem],
    existing_themes: list[ThemeSummary],
) -> list[ThemeSummary]:
    dimensions = set(intent.requested_dimensions)
    themes: list[ThemeSummary] = []
    citation_ids = [item.report_id for item in citations]

    if "geography" in dimensions:
        state_counts: dict[str, int] = defaultdict(int)
        for citation in citations:
            if citation.state:
                state_counts[citation.state] += 1
        if state_counts:
            ranked = sorted(state_counts.items(), key=lambda item: (-item[1], item[0]))
            summary = ", ".join(f"{state} ({count})" for state, count in ranked[:5])
            themes.append(
                ThemeSummary(
                    theme_id="geographic-coverage",
                    title="Geographic coverage",
                    conclusion=f"Relevant report coverage was concentrated in: {summary}.",
                    report_ids=citation_ids,
                    report_count=len(citation_ids),
                    evidence_count=sum(state_counts.values()),
                    confidence="strong" if len(citation_ids) >= 5 else "moderate" if len(citation_ids) >= 2 else "limited",
                )
            )

    if "trend" in dimensions:
        year_counts: dict[int, int] = defaultdict(int)
        for citation in citations:
            match = re.match(r"((?:19|20)\d{2})", citation.publication_date or "")
            if match:
                year_counts[int(match.group(1))] += 1
        if year_counts:
            first_year, last_year = min(year_counts), max(year_counts)
            peak_year, peak_count = max(year_counts.items(), key=lambda item: (item[1], item[0]))
            themes.append(
                ThemeSummary(
                    theme_id="publication-trend",
                    title="Publication trend",
                    conclusion=(
                        f"The relevant reports span {first_year}–{last_year}; "
                        f"{peak_year} had the largest count ({peak_count})."
                    ),
                    report_ids=citation_ids,
                    report_count=len(citation_ids),
                    evidence_count=sum(year_counts.values()),
                    confidence="strong" if len(citation_ids) >= 5 else "moderate" if len(citation_ids) >= 2 else "limited",
                )
            )

    if "severity" in dimensions:
        scored = [item for item in evidence if item.severity_score is not None]
        if scored:
            high = [item for item in scored if (item.severity_score or 0) >= 8]
            average = sum(item.severity_score or 0 for item in scored) / len(scored)
            report_ids = sorted({item.report_id for item in scored})
            themes.append(
                ThemeSummary(
                    theme_id="severity-profile",
                    title="Severity profile",
                    conclusion=(
                        f"{len(high)} of {len(scored)} scored findings were high severity "
                        f"(score 8 or above); the average score was {average:.1f}."
                    ),
                    report_ids=report_ids,
                    report_count=len(report_ids),
                    evidence_count=len(scored),
                    supporting_evidence_ids=[item.evidence_id for item in sorted(
                        scored, key=lambda row: row.severity_score or 0, reverse=True
                    )[:4]],
                    confidence="strong" if len(report_ids) >= 5 else "moderate" if len(report_ids) >= 2 else "limited",
                )
            )

    has_payment_theme = any(theme.theme_id == "payments-capitation" for theme in existing_themes)
    if "financial" in dimensions and not has_payment_theme:
        amounts = [item for item in evidence if item.amount_dollars is not None]
        if amounts:
            report_ids = sorted({item.report_id for item in amounts})
            largest = max(item.amount_dollars or 0 for item in amounts)
            themes.append(
                ThemeSummary(
                    theme_id="financial-impact",
                    title="Documented financial impact",
                    conclusion=(
                        f"{len(amounts)} evidence records contained documented amounts; "
                        f"the largest was {_format_amount(largest)}."
                    ),
                    report_ids=report_ids,
                    report_count=len(report_ids),
                    evidence_count=len(amounts),
                    key_amounts=sorted({item.amount_dollars or 0 for item in amounts}, reverse=True)[:3],
                    supporting_evidence_ids=[item.evidence_id for item in sorted(
                        amounts, key=lambda row: row.amount_dollars or 0, reverse=True
                    )[:4]],
                    confidence="strong" if len(report_ids) >= 5 else "moderate" if len(report_ids) >= 2 else "limited",
                )
            )
    return themes


def _format_amount(value: float) -> str:
    if abs(value) >= 1_000_000_000:
        return f"${value / 1_000_000_000:.1f} billion"
    if abs(value) >= 1_000_000:
        return f"${value / 1_000_000:.1f} million"
    return f"${value:,.0f}"


def _optional_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _as_int(value: Any) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _as_float(value: Any) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None
