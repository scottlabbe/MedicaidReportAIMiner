"""Deterministic parsing of research questions into a small typed intent."""
from __future__ import annotations

import re
from datetime import date

from .types import ResearchDimension, ResearchIntent


_STOPWORDS = {
    "about", "across", "all", "analysis", "analyze", "and", "are", "audit", "audits",
    "between", "cite", "common", "compare", "cost", "costs", "dollar",
    "did", "do", "does", "during", "financial", "find", "finding", "findings",
    "for", "from", "have", "highest", "how", "identify", "impact", "into", "involving", "is",
    "medicaid", "most", "observation", "observations", "of", "on", "pattern",
    "patterns", "please",
    "recommendation", "recommendations", "recurring", "report", "reports",
    "research", "severity", "show", "specific", "state", "summarize",
    "summary", "that", "the", "their", "theme", "themes", "these", "through",
    "to", "was", "were", "what", "which", "with", "years",
}

_PHRASES = (
    "managed care",
    "medical loss ratio",
    "network adequacy",
    "prior authorization",
    "provider enrollment",
    "program integrity",
    "questioned costs",
    "improper payments",
    "encounter data",
    "data quality",
    "reporting accuracy",
    "coding errors",
    "incomplete records",
    "capitation payments",
    "pharmacy benefit manager",
)

_STATE_NAMES = {
    "alabama": "AL", "alaska": "AK", "arizona": "AZ", "arkansas": "AR",
    "california": "CA", "colorado": "CO", "connecticut": "CT", "delaware": "DE",
    "florida": "FL", "georgia": "GA", "hawaii": "HI", "idaho": "ID",
    "illinois": "IL", "indiana": "IN", "iowa": "IA", "kansas": "KS",
    "kentucky": "KY", "louisiana": "LA", "maine": "ME", "maryland": "MD",
    "massachusetts": "MA", "michigan": "MI", "minnesota": "MN",
    "mississippi": "MS", "missouri": "MO", "montana": "MT", "nebraska": "NE",
    "nevada": "NV", "new hampshire": "NH", "new jersey": "NJ",
    "new mexico": "NM", "new york": "NY", "north carolina": "NC",
    "north dakota": "ND", "ohio": "OH", "oklahoma": "OK", "oregon": "OR",
    "pennsylvania": "PA", "rhode island": "RI", "south carolina": "SC",
    "south dakota": "SD", "tennessee": "TN", "texas": "TX", "utah": "UT",
    "vermont": "VT", "virginia": "VA", "washington": "WA",
    "west virginia": "WV", "wisconsin": "WI", "wyoming": "WY",
}


def parse_research_intent(question: str) -> ResearchIntent:
    normalized = " ".join((question or "").split())
    lowered = normalized.lower()
    start, end = _extract_date_window(lowered)
    states = _extract_states(lowered)
    dimensions = _extract_dimensions(lowered)
    terms = _extract_topic_terms(lowered)
    topic = terms[0] if len(terms) == 1 else ", ".join(terms[:3])
    return ResearchIntent(
        original_question=normalized,
        topic=topic,
        topic_terms=terms,
        date_start=start,
        date_end=end,
        states=states,
        requested_dimensions=dimensions,
    )


def _extract_date_window(text: str) -> tuple[date | None, date | None]:
    iso_dates: list[date] = []
    for value in re.findall(r"\b(?:19|20)\d{2}-\d{2}-\d{2}\b", text):
        try:
            iso_dates.append(date.fromisoformat(value))
        except ValueError:
            continue
    if len(iso_dates) >= 2:
        return min(iso_dates), max(iso_dates)
    if len(iso_dates) == 1:
        return iso_dates[0], None

    years = [int(value) for value in re.findall(r"\b(?:19|20)\d{2}\b", text)]
    if len(years) >= 2:
        return date(min(years), 1, 1), date(max(years), 12, 31)
    if len(years) == 1:
        return date(years[0], 1, 1), date(years[0], 12, 31)
    return None, None


def _extract_states(text: str) -> list[str]:
    states = {
        code
        for name, code in _STATE_NAMES.items()
        if re.search(rf"\b{re.escape(name)}\b", text)
    }
    states.update(
        match.upper()
        for match in re.findall(r"\bstate\s*[:=]\s*([a-z]{2})\b", text)
    )
    return sorted(states)


def _extract_dimensions(text: str) -> list[ResearchDimension]:
    dimensions: list[ResearchDimension] = ["reports"]

    def add(value: ResearchDimension) -> None:
        if value not in dimensions:
            dimensions.append(value)

    if any(token in text for token in ("finding", "issue", "observation", "weakness")):
        add("findings")
    if any(token in text for token in ("recommend", "corrective action", "remediation")):
        add("recommendations")
    if any(token in text for token in ("severity", "severe", "high risk")):
        add("findings")
        add("severity")
    if any(token in text for token in ("financial", "dollar", "cost", "payment", "overpayment")):
        add("findings")
        add("financial")
    if any(token in text for token in ("state", "geograph", "jurisdiction")):
        add("geography")
    if any(token in text for token in ("trend", "over time", "by year", "year-over-year")):
        add("trend")
    if dimensions == ["reports"] or "summar" in text or "recurring" in text:
        add("findings")
        add("recommendations")
    return dimensions


def _extract_topic_terms(text: str) -> list[str]:
    terms: list[str] = []
    for phrase in _PHRASES:
        if phrase in text:
            terms.append(phrase)
    quoted = [item.strip() for item in re.findall(r'["“]([^"”]{3,80})["”]', text)]
    terms.extend(item for item in quoted if item)
    for token in re.findall(r"[a-z][a-z0-9-]{2,}", text):
        if token in _STOPWORDS or token.isdigit():
            continue
        if any(token in phrase.split() for phrase in terms):
            continue
        terms.append(token)
        if len(terms) >= 8:
            break
    deduped: list[str] = []
    for term in terms:
        cleaned = term.strip().lower()
        if cleaned and cleaned not in deduped:
            deduped.append(cleaned)
    return deduped or ["medicaid"]
