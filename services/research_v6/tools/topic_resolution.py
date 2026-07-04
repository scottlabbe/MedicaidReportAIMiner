"""Shared topic resolution helpers for Research Agent v6."""
from __future__ import annotations

import re
from dataclasses import dataclass

TOKEN_PATTERN = re.compile(r"[a-z0-9]{3,}")
QUOTE_PATTERN = re.compile(r'"([^"]+)"|\'([^\']+)\'')
STOP_WORDS = {
    "about",
    "across",
    "after",
    "all",
    "analysis",
    "analyze",
    "and",
    "any",
    "are",
    "common",
    "compute",
    "context",
    "find",
    "for",
    "from",
    "how",
    "highest",
    "identify",
    "into",
    "list",
    "metadata",
    "most",
    "pattern",
    "patterns",
    "publication",
    "rank",
    "related",
    "relevant",
    "retrieve",
    "show",
    "state",
    "states",
    "that",
    "the",
    "their",
    "these",
    "this",
    "those",
    "use",
    "using",
    "what",
    "when",
    "which",
    "with",
}
PHRASE_STOP_WORDS = STOP_WORDS | {
    "finding",
    "findings",
    "recommendation",
    "recommendations",
    "report",
    "reports",
}
KNOWN_DOMAIN_PHRASES = (
    "managed care",
    "prior authorization",
    "provider network",
    "encounter data",
    "improper payment",
    "questioned cost",
    "contract management",
    "eligibility",
    "pharmacy benefit",
    "federal share",
)


@dataclass(frozen=True)
class TopicResolution:
    primary_phrase: str
    fallback_phrase: str
    tokens_for_matching: tuple[str, ...]


def _clean_phrase(value: str) -> str:
    cleaned = re.sub(r"[^a-z0-9 ]+", " ", (value or "").lower()).strip()
    return " ".join(cleaned.split())


def normalize_text(text: str) -> str:
    return " ".join(re.split(r"\s+", (text or "").strip()))


def tokenize_for_matching(text: str) -> set[str]:
    tokens = TOKEN_PATTERN.findall((text or "").lower())
    return {token for token in tokens if token not in STOP_WORDS}


def resolve_topic(text: str) -> TopicResolution:
    normalized = normalize_text(text)
    lowered = normalized.lower()
    tokens = tuple(sorted(tokenize_for_matching(normalized)))

    phrases: list[str] = []
    seen: set[str] = set()

    def _add(value: str) -> None:
        cleaned = _clean_phrase(value)
        if not cleaned or cleaned in seen:
            return
        seen.add(cleaned)
        phrases.append(cleaned)

    for phrase in QUOTE_PATTERN.findall(normalized):
        _add(phrase[0] or phrase[1])

    for phrase in KNOWN_DOMAIN_PHRASES:
        if phrase in lowered:
            _add(phrase)

    token_list = [token for token in TOKEN_PATTERN.findall(lowered) if token not in PHRASE_STOP_WORDS]
    if phrases:
        consumed = {piece for phrase in phrases for piece in phrase.split()}
        remaining_tokens = [token for token in token_list if token not in consumed]
        if remaining_tokens:
            _add(remaining_tokens[0])
        if len(remaining_tokens) >= 2:
            _add(" ".join(remaining_tokens[:2]))
    else:
        if len(token_list) >= 2:
            _add(" ".join(token_list[:2]))
        if token_list:
            _add(token_list[0])

    if not phrases:
        _add("medicaid")

    primary = phrases[0]
    fallback = phrases[1] if len(phrases) > 1 else primary
    return TopicResolution(
        primary_phrase=primary,
        fallback_phrase=fallback,
        tokens_for_matching=tokens,
    )
