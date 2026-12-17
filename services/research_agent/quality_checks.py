"""Deterministic report checks that replace a non-blocking evaluator agent."""
from __future__ import annotations

import re

from .types import EvidenceBundle, QualityResult


_CAVEAT_PATTERN = re.compile(
    r"\b(interim|preliminary|provisional|evidence-limited|"
    r"should be interpreted|current corpus|available evidence|cannot|unable to)\b",
    flags=re.IGNORECASE,
)
_PROCESS_PATTERN = re.compile(
    r"\b(task_[0-9]+|task\s+t?[0-9]+|sql|query failed|database session|"
    r"planner agent|sql agent|research plan|retry|retrieval attempt)\b",
    flags=re.IGNORECASE,
)
_MONEY_PATTERN = re.compile(
    r"\$\s*([0-9][0-9,]*(?:\.[0-9]+)?)(?:\s*(million|billion|trillion|[mbt])\b)?",
    flags=re.IGNORECASE,
)


def validate_report(
    markdown: str,
    bundle: EvidenceBundle,
    *,
    max_scope_note_words: int,
    max_caveat_phrases: int,
    min_long_report_words: int = 900,
    max_report_words: int = 2000,
) -> QualityResult:
    issues: list[str] = []
    checked_markdown = _without_sources(markdown or "")
    caveat_count = len(_CAVEAT_PATTERN.findall(checked_markdown))
    process_matches = sorted({match.group(0) for match in _PROCESS_PATTERN.finditer(checked_markdown)})
    duplicate_count = len(_duplicate_sentences(checked_markdown))
    scope_count = len(re.findall(r"^## Scope Note\s*$", markdown or "", flags=re.MULTILINE))
    scope_words = _scope_note_word_count(markdown or "")
    unsupported_money = _unsupported_money_claims(checked_markdown, bundle)
    report_words = len(re.findall(r"\b[\w'-]+\b", markdown or ""))
    missing_sections = _missing_required_sections(markdown or "")
    invalid_control_count = len(
        re.findall(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", markdown or "")
    )
    null_source_count = len(
        re.findall(r"source_url\s*:\s*null", markdown or "", flags=re.IGNORECASE)
    )
    requires_long_report = len(bundle.citations) >= 8 and len(bundle.themes) >= 4

    if process_matches:
        issues.append("Public report contains internal process language: " + ", ".join(process_matches))
    if duplicate_count:
        issues.append(f"Public report repeats {duplicate_count} sentence(s) verbatim")
    if caveat_count > max_caveat_phrases:
        issues.append(
            f"Public report uses {caveat_count} caveat phrases; maximum is {max_caveat_phrases}"
        )
    if scope_count > 1:
        issues.append("Public report contains more than one Scope Note")
    if scope_words > max_scope_note_words:
        issues.append(
            f"Scope Note contains {scope_words} words; maximum is {max_scope_note_words}"
        )
    if unsupported_money:
        issues.append("Public report contains unsupported monetary claims: " + ", ".join(unsupported_money))
    if report_words > max_report_words:
        issues.append(
            f"Public report contains {report_words} words; maximum is {max_report_words}"
        )
    if requires_long_report and report_words < min_long_report_words:
        issues.append(
            f"Evidence-rich report contains {report_words} words; minimum is "
            f"{min_long_report_words}"
        )
    if invalid_control_count:
        issues.append("Public report contains invalid control characters")
    if null_source_count:
        issues.append("Public report contains null source URL placeholders")
    if missing_sections:
        issues.append(
            "Public report is missing required Markdown sections: "
            + ", ".join(missing_sections)
        )

    missing_theme_citations = 0
    for theme in bundle.themes:
        included = theme.title.lower() in (markdown or "").lower()
        if included and theme.report_ids and not any(f"[R{report_id}]" in markdown for report_id in theme.report_ids):
            missing_theme_citations += 1
    if missing_theme_citations:
        issues.append(f"{missing_theme_citations} theme(s) have no inline report citation")

    return QualityResult(
        passed=not issues,
        issues=issues,
        metrics={
            "caveat_phrase_count": caveat_count,
            "process_language_count": len(process_matches),
            "duplicate_sentence_count": duplicate_count,
            "scope_note_count": scope_count,
            "scope_note_words": scope_words,
            "unsupported_money_count": len(unsupported_money),
            "missing_theme_citation_count": missing_theme_citations,
            "missing_required_section_count": len(missing_sections),
            "report_words": report_words,
            "minimum_report_words_applied": min_long_report_words if requires_long_report else 0,
            "invalid_control_character_count": invalid_control_count,
            "null_source_placeholder_count": null_source_count,
        },
    )


def _missing_required_sections(markdown: str) -> list[str]:
    missing: list[str] = []
    if not re.search(r"^#\s+[^#\s].+$", markdown, flags=re.MULTILINE):
        missing.append("H1 title")
    for heading in (
        "Executive Summary",
        "Key Findings",
        "Financial Exposure",
        "Priority Audit Procedures",
        "Questions for Agency Leaders",
        "Scope and Evidence",
        "Sources",
    ):
        if not re.search(
            rf"^##\s+{re.escape(heading)}\s*$",
            markdown,
            flags=re.MULTILINE | re.IGNORECASE,
        ):
            missing.append(heading)
    return missing


def _duplicate_sentences(markdown: str) -> list[str]:
    prose = "\n".join(
        line for line in markdown.splitlines() if not line.lstrip().startswith("|")
    )
    plain = re.sub(r"[`#|*_\[\]()]", " ", prose)
    sentences = re.split(r"(?<=[.!?])\s+|\n+", plain)
    seen: set[str] = set()
    duplicates: list[str] = []
    for sentence in sentences:
        normalized = re.sub(r"\s+", " ", sentence).strip().lower()
        if len(normalized) < 40:
            continue
        if normalized in seen and normalized not in duplicates:
            duplicates.append(normalized)
        seen.add(normalized)
    return duplicates


def _scope_note_word_count(markdown: str) -> int:
    match = re.search(
        r"^## Scope Note\s*$\n(?P<body>.*?)(?=^##\s|\Z)",
        markdown,
        flags=re.MULTILINE | re.DOTALL,
    )
    if not match:
        return 0
    return len(re.findall(r"\b[\w'-]+\b", match.group("body")))


def _without_sources(markdown: str) -> str:
    return re.sub(
        r"^## Sources\s*$.*?(?=^##\s|\Z)",
        "",
        markdown,
        flags=re.MULTILINE | re.DOTALL,
    )


def _unsupported_money_claims(markdown: str, bundle: EvidenceBundle) -> list[str]:
    allowed = [
        amount
        for theme in bundle.themes
        for amount in theme.key_amounts
    ]
    for item in bundle.evidence:
        allowed.extend(_money_values(item.text or ""))
    unsupported: list[str] = []
    for match in _MONEY_PATTERN.finditer(markdown):
        displayed = match.group(1).replace(",", "")
        numeric = float(displayed)
        scale = (match.group(2) or "").lower()
        scale_factor = 1.0
        if scale in {"million", "m"}:
            scale_factor = 1_000_000.0
        elif scale in {"billion", "b"}:
            scale_factor = 1_000_000_000.0
        elif scale in {"trillion", "t"}:
            scale_factor = 1_000_000_000_000.0
        numeric *= scale_factor

        # Scaled amounts are displayed in rounded form. Validate against the
        # precision shown to the reader rather than requiring the rounded text
        # to match the underlying exact amount within an arbitrary percentage.
        decimal_places = len(displayed.rsplit(".", 1)[1]) if "." in displayed else 0
        rounding_tolerance = (scale_factor * (10 ** -decimal_places)) / 2
        tolerance = max(1.0, rounding_tolerance + 1e-6)
        if not any(abs(numeric - expected) <= tolerance for expected in allowed):
            unsupported.append(match.group(0).strip())
    return sorted(set(unsupported))


def _money_values(text: str) -> list[float]:
    values: list[float] = []
    for match in _MONEY_PATTERN.finditer(text or ""):
        numeric = float(match.group(1).replace(",", ""))
        scale = (match.group(2) or "").lower()
        if scale in {"million", "m"}:
            numeric *= 1_000_000
        elif scale in {"billion", "b"}:
            numeric *= 1_000_000_000
        elif scale in {"trillion", "t"}:
            numeric *= 1_000_000_000_000
        values.append(numeric)
    return values
