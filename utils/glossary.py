"""Deterministic validation for AI-extracted acronym glossaries.

The extractor is asked to define only acronyms that appear in the extracted
fields. Models drift, so this module re-checks that claim in code:
- entries whose acronym never occurs in the extracted fields are dropped
  (hallucination guard);
- acronyms found in the fields but absent from the glossary are reported so
  coverage gaps show up in logs.
"""
import re
from dataclasses import dataclass, field
from typing import Iterable, List, Sequence

# Tokens that look like acronyms but aren't worth defining.
_STOPLIST = {
    # Roman numerals commonly used in section numbering
    "II", "III", "IV", "VI", "VII", "VIII", "IX", "XI", "XII",
    # Country / generic
    "US", "USA", "U.S", "U.S.A",
    # All-caps words that show up in report headings
    "AND", "THE", "FOR", "NOT", "TO", "OF", "IN", "ON", "BY", "OR",
}

# Candidate acronym token: starts and ends on an uppercase letter or digit,
# may contain uppercase letters, digits, '&', '.', or '-' (T-MSIS, A&M).
# A trailing lowercase 's' (plural, e.g. "MCOs") is captured and stripped.
_ACRONYM_RE = re.compile(r"\b([A-Z][A-Z0-9&.-]*[A-Z0-9])s?\b")


def _normalize(token: str) -> str:
    """Canonical form used for matching: uppercase, periods removed."""
    return token.replace(".", "").strip().upper()


def _is_acronym(token: str) -> bool:
    letters = [c for c in token if c.isalpha()]
    uppercase = [c for c in letters if c.isupper()]
    if len(letters) < 2 or len(uppercase) < 2:
        return False
    if _normalize(token) in _STOPLIST:
        return False
    return True


def find_acronyms(texts: Iterable[str]) -> set[str]:
    """Return the normalized acronym-shaped tokens present in the given texts."""
    found: set[str] = set()
    for text in texts:
        if not text:
            continue
        for match in _ACRONYM_RE.finditer(text):
            token = match.group(1)
            if _is_acronym(token):
                found.add(_normalize(token))
    return found


@dataclass
class GlossaryValidationResult:
    kept: List[dict] = field(default_factory=list)
    dropped: List[str] = field(default_factory=list)   # acronyms not found in fields
    missing: List[str] = field(default_factory=list)   # field acronyms with no definition


def validate_glossary(
    entries: Sequence[dict],
    field_texts: Iterable[str],
) -> GlossaryValidationResult:
    """
    Filter AI-proposed glossary entries against the extracted field texts.

    Args:
        entries: dicts with 'acronym', 'definition', and optional 'from_document'
        field_texts: the extracted field strings the glossary should cover

    Returns:
        GlossaryValidationResult with kept entries (deduped, in input order),
        dropped acronyms, and uncovered acronyms for coverage logging.
    """
    present = find_acronyms(field_texts)

    result = GlossaryValidationResult()
    seen: set[str] = set()
    for entry in entries:
        acronym = (entry.get("acronym") or "").strip()
        definition = (entry.get("definition") or "").strip()
        if not acronym or not definition:
            continue
        normalized = _normalize(acronym)
        if normalized in seen:
            continue
        seen.add(normalized)
        if normalized in present:
            result.kept.append(
                {
                    "acronym": acronym,
                    "definition": definition,
                    "source": "document" if entry.get("from_document", True) else "inferred",
                }
            )
        else:
            result.dropped.append(acronym)

    result.missing = sorted(present - seen)
    return result
