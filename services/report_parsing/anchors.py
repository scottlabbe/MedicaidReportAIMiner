"""Match stored findings, recommendations, and objectives to source passages.

Stored entities are summaries that often join several points, so one entity can
cite several blocks. Matching is lexical and numeric, runs within one report, and
never changes entity text. Weak matches stay explicitly unanchored.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import math
import re
from typing import Any, Iterable


ANCHOR_RECIPE = "lexical-anchor-v1"
MATCHED_LABELS = {"text", "list_item", "section_header", "footnote", "table", "caption"}
MAX_PASSAGES = 4
MAX_CANDIDATES = 3
MIN_GAIN = 0.08
MIN_EXTRA_SCORE = 0.30
STRONG_SCORE = 0.70
LIKELY_SCORE = 0.50

_WORD = re.compile(r"[a-z]+(?:['’][a-z]+)?")
_QUANTITY = re.compile(
    r"(?<![A-Za-z0-9.,\u2013-])(\$?)\s?(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?:\s?(%|percent\b|(?:million|billion|thousand|trillion)\b|[MBK]\b))?",
    re.IGNORECASE,
)
_APPROXIMATE = re.compile(
    r"(?:over|about|nearly|almost|around|roughly|approximately|more than|less than|at least)\s+$", re.IGNORECASE
)
_RESPONSE = re.compile(r"^\W*(?:[\w’']+\s+){0,4}response\s*:|\b(?:agree[sd]?|concur(?:s|red)?|disagree[sd]?) with (?:th|our|all|each)", re.IGNORECASE)
_SCALE = {"thousand": 1e3, "k": 1e3, "million": 1e6, "m": 1e6, "billion": 1e9, "b": 1e9, "trillion": 1e12}
_STOP = frozenset(
    """a about above after all also an and any are as at be been because before being between both but by can
    could did do does during each either for from had has have how if in including include into is it its
    may more most must no nor not of on or other our out over per should so some such than that the their
    them then there these they this those through to under until up was we were what when where which while
    who will with within without would via etc ensure""".split()
)


@dataclass(frozen=True)
class Quantity:
    value: float
    kind: str  # money, percent, or count
    step: float  # size of the last stated digit
    text: str


def stem(word: str) -> str:
    word = word.replace("’", "'").removesuffix("'s")
    for suffix, replacement, minimum in (
        ("ization", "ize", 9), ("ations", "ate", 8), ("ation", "ate", 7), ("ities", "ity", 7),
        ("ments", "", 8), ("ment", "", 7), ("ies", "y", 5), ("ing", "", 6), ("ied", "y", 5), ("ed", "", 5),
        ("sses", "ss", 6), ("es", "", 5), ("ly", "", 6),
    ):
        if word.endswith(suffix) and len(word) >= minimum:
            word = word[: -len(suffix)] + replacement
            break
    else:
        if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
            word = word[:-1]
    if len(word) > 4 and word[-1] == word[-2] and word[-1] not in "lsz":
        word = word[:-1]
    return word[:-1] if len(word) > 4 and word.endswith("e") else word


def words(text: str) -> list[str]:
    return [stem(word) for word in _WORD.findall(text.lower()) if word not in _STOP and len(word) > 1]


def quantities(text: str) -> list[Quantity]:
    found = []
    for match in _QUANTITY.finditer(text):
        dollar, digits, unit = match.groups()
        unit = (unit or "").lower()
        if unit in {"m", "b", "k"} and not dollar:
            unit = ""
        scale = _SCALE.get(unit, 1.0)
        decimals = len(digits.partition(".")[2])
        kind = "money" if dollar else "percent" if unit in {"%", "percent"} else "count"
        step = scale * 10.0**-decimals
        plain = digits.replace(",", "")
        if step == 1 and plain.endswith("000") and _APPROXIMATE.search(text[: match.start()]):
            step = 10.0 ** (len(plain) - len(plain.rstrip("0")))  # "over 21,000"
        found.append(Quantity(float(plain) * scale, kind, step, match.group().strip()))
    return found


def same_quantity(stated: Quantity, source: Quantity) -> bool:
    """Equal, or one is the other rounded. Tables often omit the $ or % sign."""

    if stated.kind != source.kind and "count" not in (stated.kind, source.kind):
        return False
    difference = abs(stated.value - source.value)
    if difference < 1e-6 * max(1.0, abs(stated.value)):
        return True
    step = max(stated.step, source.step)
    rounded = step >= 1000 or stated.kind == source.kind == "percent"
    # Truncated amounts are common ("$38.4 million" for $38,467,000).
    return rounded and difference < step * (1.0 if step >= 1000 else 0.51)


def _quantity_weight(quantity: Quantity) -> float:
    if quantity.kind == "count" and quantity.step == 1:
        if quantity.value < 10:
            return 0.5
        if 1980 <= quantity.value <= 2035:
            return 0.6  # a year
    return 2.0 if quantity.kind == "money" else 1.5


@dataclass
class _Passage:
    block: dict[str, Any]
    words: set[str]
    pairs: set[tuple[str, str]]
    heading: set[str]
    heading_text: str
    quantities: list[Quantity]
    length: int


@dataclass
class _Need:
    """The weighted terms of one entity."""

    weights: dict[Any, float] = field(default_factory=dict)
    pairs: set[tuple[str, str]] = field(default_factory=set)
    quantities: list[Quantity] = field(default_factory=list)

    @property
    def total(self) -> float:
        return sum(self.weights.values())


class ReportMatcher:
    """Matches entities against the blocks of one parsed report."""

    def __init__(self, blocks: Iterable[dict[str, Any]]) -> None:
        self.passages: list[_Passage] = []
        for block in blocks:
            text = block.get("text") or ""
            if block["content_layer"] != "body" or block["label"] not in MATCHED_LABELS or not text.strip():
                continue
            tokens = words(text)
            heading_text = " ".join(block.get("heading_path") or [])
            self.passages.append(
                _Passage(
                    block, set(tokens), set(zip(tokens, tokens[1:])), set(words(heading_text)),
                    heading_text.lower(), quantities(text), len(tokens),
                )
            )
        self.frequency = Counter(word for passage in self.passages for word in passage.words)
        self.maximum = math.log(1 + len(self.passages))

    def _rarity(self, count: int) -> float:
        return math.log(1 + len(self.passages) / (count or 1)) / (self.maximum or 1)

    def _need(self, text: str) -> _Need:
        tokens = words(text)
        need = _Need(pairs=set(zip(tokens, tokens[1:])))
        for word in set(tokens):
            need.weights[word] = self._rarity(self.frequency[word])
        for quantity in quantities(text):
            if quantity not in need.quantities:
                need.quantities.append(quantity)
                need.weights[quantity] = _quantity_weight(quantity)
        return need

    @staticmethod
    def _covers(need: _Need, passage: _Passage) -> set[Any]:
        covered = need.weights.keys() & passage.words
        for quantity in need.quantities:
            if any(same_quantity(quantity, source) for source in passage.quantities):
                covered.add(quantity)
        return covered

    @staticmethod
    def _context(kind: str, passage: _Passage) -> float:
        """A small preference between passages that say the same thing."""

        heading = passage.heading_text
        value = 0.0
        if kind == "recommendation" and ("recommend" in heading or "recommend" in passage.words):
            value += 0.05
        if kind == "objective" and any(word in heading for word in ("objective", "purpose", "scope", "why ")):
            value += 0.05
        if "response" in heading or "appendix" in heading or _RESPONSE.search(passage.block["text"]):
            value -= 0.12
        if passage.block["label"] in {"section_header", "footnote", "caption"}:
            value -= 0.05
        return value

    def match(self, text: str, kind: str) -> dict[str, Any]:
        need = self._need(text)
        total = need.total
        if not total or not self.passages:
            return _unanchored(need)
        scored = []
        for index, passage in enumerate(self.passages):
            covered = self._covers(need, passage)
            if not covered:
                continue
            coverage = sum(need.weights[term] for term in covered) / total
            heading = sum(need.weights[t] for t in (need.weights.keys() & passage.heading) - covered) / total
            phrase = len(need.pairs & passage.pairs) / max(1, len(need.pairs))
            length = max(0.0, math.log2(max(1, passage.length) / 90)) * 0.06
            focus = len(covered & passage.words) / max(8, len(passage.words))
            score = coverage + 0.2 * phrase + 0.2 * heading + 0.15 * focus - length + self._context(kind, passage)
            scored.append((score, coverage, -index, covered))
        if not scored:
            return _unanchored(need)
        scored.sort(key=lambda row: row[:3], reverse=True)

        chosen = [scored[0]]
        covered = set(scored[0][3])
        home = self.passages[-scored[0][2]].block
        while len(chosen) < MAX_PASSAGES:
            best, best_gain = None, MIN_GAIN
            for row in scored[:150]:
                if row in chosen:
                    continue
                # A detail list can score low as a whole yet hold the stated numbers.
                numbers = sum(isinstance(t, Quantity) and _quantity_weight(t) >= 1 for t in row[3] - covered)
                if row[0] < MIN_EXTRA_SCORE and numbers < 2:
                    continue
                block = self.passages[-row[2]].block
                length = max(0.0, math.log2(max(1, self.passages[-row[2]].length) / 90)) * 0.06
                gain = sum(need.weights[term] for term in row[3] - covered) / total - length / 2
                if gain >= MIN_GAIN and (
                    block["page"] == home["page"] or block.get("heading_path") == home.get("heading_path")
                ):
                    gain += 0.03
                if gain > best_gain:
                    best, best_gain = row, gain
            if best is None:
                break
            chosen.append(best)
            covered |= best[3]

        together = sum(need.weights[term] for term in covered) / total
        best_score = scored[0][0]
        # Extra passages help, but a set of weak fragments must not look strong.
        score = min(1.0, max(0.0, 0.65 * best_score + 0.35 * together))
        picked = {row[2] for row in chosen}
        return {
            "status": "strong" if score >= STRONG_SCORE else "likely" if score >= LIKELY_SCORE else "unanchored",
            "score": round(score, 4),
            "coverage": round(together, 4),
            "passages": [self._reference(row) for row in chosen],
            "candidates": [self._reference(row) for row in scored if row[2] not in picked][:MAX_CANDIDATES],
            "quantities": self._support(need, covered),
        }

    def _reference(self, row: tuple[float, float, int, set[Any]]) -> dict[str, Any]:
        block = self.passages[-row[2]].block
        return {
            "block_ref": block["block_ref"],
            "page": block["page"],
            "page_end": block["page_end"],
            "bbox": block["bbox"],
            "table_id": block.get("table_id"),
            "score": round(row[0], 4),
            "text": block["text"][:600],
        }

    def _support(self, need: _Need, covered: set[Any]) -> list[dict[str, Any]]:
        """Where each stated number was found. Years and single digits are omitted."""

        rows = []
        for quantity in need.quantities:
            if _quantity_weight(quantity) < 1:
                continue
            if quantity in covered:
                where = "cited"
            elif any(same_quantity(quantity, q) for passage in self.passages for q in passage.quantities):
                where = "elsewhere"
            else:
                where = "not_found"
            rows.append({"text": quantity.text, "found": where})
        return rows


def _unanchored(need: _Need) -> dict[str, Any]:
    return {
        "status": "unanchored", "score": 0.0, "coverage": 0.0, "passages": [], "candidates": [],
        "quantities": [
            {"text": q.text, "found": "not_found"} for q in need.quantities if _quantity_weight(q) >= 1
        ],
    }
