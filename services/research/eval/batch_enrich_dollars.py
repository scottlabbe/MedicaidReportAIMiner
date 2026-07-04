"""
Batch dollar extraction for findings.

Usage:
    python -m services.research.eval.batch_enrich_dollars
    python -m services.research.eval.batch_enrich_dollars --limit 500
    python -m services.research.eval.batch_enrich_dollars --rescore-all
"""
from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from typing import Optional

from sqlalchemy import text


MULTIPLIER_TO_DOLLARS = {
    "thousand": 1_000,
    "million": 1_000_000,
    "billion": 1_000_000_000,
}

QUALIFIER_MAP = {
    "approximately": "approximately",
    "approx": "approximately",
    "about": "approximately",
    "around": "approximately",
    "over": "over",
    "more than": "over",
    "at least": "at_least",
    "up to": "up_to",
    "nearly": "approximately",
}


AMOUNT_PATTERN = re.compile(
    r"""
    (?P<qual>approximately|approx|about|around|over|more\ than|at\ least|up\ to|nearly)?
    \s*
    \$
    (?P<num>\d[\d,]*(?:\.\d+)?)
    (?:\s*(?P<mult>thousand|million|billion|k|m|b))?
    """,
    re.IGNORECASE | re.VERBOSE,
)


@dataclass
class ExtractResult:
    cents: Optional[int]
    qualifier: Optional[str]


def _normalize_multiplier(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    token = raw.strip().lower()
    if token == "k":
        return "thousand"
    if token == "m":
        return "million"
    if token == "b":
        return "billion"
    return token


def _parse_dollar_to_cents(raw_num: str, multiplier: Optional[str]) -> Optional[int]:
    try:
        amount = float(raw_num.replace(",", ""))
    except ValueError:
        return None
    dollars = amount
    if multiplier:
        dollars *= MULTIPLIER_TO_DOLLARS[multiplier]
    return int(round(dollars * 100))


def extract_largest_amount(finding_text: str) -> ExtractResult:
    if not finding_text:
        return ExtractResult(cents=None, qualifier=None)

    best: Optional[tuple[int, str]] = None
    for match in AMOUNT_PATTERN.finditer(finding_text):
        multiplier = _normalize_multiplier(match.group("mult"))
        cents = _parse_dollar_to_cents(match.group("num"), multiplier)
        if cents is None:
            continue
        qualifier = QUALIFIER_MAP.get((match.group("qual") or "").strip().lower(), "exact")
        if best is None or cents > best[0]:
            best = (cents, qualifier)

    if best is None:
        return ExtractResult(cents=None, qualifier=None)
    return ExtractResult(cents=best[0], qualifier=best[1])


def run_batch(db_session, limit: Optional[int] = None, rescore_all: bool = False) -> dict:
    where_clause = "" if rescore_all else "WHERE extracted_amount_cents IS NULL"
    limit_clause = "LIMIT :limit" if limit else ""
    query = text(
        f"""
        SELECT id, finding_text
        FROM findings
        {where_clause}
        ORDER BY id
        {limit_clause}
        """
    )
    params = {"limit": limit} if limit else {}
    rows = db_session.execute(query, params).fetchall()

    updated = 0
    with_amount = 0
    without_amount = 0

    for row in rows:
        result = extract_largest_amount(row.finding_text or "")
        db_session.execute(
            text(
                """
                UPDATE findings
                SET extracted_amount_cents = :cents,
                    amount_qualifier = :qual
                WHERE id = :id
                """
            ),
            {"cents": result.cents, "qual": result.qualifier, "id": row.id},
        )
        updated += 1
        if result.cents is None:
            without_amount += 1
        else:
            with_amount += 1

        if updated % 500 == 0:
            db_session.commit()

    db_session.commit()
    return {
        "processed": len(rows),
        "updated": updated,
        "with_amount": with_amount,
        "without_amount": without_amount,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Backfill extracted dollar amounts for findings")
    parser.add_argument("--limit", type=int, help="Only process first N findings")
    parser.add_argument("--rescore-all", action="store_true", help="Recompute all rows, not only nulls")
    args = parser.parse_args()

    from app import app, db

    with app.app_context():
        summary = run_batch(db.session, limit=args.limit, rescore_all=args.rescore_all)
        print(summary)

