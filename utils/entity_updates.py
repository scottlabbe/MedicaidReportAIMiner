"""Pure helpers for safely reconciling editable report child records."""

from dataclasses import dataclass
from typing import Any, Iterable


@dataclass(frozen=True)
class ReconciliationPlan:
    """Operations needed to make an existing collection match a submission."""

    updates: tuple[tuple[int, dict[str, Any]], ...]
    creates: tuple[dict[str, Any], ...]
    deletes: tuple[int, ...]


def normalize_text_rows(
    items: Iterable[Any],
    text_key: str,
    *,
    extra_keys: tuple[str, ...] = (),
) -> list[dict[str, Any]]:
    """Normalize string or object form values into non-empty text rows."""
    normalized = []
    for item in items or []:
        if isinstance(item, str):
            row = {"id": None, text_key: item.strip()}
        elif isinstance(item, dict):
            raw_id = item.get("id")
            try:
                entity_id = int(raw_id) if raw_id not in (None, "") else None
            except (TypeError, ValueError):
                raise ValueError(f"Invalid {text_key} row ID.") from None
            if entity_id is not None and entity_id <= 0:
                raise ValueError(f"Invalid {text_key} row ID.")
            row = {
                "id": entity_id,
                text_key: str(item.get(text_key) or "").strip(),
            }
            for key in extra_keys:
                if key in item:
                    row[key] = item[key]
        else:
            continue

        if row[text_key]:
            normalized.append(row)
    return normalized


def plan_reconciliation(
    existing_ids: Iterable[int],
    submitted_rows: Iterable[dict[str, Any]],
) -> ReconciliationPlan:
    """Plan ID-preserving updates, creations, and deletions.

    Older clients submitted only strings. If no submitted row has an ID, rows
    are matched by position so existing identities are still retained.
    """
    existing = tuple(int(entity_id) for entity_id in existing_ids)
    existing_set = set(existing)
    rows = tuple(submitted_rows)
    submitted_ids = [row.get("id") for row in rows if row.get("id") is not None]

    if len(submitted_ids) != len(set(submitted_ids)):
        raise ValueError("The submitted report section contains duplicate row IDs.")

    unknown = set(submitted_ids) - existing_set
    if unknown:
        raise ValueError("The submitted report section contains an unknown row ID.")

    if not submitted_ids:
        paired_count = min(len(existing), len(rows))
        return ReconciliationPlan(
            updates=tuple(
                (existing[index], rows[index]) for index in range(paired_count)
            ),
            creates=tuple(rows[paired_count:]),
            deletes=tuple(existing[paired_count:]),
        )

    retained_ids = set(submitted_ids)
    return ReconciliationPlan(
        updates=tuple(
            (int(row["id"]), row) for row in rows if row.get("id") is not None
        ),
        creates=tuple(row for row in rows if row.get("id") is None),
        deletes=tuple(entity_id for entity_id in existing if entity_id not in retained_ids),
    )
