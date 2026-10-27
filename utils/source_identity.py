"""Stable source identities for reports and extracted report entities."""

from __future__ import annotations

import hashlib
import re
import unicodedata
import uuid
from collections.abc import Iterable


SOURCE_ID_NAMESPACE = uuid.UUID("736fb867-7a2f-4dc4-86e2-f5ee8550f253")


def normalize_entity_text(value: str) -> str:
    """Normalize text only enough to produce repeatable content identities."""
    normalized = unicodedata.normalize("NFC", value or "")
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n").strip()
    return re.sub(r"[^\S\n]+", " ", normalized)


def entity_text_sha256(value: str) -> str:
    return hashlib.sha256(normalize_entity_text(value).encode("utf-8")).hexdigest()


def entity_source_uid(
    report_source_uid: uuid.UUID | str,
    entity_type: str,
    text: str,
    occurrence_index: int = 0,
) -> uuid.UUID:
    if entity_type not in {"finding", "recommendation", "objective", "glossary_term"}:
        raise ValueError(f"Unsupported entity type: {entity_type}")
    if occurrence_index < 0:
        raise ValueError("occurrence_index must be non-negative")
    report_uid = uuid.UUID(str(report_source_uid))
    identity = (
        f"{report_uid}:{entity_type}:{entity_text_sha256(text)}:{occurrence_index}"
    )
    return uuid.uuid5(SOURCE_ID_NAMESPACE, identity)


def assign_entity_source_uids(
    report_source_uid: uuid.UUID | str,
    entity_type: str,
    texts: Iterable[str],
) -> list[uuid.UUID]:
    """Assign deterministic IDs while disambiguating repeated identical text."""
    occurrence_counts: dict[str, int] = {}
    identities: list[uuid.UUID] = []
    for text in texts:
        text_hash = entity_text_sha256(text)
        occurrence_index = occurrence_counts.get(text_hash, 0)
        occurrence_counts[text_hash] = occurrence_index + 1
        identities.append(
            entity_source_uid(
                report_source_uid,
                entity_type,
                text,
                occurrence_index,
            )
        )
    return identities
