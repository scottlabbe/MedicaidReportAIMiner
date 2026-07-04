"""Load and validate the website-owned taxonomy snapshot."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .digest import sha256_canonical_json


TAXONOMY_PATH = Path(__file__).with_name("taxonomy_v1.json")


def validate_taxonomy(value: dict[str, Any]) -> dict[str, Any]:
    if value.get("schemaVersion") != "topic-taxonomy/1":
        raise ValueError("Unsupported taxonomy schemaVersion")
    if not value.get("version"):
        raise ValueError("Taxonomy version is required")
    topics = value.get("topics")
    if not isinstance(topics, list) or not topics:
        raise ValueError("Taxonomy topics must be a non-empty list")

    keys: set[str] = set()
    slugs: set[str] = set()
    for topic in topics:
        for field in ("key", "slug", "name", "scope"):
            if not isinstance(topic.get(field), str) or not topic[field].strip():
                raise ValueError(f"Taxonomy topic {field} is required")
        if topic["key"] in keys:
            raise ValueError(f"Duplicate taxonomy key: {topic['key']}")
        if topic["slug"] in slugs:
            raise ValueError(f"Duplicate taxonomy slug: {topic['slug']}")
        keys.add(topic["key"])
        slugs.add(topic["slug"])
    return value


def load_taxonomy(path: Path = TAXONOMY_PATH) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as taxonomy_file:
        return validate_taxonomy(json.load(taxonomy_file))


def taxonomy_sha256(value: dict[str, Any] | None = None) -> str:
    return sha256_canonical_json(value or load_taxonomy())
