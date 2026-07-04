"""JSON-safety helpers for research-agent payloads and traces."""
from __future__ import annotations

import json
from typing import Any


def to_json_safe(value: Any) -> Any:
    """Convert nested objects into JSON-serializable primitives."""
    return json.loads(json.dumps(value, default=str))


def dumps_json_safe(value: Any, ensure_ascii: bool = True) -> str:
    """Serialize nested objects with date/datetime safety."""
    return json.dumps(value, ensure_ascii=ensure_ascii, default=str)
