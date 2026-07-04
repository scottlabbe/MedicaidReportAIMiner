"""JSON helpers for Research Agent v5."""
from __future__ import annotations

import json
from datetime import date, datetime
from decimal import Decimal
from uuid import UUID


def _default_serializer(value):
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, UUID):
        return str(value)
    return str(value)


def dumps_json_safe(payload: object) -> str:
    return json.dumps(payload, ensure_ascii=True, default=_default_serializer)


def to_json_safe(payload: object):
    return json.loads(dumps_json_safe(payload))
