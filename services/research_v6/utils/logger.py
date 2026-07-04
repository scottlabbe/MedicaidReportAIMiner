"""Structured logger for v6 runs."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass
class StructuredLogger:
    events: list[dict[str, Any]] = field(default_factory=list)

    def log(self, event_type: str, **payload: Any) -> None:
        self.events.append(
            {
                "ts": datetime.now(timezone.utc).isoformat(),
                "event_type": event_type,
                "payload": payload,
            }
        )
