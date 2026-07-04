"""File-based run memory for v5."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class RunMemoryStore:
    def __init__(self, root: str):
        self.root = Path(root)

    def ensure_roots(self) -> None:
        (self.root / "runs").mkdir(parents=True, exist_ok=True)
        (self.root / "learning").mkdir(parents=True, exist_ok=True)

    def write_run_artifacts(
        self,
        *,
        run_id: int | str,
        payload: dict[str, Any],
        report_markdown: str,
    ) -> dict[str, str]:
        self.ensure_roots()
        run_dir = self.root / "runs" / str(run_id)
        (run_dir / "researchers").mkdir(parents=True, exist_ok=True)

        manifest_path = run_dir / "run_manifest.json"
        planner_path = run_dir / "planner.json"
        scratchpad_path = run_dir / "scratchpad.md"
        ledger_path = run_dir / "evidence_ledger.json"
        report_md_path = run_dir / "final_report.md"
        report_json_path = run_dir / "final_report.json"

        planner_payload = payload.get("plan") or {}
        self._write_json(manifest_path, payload.get("manifest") or {})
        self._write_json(planner_path, planner_payload)
        self._write_text(
            scratchpad_path,
            payload.get("scratchpad")
            or self._build_scratchpad(payload),
        )
        self._write_json(ledger_path, payload.get("evidence_ledger") or {})

        researchers = payload.get("researchers") or []
        for idx, researcher_payload in enumerate(researchers, start=1):
            self._write_json(run_dir / "researchers" / f"R{idx}.json", researcher_payload)

        self._write_text(report_md_path, report_markdown)
        self._write_json(report_json_path, payload.get("final_report_json") or {})

        return {
            "manifest": str(manifest_path.resolve()),
            "final_report_md": str(report_md_path.resolve()),
            "final_report_json": str(report_json_path.resolve()),
            "memory_root": str(run_dir.resolve()),
        }

    @staticmethod
    def _write_json(path: Path, payload: Any) -> None:
        path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    @staticmethod
    def _write_text(path: Path, value: str) -> None:
        path.write_text(value, encoding="utf-8")

    @staticmethod
    def _build_scratchpad(payload: dict[str, Any]) -> str:
        lines = [
            "# Research v5 Scratchpad",
            "",
            f"- generated_at_utc: {datetime.now(timezone.utc).isoformat()}",
            f"- query: {payload.get('query', '')}",
            "",
            "## Notes",
            "- Planner generated three fixed researcher questions.",
            "- Researchers ran deterministic retrieval with bounded retries.",
        ]
        return "\n".join(lines)
