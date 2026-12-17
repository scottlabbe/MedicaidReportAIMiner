"""Filesystem-only research artifacts; deliberately independent of ingestion tables."""
from __future__ import annotations

import json
from pathlib import Path

from .types import ResearchRunResult


class ResearchArtifactStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)

    def persist(self, result: ResearchRunResult) -> dict[str, str]:
        run_dir = self.root / result.correlation_id
        run_dir.mkdir(parents=True, exist_ok=True)
        summary_path = run_dir / "run_summary.json"
        summary_path.write_text(
            json.dumps(result.model_dump(mode="json"), indent=2, ensure_ascii=True),
            encoding="utf-8",
        )
        paths = {"run_summary_json": str(summary_path.resolve())}
        content = result.report_markdown_public or result.message_markdown
        if content:
            output_name = "final_report.md" if result.report_markdown_public else "status.md"
            output_path = run_dir / output_name
            output_path.write_text(content, encoding="utf-8")
            paths["final_report_md" if result.report_markdown_public else "status_md"] = str(
                output_path.resolve()
            )
        return paths
