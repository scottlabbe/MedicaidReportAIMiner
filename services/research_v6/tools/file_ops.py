"""Workspace markdown file operations for v6."""
from __future__ import annotations

from pathlib import Path


class WorkspaceFileOps:
    def __init__(self, workspace_dir: str | Path):
        self.workspace_dir = Path(workspace_dir).resolve()
        self.workspace_dir.mkdir(parents=True, exist_ok=True)

    def _resolve(self, filename: str) -> Path:
        candidate = (self.workspace_dir / filename).resolve()
        if self.workspace_dir not in candidate.parents and candidate != self.workspace_dir:
            raise ValueError(f"Path traversal is not allowed: {filename}")
        return candidate

    def read_workspace_file(self, filename: str) -> str:
        path = self._resolve(filename)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_workspace_file(self, filename: str, content: str) -> None:
        path = self._resolve(filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    def append_workspace_file(self, filename: str, content: str) -> None:
        path = self._resolve(filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        existing = path.read_text(encoding="utf-8") if path.exists() else ""
        if existing and not existing.endswith("\n"):
            existing += "\n"
        separator = "\n---\n\n" if existing.strip() else ""
        path.write_text(f"{existing}{separator}{content.strip()}\n", encoding="utf-8")
