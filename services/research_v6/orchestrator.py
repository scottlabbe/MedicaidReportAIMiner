"""Thin orchestration adapter for Research Agent v6."""
from __future__ import annotations

from .config import ResearchV6Config
from .main import RalphLoopRunner
from .types import ResearchV6Request, ResearchV6RunResult


class ResearchAgentV6Orchestrator:
    """Compatibility wrapper that routes requests into the canonical Ralph Loop runtime."""

    def __init__(self, config: ResearchV6Config | None = None):
        self.config = config or ResearchV6Config()
        self._runner = RalphLoopRunner(config=self.config)

    def run(self, db_session, request: ResearchV6Request) -> ResearchV6RunResult:
        return self._runner.run(question=request.query, db_session=db_session)
