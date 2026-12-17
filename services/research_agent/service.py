"""End-to-end orchestration for readable database-backed research reports."""
from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from typing import Any

from .artifact_store import ResearchArtifactStore
from .config import ResearchAgentConfig
from .evidence_reducer import reduce_evidence
from .intent import parse_research_intent
from .quality_checks import validate_report
from .query_catalog import build_evidence_queries, build_report_discovery_query
from .report_writer import ResearchReportWriter, render_status_message
from .retrieval import ResearchRetriever
from .types import QualityResult, ResearchRequest, ResearchRunResult


class ResearchAgentService:
    """Read-only research path isolated from all ingestion code."""

    def __init__(
        self,
        *,
        session_factory: Callable[[], Any],
        config: ResearchAgentConfig | None = None,
        writer: ResearchReportWriter | None = None,
    ):
        self.config = config or ResearchAgentConfig()
        self.retriever = ResearchRetriever(
            session_factory,
            statement_timeout_ms=self.config.statement_timeout_ms,
        )
        self.writer = writer or ResearchReportWriter(self.config)

    def run(self, request: ResearchRequest) -> ResearchRunResult:
        started = time.perf_counter()
        correlation_id = str(uuid.uuid4())
        intent = parse_research_intent(request.query)

        executions = [
            self.retriever.execute(
                build_report_discovery_query(intent, row_limit=self.config.report_limit)
            )
        ]
        report_execution = executions[0]
        if report_execution.ok and report_execution.rows:
            report_ids = [
                int(row["report_id"])
                for row in report_execution.rows
                if row.get("report_id") is not None
            ]
            for spec in build_evidence_queries(
                intent,
                report_ids,
                row_limit=self.config.evidence_limit,
            ):
                executions.append(self.retriever.execute(spec))

        bundle = reduce_evidence(intent, executions)
        diagnostics = dict(bundle.diagnostics)
        diagnostics["intent"] = intent.model_dump(mode="json")

        if bundle.status in {"failed", "insufficient_evidence"}:
            result = ResearchRunResult(
                correlation_id=correlation_id,
                status=bundle.status,
                message_markdown=render_status_message(bundle),
                citations=bundle.citations,
                quality=QualityResult(passed=True, metrics={"report_generated": 0}),
                diagnostics=diagnostics,
                latency_ms=int((time.perf_counter() - started) * 1000),
            )
            return self._persist(result)

        report, writer_source = self.writer.write(bundle)
        quality = self._validate(report, bundle)
        diagnostics["writer_source"] = writer_source
        if not quality.passed and writer_source == "llm":
            diagnostics["llm_quality_issues"] = list(quality.issues)
            revised = self.writer.rewrite(report, bundle, quality.issues)
            if revised:
                revised_quality = self._validate(revised, bundle)
                if revised_quality.passed:
                    report, quality = revised, revised_quality
                    diagnostics["writer_source"] = "llm_rewrite"
                else:
                    diagnostics["llm_rewrite_quality_issues"] = list(
                        revised_quality.issues
                    )
        if not quality.passed:
            report = self.writer.write_deterministic(bundle)
            quality = self._validate(report, bundle)
            diagnostics["writer_source"] = "deterministic_quality_fallback"

        result = ResearchRunResult(
            correlation_id=correlation_id,
            status=bundle.status,
            report_markdown_public=report,
            citations=bundle.citations,
            quality=quality,
            diagnostics=diagnostics,
            latency_ms=int((time.perf_counter() - started) * 1000),
        )
        return self._persist(result)

    def _validate(self, report: str, bundle) -> QualityResult:
        return validate_report(
            report,
            bundle,
            max_scope_note_words=self.config.max_scope_note_words,
            max_caveat_phrases=self.config.max_caveat_phrases,
            min_long_report_words=self.config.min_long_report_words,
            max_report_words=self.config.max_report_words,
        )

    def _persist(self, result: ResearchRunResult) -> ResearchRunResult:
        if not self.config.persist_artifacts:
            return result
        try:
            paths = ResearchArtifactStore(self.config.artifact_root).persist(result)
            result.diagnostics["output_paths"] = paths
        except Exception as exc:
            result.diagnostics["artifact_error"] = str(exc)
        return result
