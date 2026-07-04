"""Narrative composer for v5 without speculative claims."""
from __future__ import annotations

from .types import (
    CitationItem,
    ClaimSupportItem,
    LearningUpdates,
    MatchedReportItem,
    QuestionAttemptResult,
    QuestionResult,
    QuoteItem,
    RunMemoryPaths,
    SynthesizedReport,
)


class NarrativeComposerV5:
    PROCEDURAL_MARKERS = (
        "top match",
        "task matched",
        "search returned",
        "available audit search",
        "available database",
        "query found",
        "task did not produce strong report-level evidence",
        "dependency chain did not produce evidence",
    )

    def synthesize(
        self,
        *,
        query: str,
        report_mode: str,
        report_band: str,
        question_results: list[QuestionResult],
        matched_reports: list[MatchedReportItem],
        citations: list[CitationItem],
        claim_support: list[ClaimSupportItem],
        limitations: list[str],
    ) -> SynthesizedReport:
        raw_observations: list[str] = []
        for item in question_results:
            raw_observations.extend(item.observations)
        observations = self.filter_public_observations(raw_observations)[:8]

        if report_band == "none":
            body = self._compose_none(query=query, limitations=limitations)
        elif report_band == "sparse":
            body = self._compose_sparse(
                query=query,
                observations=observations,
                matched_reports=matched_reports,
                citations=citations,
            )
        else:
            body = self._compose_adequate(
                query=query,
                observations=observations,
                matched_reports=matched_reports,
                citations=citations,
            )

        if report_mode == "brief":
            body = self._shrink_for_brief(body)

        appendix_lines = [
            "## Methods and Verification Notes",
            "- Scope: Database-only Medicaid audit report corpus.",
            "- Execution: Planner + 3 parallel researchers with capped retries.",
            "",
            "## Confidence Summary",
        ]
        for item in question_results:
            appendix_lines.append(
                f"- {item.question_id}: score={item.best_relevance_score:.1f}, status={item.status}"
            )

        appendix_lines.extend([
            "",
            "## Query Trace IDs",
        ])
        for item in question_results:
            appendix_lines.append(
                f"- {item.question_id}: {', '.join(item.attempt_ids) if item.attempt_ids else 'no attempts'}"
            )

        return SynthesizedReport(
            report_markdown=body,
            public_report_markdown=body,
            appendix_markdown="\n".join(appendix_lines),
            observations=observations,
            limitations=limitations,
        )

    def build_grounding(
        self,
        *,
        question_results: list[QuestionResult],
        attempts: list[QuestionAttemptResult],
        max_quotes_total: int,
    ) -> tuple[list[CitationItem], list[QuoteItem], list[ClaimSupportItem], list[MatchedReportItem]]:
        citations: list[CitationItem] = []
        quotes: list[QuoteItem] = []
        claim_support: list[ClaimSupportItem] = []
        matched_reports_out: list[MatchedReportItem] = []

        citation_by_report: dict[int, CitationItem] = {}
        quote_count = 0

        attempts_by_question: dict[str, list[QuestionAttemptResult]] = {}
        for attempt in attempts:
            attempts_by_question.setdefault(attempt.question_id, []).append(attempt)

        for question in question_results:
            citation_ids: list[str] = []
            quote_ids: list[str] = []
            for report in question.matched_reports[:4]:
                matched_reports_out.append(report)
                if report.report_id not in citation_by_report:
                    citation = CitationItem(
                        citation_id=f"c-q{question.question_id}-{report.report_id}",
                        question_id=question.question_id,
                        report_id=report.report_id,
                        report_title=report.title,
                        audit_organization=report.audit_organization,
                        state=report.state,
                        publication_date=report.publication_date,
                        original_report_source_url=report.original_report_source_url,
                    )
                    citation_by_report[report.report_id] = citation
                    citations.append(citation)
                citation_ids.append(citation_by_report[report.report_id].citation_id)

            for attempt in attempts_by_question.get(question.question_id, []):
                for evidence in attempt.evidence_items:
                    if quote_count >= max_quotes_total:
                        break
                    citation = citation_by_report.get(evidence.report_id)
                    if citation is None or not evidence.snippet:
                        continue
                    quote_count += 1
                    quote_id = f"q-{quote_count}"
                    quotes.append(
                        QuoteItem(
                            quote_id=quote_id,
                            citation_id=citation.citation_id,
                            question_id=question.question_id,
                            text=evidence.snippet,
                            location_hint=f"source={evidence.source_type};report_id={evidence.report_id}",
                        )
                    )
                    quote_ids.append(quote_id)
                if quote_count >= max_quotes_total:
                    break

            filtered_observations = self.filter_public_observations(question.observations)
            if filtered_observations:
                claim_text = filtered_observations[0]
            elif question.matched_reports:
                top = question.matched_reports[0]
                claim_text = f"{top.title} (report_id={top.report_id}) is relevant to the requested topic."
            else:
                claim_text = f"Findings for {question.question_id} remained limited."
            claim_support.append(
                ClaimSupportItem(
                    claim_id=f"claim-{question.question_id}-1",
                    question_id=question.question_id,
                    claim_text=claim_text,
                    citation_ids=citation_ids,
                    quote_ids=quote_ids,
                )
            )

        # De-duplicate matched reports while preserving score ordering.
        by_id: dict[int, MatchedReportItem] = {}
        for item in matched_reports_out:
            current = by_id.get(item.report_id)
            if current is None or item.relevance_score > current.relevance_score:
                by_id[item.report_id] = item
        matched_reports = sorted(by_id.values(), key=lambda item: item.relevance_score, reverse=True)

        return citations, quotes, claim_support, matched_reports

    @classmethod
    def filter_public_observations(cls, observations: list[str]) -> list[str]:
        filtered: list[str] = []
        for item in observations:
            text_value = (item or "").strip()
            if not text_value:
                continue
            lowered = text_value.lower()
            if any(marker in lowered for marker in cls.PROCEDURAL_MARKERS):
                continue
            filtered.append(text_value)
        return filtered

    @staticmethod
    def _compose_none(*, query: str, limitations: list[str]) -> str:
        limitation_line = limitations[0] if limitations else "No closely related report evidence passed the current relevance threshold."
        return "\n".join(
            [
                "## Executive Summary",
                f"No sufficiently related audit reports were identified for **{query}** within the current Medicaid audit corpus.",
                "",
                "## Key Findings",
                f"- {limitation_line}",
                "",
                "## What State and Agency Sources Say",
                "- The available database did not return report-level evidence above the sparse threshold.",
                "",
                "## Implications",
                "- This result should be treated as a corpus coverage gap for this specific query/filter combination.",
                "",
                "## Recommended Actions",
                "- Try broader query terms, wider date/state filters, or synonyms and rerun.",
                "",
                "## Sources",
                "- No citations available for this run.",
            ]
        )

    @staticmethod
    def _compose_sparse(
        *,
        query: str,
        observations: list[str],
        matched_reports: list[MatchedReportItem],
        citations: list[CitationItem],
    ) -> str:
        report_lines = [
            f"- {item.title} (report_id={item.report_id}, relevance={item.relevance_score:.1f})"
            for item in matched_reports[:3]
        ] or ["- No closely matched report metadata was available."]

        source_lines = [
            f"- {item.report_title} (citation: {item.citation_id})"
            for item in citations[:5]
        ] or ["- Citation coverage is limited for this sparse run."]

        return "\n".join(
            [
                "## Executive Summary",
                f"Available report evidence for **{query}** is limited, so this remains a sparse-evidence response.",
                "",
                "## Key Findings",
                *([f"- {item}" for item in observations[:4]] or ["- Sparse evidence prevented stronger findings."]),
                "",
                "## What State and Agency Sources Say",
                *report_lines,
                "",
                "## Implications",
                "- Observations are low-confidence due to limited relevant report coverage in the corpus.",
                "",
                "## Recommended Actions",
                "- Observations only for sparse mode; no policy recommendations are asserted.",
                "",
                "## Sources",
                *source_lines,
            ]
        )

    @staticmethod
    def _compose_adequate(
        *,
        query: str,
        observations: list[str],
        matched_reports: list[MatchedReportItem],
        citations: list[CitationItem],
    ) -> str:
        report_lines = [
            f"- {item.title} (report_id={item.report_id}, relevance={item.relevance_score:.1f})"
            for item in matched_reports[:6]
        ] or ["- No matched reports were retained in final output."]

        source_lines = [
            f"- {item.report_title} (citation: {item.citation_id})"
            for item in citations[:10]
        ] or ["- No citations available."]

        return "\n".join(
            [
                "## Executive Summary",
                f"Relevant audit reports within the requested scope identify recurring issues related to **{query}**.",
                "",
                "## Key Findings",
                *(
                    [f"- {item}" for item in observations[:8]]
                    or ["- Matched reports provide grounded evidence, but the strongest themes still require tighter synthesis."]
                ),
                "",
                "## What State and Agency Sources Say",
                *report_lines,
                "",
                "## Implications",
                "- Findings are grounded in matched report evidence and should be interpreted within corpus scope.",
                "",
                "## Recommended Actions",
                "- Continue collecting report coverage where state/year gaps appear in matched evidence.",
                "",
                "## Sources",
                *source_lines,
            ]
        )

    @staticmethod
    def _shrink_for_brief(markdown: str) -> str:
        lines = markdown.splitlines()
        out: list[str] = []
        bullets_per_section = 0
        for line in lines:
            if line.startswith("## "):
                bullets_per_section = 0
                out.append(line)
                continue
            if line.startswith("- "):
                if bullets_per_section >= 2:
                    continue
                bullets_per_section += 1
            out.append(line)
        return "\n".join(out)
