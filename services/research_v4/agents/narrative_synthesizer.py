"""Narrative-first synthesizer for research v4."""
from __future__ import annotations

import os
import re

import instructor
from instructor import Mode
from openai import OpenAI
from pydantic import BaseModel, Field

from ..config import ResearchV4Config
from ..json_utils import dumps_json_safe
from ..types import CitationItem, ClaimSupportItem, QuoteItem, SynthesizedReport


class _NarrativeOutput(BaseModel):
    public_report_markdown: str = Field(min_length=60)
    appendix_markdown: str = Field(min_length=20)
    key_findings: list[str] = Field(default_factory=list)
    recommended_actions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class NarrativeReportSynthesizerAgent:
    def __init__(self, config: ResearchV4Config):
        self.config = config

    def synthesize(
        self,
        *,
        query: str,
        report_mode: str,
        verified_subresults: list[dict],
        unresolved_subresults: list[dict],
        citations: list[CitationItem],
        quotes: list[QuoteItem],
        claim_support: list[ClaimSupportItem],
    ) -> SynthesizedReport:
        instructions = (
            "You are NarrativeReportSynthesizerAgent. Write a research memo for Medicaid oversight audiences. "
            "Main report body must avoid SQL/process jargon and avoid confidence/verifier language. "
            "Required body sections exactly: Executive Summary, Key Findings, What State and Agency Sources Say, "
            "Implications, Recommended Actions, Sources. "
            "Appendix must include: Methods and Verification Notes, Confidence Summary, Query Trace IDs. "
            "Citations are mandatory for major findings; quotes are optional and should be used sparingly."
        )

        payload = {
            "query": query,
            "report_mode": report_mode,
            "verified_subresults": verified_subresults,
            "unresolved_subresults": unresolved_subresults,
            "citations": [item.model_dump() for item in citations],
            "quotes": [item.model_dump() for item in quotes],
            "claim_support": [item.model_dump() for item in claim_support],
            "output_schema": _NarrativeOutput.model_json_schema(),
        }

        try:
            from agents import Agent, Runner

            agent = Agent(
                name="NarrativeReportSynthesizerAgent",
                instructions=instructions,
                model=self.config.synthesizer_model,
                output_type=_NarrativeOutput,
            )
            result = Runner.run_sync(agent, input=dumps_json_safe(payload))
            output = result.final_output
            if not isinstance(output, _NarrativeOutput):
                raise RuntimeError("Narrative synthesizer did not return valid output")
        except Exception:
            client = instructor.patch(OpenAI(api_key=os.environ.get("OPENAI_API_KEY")), mode=Mode.TOOLS)
            output = client.chat.completions.create(
                model=self.config.synthesizer_model,
                response_model=_NarrativeOutput,
                messages=[
                    {"role": "system", "content": instructions},
                    {"role": "user", "content": dumps_json_safe(payload)},
                ],
            )

        public_report = self._sanitize_public_body(output.public_report_markdown)
        public_report = self._ensure_required_sections(public_report)
        claim_support_adjusted = self._enforce_citation_backing(output.key_findings, claim_support)
        if not output.key_findings:
            output.key_findings = [item.claim_text for item in claim_support_adjusted if item.claim_text][:3]

        return SynthesizedReport(
            report_markdown=public_report,
            public_report_markdown=public_report,
            appendix_markdown=output.appendix_markdown,
            key_findings=output.key_findings,
            recommended_actions=output.recommended_actions,
            limitations=output.limitations,
            citations=citations,
            quotes=quotes,
            claim_support=claim_support_adjusted,
        )

    @staticmethod
    def _sanitize_public_body(markdown: str) -> str:
        cleaned = markdown
        blocked_terms = [
            "confidence",
            "verifier",
            "attempt_id",
            "attempt id",
            "sql",
        ]
        for term in blocked_terms:
            cleaned = re.sub(rf"\b{re.escape(term)}\b", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        return cleaned.strip()

    @staticmethod
    def _ensure_required_sections(markdown: str) -> str:
        required = [
            "## Executive Summary",
            "## Key Findings",
            "## What State and Agency Sources Say",
            "## Implications",
            "## Recommended Actions",
            "## Sources",
        ]
        out = markdown.strip()
        for section in required:
            if section.lower() not in out.lower():
                out += f"\n\n{section}\n\n- Evidence was limited for this section in the current run."
        return out

    @staticmethod
    def _enforce_citation_backing(
        key_findings: list[str],
        claim_support: list[ClaimSupportItem],
    ) -> list[ClaimSupportItem]:
        if not key_findings:
            return claim_support

        by_subq = {item.subquestion_id: item for item in claim_support}
        if all(item.citation_ids for item in claim_support):
            return claim_support

        updated: list[ClaimSupportItem] = []
        for index, finding in enumerate(key_findings, start=1):
            source = claim_support[index - 1] if (index - 1) < len(claim_support) else None
            if source is None:
                subq_id = f"Q{index}"
                source = by_subq.get(
                    subq_id,
                    ClaimSupportItem(
                        claim_id=f"claim-{subq_id}-{index}",
                        subquestion_id=subq_id,
                        claim_text=finding,
                        citation_ids=[],
                        quote_ids=[],
                    ),
                )
            claim_text = source.claim_text
            if not source.citation_ids:
                claim_text = f"Preliminary finding: {finding} (insufficient citation coverage in this run)."

            updated.append(
                ClaimSupportItem(
                    claim_id=source.claim_id,
                    subquestion_id=source.subquestion_id,
                    claim_text=claim_text,
                    citation_ids=source.citation_ids,
                    quote_ids=source.quote_ids,
                )
            )
        return updated
