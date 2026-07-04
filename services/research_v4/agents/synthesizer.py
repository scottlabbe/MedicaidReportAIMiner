"""ReportSynthesizerAgent for v4."""
from __future__ import annotations

import os

import instructor
from instructor import Mode
from openai import OpenAI
from pydantic import BaseModel, Field

from ..config import ResearchV4Config
from ..json_utils import dumps_json_safe
from ..types import SynthesizedReport


class _SynthOutput(BaseModel):
    report_markdown: str = Field(min_length=30)
    key_findings: list[str] = Field(default_factory=list)
    recommended_actions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class ReportSynthesizerAgent:
    def __init__(self, config: ResearchV4Config):
        self.config = config

    def synthesize(
        self,
        *,
        query: str,
        report_mode: str,
        verified_subresults: list[dict],
        unresolved_subresults: list[dict],
    ) -> SynthesizedReport:
        instructions = (
            "You are ReportSynthesizerAgent. Create a markdown report for Medicaid program administration and oversight. "
            "Use only provided verified evidence. "
            "Required sections: Executive Summary, Key Findings, Evidence, Recommended Actions, "
            "Role-Specific Actions (State Oversight, MCO Operations, Fraud Team, Policy Team), "
            "Limitations and Confidence, Appendix: Query Trace. "
            "Every non-trivial claim must include confidence and subquestion reference."
        )

        payload = {
            "query": query,
            "report_mode": report_mode,
            "verified_subresults": verified_subresults,
            "unresolved_subresults": unresolved_subresults,
            "output_schema": _SynthOutput.model_json_schema(),
            "rules": [
                "If report_mode=brief, keep each section concise but do not remove required sections.",
                "If report_mode=deep, provide richer diagnostics and explicit caveats.",
            ],
        }

        try:
            from agents import Agent, Runner
            agent = Agent(
                name="ReportSynthesizerAgent",
                instructions=instructions,
                model=self.config.synthesizer_model,
                output_type=_SynthOutput,
            )
            result = Runner.run_sync(agent, input=dumps_json_safe(payload))
            output = result.final_output
            if not isinstance(output, _SynthOutput):
                raise RuntimeError("Synthesizer did not return valid output")
        except Exception:
            client = instructor.patch(OpenAI(api_key=os.environ.get("OPENAI_API_KEY")), mode=Mode.TOOLS)
            output = client.chat.completions.create(
                model=self.config.synthesizer_model,
                response_model=_SynthOutput,
                messages=[
                    {"role": "system", "content": instructions},
                    {"role": "user", "content": dumps_json_safe(payload)},
                ],
            )

        return SynthesizedReport(**output.model_dump())
