"""Report Compiler Agent implementation."""
from __future__ import annotations

import os

import instructor
from instructor import Mode
from openai import OpenAI
from pydantic import BaseModel, Field

from ...config import ResearchV6Config
from ...json_utils import dumps_json_safe


class _ReportOutput(BaseModel):
    report_markdown: str = Field(min_length=120)


class ReportCompilerAgent:
    def __init__(self, *, config: ResearchV6Config, system_prompt: str):
        self.config = config
        self.system_prompt = system_prompt

    def compile_report(self, *, question: str, research_plan_markdown: str, findings_markdown: str) -> str:
        if not self.config.force_fallback_logic:
            llm_report = self._compile_with_llm(
                question=question,
                research_plan_markdown=research_plan_markdown,
                findings_markdown=findings_markdown,
            )
            if llm_report:
                return llm_report
        return self._fallback_report(
            question=question,
            research_plan_markdown=research_plan_markdown,
            findings_markdown=findings_markdown,
        )

    def _compile_with_llm(
        self,
        *,
        question: str,
        research_plan_markdown: str,
        findings_markdown: str,
    ) -> str | None:
        if not os.environ.get("OPENAI_API_KEY"):
            return None
        payload = {
            "question": question,
            "research_plan_markdown": research_plan_markdown,
            "findings_markdown": findings_markdown,
            "output_schema": _ReportOutput.model_json_schema(),
        }
        try:
            from agents import Agent, Runner

            agent = Agent(
                name="ReportCompilerAgent",
                instructions=self.system_prompt,
                model=self.config.report_model,
                output_type=_ReportOutput,
            )
            result = Runner.run_sync(agent, input=dumps_json_safe(payload))
            output = result.final_output
            if isinstance(output, _ReportOutput):
                return output.report_markdown
        except Exception:
            pass

        try:
            client = instructor.patch(OpenAI(api_key=os.environ.get("OPENAI_API_KEY")), mode=Mode.TOOLS)
            output = client.chat.completions.create(
                model=self.config.report_model,
                response_model=_ReportOutput,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": dumps_json_safe(payload)},
                ],
            )
            return output.report_markdown
        except Exception:
            return None

    @staticmethod
    def _fallback_report(*, question: str, research_plan_markdown: str, findings_markdown: str) -> str:
        return (
            f"# Medicaid Audit Research Report\n\n"
            f"## Executive Summary\n\n"
            f"This report addresses the question: {question}. Findings below summarize grounded evidence collected from the Medicaid Audit Intelligence database.\n\n"
            f"## Key Findings\n\n"
            f"{findings_markdown.strip() or '_No findings were captured._'}\n\n"
            f"## Supporting Data\n\n"
            "Supporting query outputs are embedded in findings entries.\n\n"
            "## Limitations and Caveats\n\n"
            "- Evidence is limited to active reports in the current corpus.\n"
            "## Methodology Note\n\n"
            "The report was prepared by an AI agent, a planning phase decomposed the question into tasks, the SQL Agent retrieved evidence, and it was analyzed and and compiled into this report.\n\n"
            "## Research Plan Snapshot\n\n"
            f"{research_plan_markdown.strip()}"
        )
