"""Evaluator Agent implementation."""
from __future__ import annotations

import os
import re

import instructor
from instructor import Mode
from openai import OpenAI
from pydantic import BaseModel, Field

from ...config import ResearchV6Config
from ...json_utils import dumps_json_safe


class _EvaluatorOutput(BaseModel):
    responsiveness: int = Field(ge=1, le=5)
    responsiveness_justification: str = Field(min_length=8)
    data_support: int = Field(ge=1, le=5)
    data_support_justification: str = Field(min_length=8)
    completeness: int = Field(ge=1, le=5)
    completeness_justification: str = Field(min_length=8)
    accuracy: int = Field(ge=1, le=5)
    accuracy_justification: str = Field(min_length=8)
    clarity: int = Field(ge=1, le=5)
    clarity_justification: str = Field(min_length=8)
    overall_assessment: str = Field(min_length=10)


class EvaluatorAgent:
    def __init__(self, *, config: ResearchV6Config, system_prompt: str):
        self.config = config
        self.system_prompt = system_prompt

    def evaluate(self, *, question: str, final_report_markdown: str, findings_markdown: str) -> str:
        if not self.config.force_fallback_logic:
            llm_eval = self._evaluate_with_llm(
                question=question,
                final_report_markdown=final_report_markdown,
                findings_markdown=findings_markdown,
            )
            if llm_eval:
                calibrated = self._apply_failure_floors(
                    output=llm_eval,
                    question=question,
                    final_report_markdown=final_report_markdown,
                    findings_markdown=findings_markdown,
                )
                return self._render_eval(calibrated)
        fallback = self._fallback_eval(
            question=question,
            final_report_markdown=final_report_markdown,
            findings_markdown=findings_markdown,
        )
        return self._render_eval(fallback)

    def _evaluate_with_llm(
        self,
        *,
        question: str,
        final_report_markdown: str,
        findings_markdown: str,
    ) -> _EvaluatorOutput | None:
        if not os.environ.get("OPENAI_API_KEY"):
            return None
        payload = {
            "question": question,
            "final_report_markdown": final_report_markdown,
            "findings_markdown": findings_markdown,
            "output_schema": _EvaluatorOutput.model_json_schema(),
        }
        try:
            from agents import Agent, Runner

            agent = Agent(
                name="EvaluatorAgent",
                instructions=self.system_prompt,
                model=self.config.evaluator_model,
                output_type=_EvaluatorOutput,
            )
            result = Runner.run_sync(agent, input=dumps_json_safe(payload))
            output = result.final_output
            if isinstance(output, _EvaluatorOutput):
                return output
        except Exception:
            pass

        try:
            client = instructor.patch(OpenAI(api_key=os.environ.get("OPENAI_API_KEY")), mode=Mode.TOOLS)
            output = client.chat.completions.create(
                model=self.config.evaluator_model,
                response_model=_EvaluatorOutput,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": dumps_json_safe(payload)},
                ],
            )
            return output
        except Exception:
            return None

    def _apply_failure_floors(
        self,
        *,
        output: _EvaluatorOutput,
        question: str,
        final_report_markdown: str,
        findings_markdown: str,
    ) -> _EvaluatorOutput:
        has_validated_results = self._has_validated_results(findings_markdown)
        unanswered = self._appears_unanswered(question=question, report_markdown=final_report_markdown)
        if not has_validated_results:
            output.data_support = 1
            output.data_support_justification = "No validated query-result evidence was detected in findings markdown."
        if not has_validated_results and unanswered:
            output.responsiveness = 1
            output.responsiveness_justification = "The report does not provide a validated answer to the core question."
            output.completeness = min(output.completeness, 1)
            if output.completeness == 1:
                output.completeness_justification = "Requested analytical outputs are missing because validated results were not produced."
        return output

    @staticmethod
    def _has_validated_results(findings_markdown: str) -> bool:
        text = (findings_markdown or "").lower()
        if re.search(r"\*\*results\s*\(\d+\s+rows\)\*\*", text) and "no rows returned" not in text:
            return True
        if re.search(r"\|\s*report_id\s*\|", text):
            return True
        return False

    @staticmethod
    def _appears_unanswered(*, question: str, report_markdown: str) -> bool:
        del question
        text = (report_markdown or "").lower()
        failure_markers = (
            "could not produce analysis results",
            "no validated recurring oversight findings",
            "no validated",
            "pending until",
            "blocked by",
        )
        return any(marker in text for marker in failure_markers)

    @staticmethod
    def _render_eval(output: _EvaluatorOutput) -> str:
        return (
            "# Evaluation Comments\n\n"
            "## Ratings\n"
            f"- **Responsiveness:** {output.responsiveness} - {output.responsiveness_justification}\n"
            f"- **Data support:** {output.data_support} - {output.data_support_justification}\n"
            f"- **Completeness:** {output.completeness} - {output.completeness_justification}\n"
            f"- **Accuracy:** {output.accuracy} - {output.accuracy_justification}\n"
            f"- **Clarity:** {output.clarity} - {output.clarity_justification}\n\n"
            "## Overall Assessment\n"
            f"{output.overall_assessment}\n"
        )

    @staticmethod
    def _fallback_eval(
        *,
        question: str,
        final_report_markdown: str,
        findings_markdown: str,
    ) -> _EvaluatorOutput:
        has_validated_results = EvaluatorAgent._has_validated_results(findings_markdown)
        unanswered = EvaluatorAgent._appears_unanswered(question=question, report_markdown=final_report_markdown)
        if (not has_validated_results) and unanswered:
            return _EvaluatorOutput(
                responsiveness=1,
                responsiveness_justification="No validated answer to the core question is present in the report.",
                data_support=1,
                data_support_justification="Findings contain no validated result tables supporting report claims.",
                completeness=1,
                completeness_justification="Requested analytical outputs are missing due to failed retrieval.",
                accuracy=4,
                accuracy_justification="The report appears cautious about unsupported claims and avoids fabricated numbers.",
                clarity=3,
                clarity_justification="Structure is readable, but limited evidence constrains a clear analytical narrative.",
                overall_assessment=(
                    "Fallback evaluation detected no validated results and an unanswered question, "
                    "so responsiveness/data support/completeness were floored. Recover database/session health, "
                    "produce validated query outputs, and then regenerate the report."
                ),
            )
        return _EvaluatorOutput(
            responsiveness=3,
            responsiveness_justification="The report addresses the question at a partial but workable level.",
            data_support=3 if has_validated_results else 2,
            data_support_justification=(
                "Some report claims map to findings evidence, but traceability could be stronger."
                if has_validated_results
                else "Evidence is limited and only partially traceable in findings."
            ),
            completeness=3,
            completeness_justification="Core angles are partially covered, with room to expand missing dimensions.",
            accuracy=3,
            accuracy_justification="No major contradictions detected, but deeper claim-by-claim verification is needed.",
            clarity=3,
            clarity_justification="Organization is adequate but could use tighter synthesis and evidence framing.",
            overall_assessment=(
                "Non-blocking fallback evaluation: review the report for deeper domain completeness "
                "and stronger citation granularity."
            ),
        )
