"""Analyst Agent implementation."""
from __future__ import annotations

import os
import re

import instructor
from instructor import Mode
from openai import OpenAI
from pydantic import BaseModel, Field

from ...config import ResearchV6Config
from ...json_utils import dumps_json_safe


class _AnalystOutput(BaseModel):
    observations: list[str] = Field(default_factory=list, min_length=2, max_length=5)


class AnalystAgent:
    def __init__(self, *, config: ResearchV6Config, system_prompt: str):
        self.config = config
        self.system_prompt = system_prompt

    def analyze(self, *, results_markdown: str, task_context: str) -> str:
        if not self.config.force_fallback_logic:
            llm_out = self._analyze_with_llm(results_markdown=results_markdown, task_context=task_context)
            if llm_out:
                return llm_out
        return self._fallback_analysis(results_markdown=results_markdown, task_context=task_context)

    def _analyze_with_llm(self, *, results_markdown: str, task_context: str) -> str | None:
        if not os.environ.get("OPENAI_API_KEY"):
            return None
        payload = {
            "task_context": task_context,
            "results_markdown": results_markdown,
            "rules": [
                "Return 2-5 observations.",
                "Focus on what data shows and Medicaid audit significance.",
                "Mention sparsity/limitations when evidence is weak.",
            ],
            "output_schema": _AnalystOutput.model_json_schema(),
        }
        try:
            from agents import Agent, Runner

            agent = Agent(
                name="AnalystAgent",
                instructions=self.system_prompt,
                model=self.config.analyst_model,
                output_type=_AnalystOutput,
            )
            result = Runner.run_sync(agent, input=dumps_json_safe(payload))
            output = result.final_output
            if isinstance(output, _AnalystOutput):
                return "\n".join(f"- {item}" for item in output.observations)
        except Exception:
            pass

        try:
            client = instructor.patch(OpenAI(api_key=os.environ.get("OPENAI_API_KEY")), mode=Mode.TOOLS)
            output = client.chat.completions.create(
                model=self.config.analyst_model,
                response_model=_AnalystOutput,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": dumps_json_safe(payload)},
                ],
            )
            return "\n".join(f"- {item}" for item in output.observations)
        except Exception:
            return None

    @staticmethod
    def _fallback_analysis(*, results_markdown: str, task_context: str) -> str:
        rows = re.findall(r"^\|", results_markdown, flags=re.MULTILINE)
        approximate_rows = max(len(rows) - 2, 0)
        observations = [
            f"Task context: {task_context}",
            f"Retrieved approximately {approximate_rows} tabular row(s) for this task.",
        ]
        lowered = f"{task_context} {results_markdown}".lower()
        if "severity" in lowered:
            observations.append("Severity-linked evidence appears in this result set and should be prioritized in synthesis.")
        if "state" in lowered:
            observations.append("State-level fields are present, enabling cross-state pattern checks where row coverage allows.")
        if approximate_rows == 0:
            observations.append("No substantial result rows were available; conclusions for this task should remain limited.")
        return "\n".join(f"- {item}" for item in observations[:5])
