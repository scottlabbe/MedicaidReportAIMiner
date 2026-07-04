"""AnswerVerifierAgent for v4 subquestion outputs."""
from __future__ import annotations

import os

import instructor
from instructor import Mode
from openai import OpenAI
from pydantic import BaseModel, Field

from ..config import ResearchV4Config
from ..json_utils import dumps_json_safe
from ..types import VerifierResult


class _VerifierOutput(BaseModel):
    relevance: float = Field(ge=0, le=1)
    completeness: float = Field(ge=0, le=1)
    data_quality: float = Field(ge=0, le=1)
    consistency: float = Field(ge=0, le=1)
    rationale: str
    missing_evidence: list[str] = Field(default_factory=list)


class AnswerVerifierAgent:
    def __init__(self, config: ResearchV4Config):
        self.config = config

    def verify(self, *, subquestion: dict, attempts: list[dict], evidence_summary: str) -> VerifierResult:
        instructions = (
            "You are AnswerVerifierAgent. Determine whether the SQL evidence answers the sub-question. "
            "Score relevance, completeness, data_quality, and consistency from 0 to 1. "
            "Reject when evidence is sparse, contradictory, or off-target."
        )
        payload = {
            "subquestion": subquestion,
            "attempts": attempts,
            "evidence_summary": evidence_summary,
            "output_schema": _VerifierOutput.model_json_schema(),
        }

        try:
            from agents import Agent, Runner
            agent = Agent(
                name="AnswerVerifierAgent",
                instructions=instructions,
                model=self.config.verifier_model,
                output_type=_VerifierOutput,
            )
            result = Runner.run_sync(agent, input=dumps_json_safe(payload))
            output = result.final_output
            if not isinstance(output, _VerifierOutput):
                raise RuntimeError("Verifier did not return valid output")
        except Exception:
            client = instructor.patch(OpenAI(api_key=os.environ.get("OPENAI_API_KEY")), mode=Mode.TOOLS)
            output = client.chat.completions.create(
                model=self.config.verifier_model,
                response_model=_VerifierOutput,
                messages=[
                    {"role": "system", "content": instructions},
                    {"role": "user", "content": dumps_json_safe(payload)},
                ],
            )

        confidence = (
            0.35 * output.relevance
            + 0.30 * output.completeness
            + 0.20 * output.data_quality
            + 0.15 * output.consistency
        )
        approved = confidence >= self.config.min_answer_confidence and all(
            score >= 0.45
            for score in [output.relevance, output.completeness, output.data_quality, output.consistency]
        )

        return VerifierResult(
            approved=approved,
            confidence=round(confidence, 4),
            rubric={
                "relevance": output.relevance,
                "completeness": output.completeness,
                "data_quality": output.data_quality,
                "consistency": output.consistency,
            },
            rationale=output.rationale,
            missing_evidence=output.missing_evidence,
        )
