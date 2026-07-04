"""Synthesis agent that builds cited answers from evidence only."""
from __future__ import annotations

import os
from typing import Any

import instructor
from instructor import Mode
from openai import OpenAI
from pydantic import BaseModel, Field

from ..json_utils import dumps_json_safe
from ..types import Citation, EvidenceItem, FinalAnswer, ResearchPlan, ResearchRequest


DEFAULT_MODEL = os.environ.get("RESEARCH_AGENT_V3_MODEL", "gpt-5-mini")


class Claim(BaseModel):
    claim_id: str
    text: str = Field(min_length=3)
    evidence_ids: list[str] = Field(default_factory=list)
    support_level: str = Field(default="direct")


class SynthesisOutput(BaseModel):
    answer_markdown: str = Field(min_length=5)
    key_findings: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    follow_up_questions: list[str] = Field(default_factory=list)
    claims: list[Claim] = Field(default_factory=list)


class SynthesisAgent:
    def __init__(self, model: str = DEFAULT_MODEL):
        self.model = model
        self.client = instructor.patch(
            OpenAI(api_key=os.environ.get("OPENAI_API_KEY")),
            mode=Mode.TOOLS,
        )

    def synthesize(
        self,
        request: ResearchRequest,
        plan: ResearchPlan,
        evidence: list[EvidenceItem],
    ) -> FinalAnswer:
        output = self._synthesize_with_agents_sdk(request, plan, evidence)
        if output is None:
            output = self._synthesize_with_instructor(request, plan, evidence)

        citations: list[Citation] = []
        for claim in output.claims:
            for evidence_id in claim.evidence_ids:
                citations.append(
                    Citation(
                        claim_id=claim.claim_id,
                        evidence_id=evidence_id,
                        support_level="inferred" if claim.support_level == "inferred" else "direct",
                    )
                )

        return FinalAnswer(
            answer_markdown=output.answer_markdown,
            key_findings=output.key_findings,
            citations=citations,
            limitations=output.limitations,
            follow_up_questions=output.follow_up_questions,
        )

    def _synthesize_with_agents_sdk(
        self,
        request: ResearchRequest,
        plan: ResearchPlan,
        evidence: list[EvidenceItem],
    ) -> SynthesisOutput | None:
        try:
            from agents import Agent, Runner
        except Exception:
            return None

        instructions = (
            "You are SynthesisAgent. Use only provided evidence. "
            "Every substantial claim must include evidence_ids. "
            "If evidence is sparse, be explicit about limitations."
        )
        payload = {
            "request": request.model_dump(),
            "plan": plan.model_dump(),
            "evidence": [item.model_dump() for item in evidence],
            "output_schema": SynthesisOutput.model_json_schema(),
        }

        agent = Agent(
            name="SynthesisAgent",
            model=self.model,
            instructions=instructions,
            output_type=SynthesisOutput,
        )
        result = Runner.run_sync(agent, input=dumps_json_safe(payload, ensure_ascii=True))
        output = result.final_output
        if not isinstance(output, SynthesisOutput):
            return None
        return output

    def _synthesize_with_instructor(
        self,
        request: ResearchRequest,
        plan: ResearchPlan,
        evidence: list[EvidenceItem],
    ) -> SynthesisOutput:
        system_prompt = (
            "You are SynthesisAgent for Medicaid audit analytics. "
            "Use only provided evidence rows and metadata. "
            "Do not invent report facts, numbers, or legal conclusions."
        )
        payload = {
            "request": request.model_dump(),
            "plan": plan.model_dump(),
            "evidence": [item.model_dump() for item in evidence],
            "rules": [
                "Include concise markdown answer.",
                "Every claim requires claim_id and evidence_ids.",
                "When evidence has row_count=0, include limitation.",
            ],
        }

        return self.client.chat.completions.create(
            model=self.model,
            response_model=SynthesisOutput,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": dumps_json_safe(payload, ensure_ascii=True)},
            ],
        )
