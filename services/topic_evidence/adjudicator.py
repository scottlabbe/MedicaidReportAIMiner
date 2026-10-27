"""Second-pass LLM adjudication for disputed topic proposals."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import instructor
from instructor import Mode
from openai import OpenAI

from .schemas import AdjudicationOutput
from .validation import REPORT_FIELD_MAP


ADJUDICATOR_PROMPT_PATH = Path(__file__).with_name("prompt_adjudicator_v1.txt")
ADJUDICATOR_PROMPT_VERSION = "topic-adjudicator-prompt/1"
DEFAULT_ADJUDICATOR_MODEL = "gpt-5-mini"


@dataclass(frozen=True)
class AdjudicationResult:
    decision: str
    rationale: str
    evidence_tokens: tuple[str, ...]


def evidence_token(evidence) -> str:
    if evidence.source_type == "report_metadata":
        return f"report_metadata:{evidence.field_name}"
    return f"{evidence.source_type}:{evidence.source_uid}"


def resolve_evidence_tokens(evidence_items, content: dict) -> tuple[str, ...] | None:
    """Resolve adjudicator citations against the immutable input, or None.

    The uid or field name is the citation key. Hashes are canonicalized from
    the payload rather than trusted from the model: report metadata hashes are
    not present in the classifier input at all, so the model cannot copy them,
    and a faithful citation must not fail on an unknowable hash. Citations to
    content the report does not own still invalidate the adjudication.
    """
    findings = {item["sourceUid"] for item in content.get("findings", [])}
    recommendations = {
        item["sourceUid"] for item in content.get("recommendations", [])
    }
    report_fields = content.get("report", {})
    tokens: list[str] = []
    for evidence in evidence_items:
        if evidence.source_type == "finding":
            if str(evidence.source_uid) not in findings:
                return None
        elif evidence.source_type == "recommendation":
            if str(evidence.source_uid) not in recommendations:
                return None
        else:
            value = report_fields.get(REPORT_FIELD_MAP[evidence.field_name])
            if not isinstance(value, str) or not value.strip():
                return None
        tokens.append(evidence_token(evidence))
    return tuple(dict.fromkeys(tokens))


class TopicAdjudicator:
    def __init__(self, model: str = DEFAULT_ADJUDICATOR_MODEL, api_key: str | None = None):
        resolved_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not resolved_key:
            raise ValueError("OPENAI_API_KEY is required for topic adjudication")
        self.model = model
        self.prompt = ADJUDICATOR_PROMPT_PATH.read_text(encoding="utf-8")
        self.client = instructor.patch(OpenAI(api_key=resolved_key), mode=Mode.TOOLS)

    def adjudicate(self, classifier_input, proposal) -> AdjudicationResult | None:
        """Resolve one disputed proposal to include-with-evidence or exclude.

        Returns None when the adjudicator cannot produce a valid decision, in
        which case the caller applies the default-exclude policy.
        """
        payload = classifier_input.payload
        topic_definition = next(
            (
                topic
                for topic in payload["taxonomy"].get("topics", [])
                if topic["key"] == proposal.topic_key
            ),
            None,
        )
        if topic_definition is None:
            return None
        request = {
            "topic": topic_definition,
            "firstPassProposal": {
                "state": proposal.proposed_state,
                "rationale": proposal.model_rationale,
                "confidence": proposal.model_confidence,
                "validationErrors": proposal.validation_errors,
            },
            "content": payload["content"],
        }
        try:
            output: AdjudicationOutput = self.client.chat.completions.create(
                model=self.model,
                response_model=AdjudicationOutput,
                max_retries=2,
                messages=[
                    {"role": "system", "content": self.prompt},
                    {
                        "role": "user",
                        "content": json.dumps(
                            request, ensure_ascii=False, sort_keys=True
                        ),
                    },
                ],
            )
        except Exception:
            return None
        if output.decision == "include":
            tokens = resolve_evidence_tokens(output.evidence, payload["content"])
            if tokens is None or not tokens:
                return None
        else:
            tokens = ()
        return AdjudicationResult(
            decision=output.decision,
            rationale=output.rationale,
            evidence_tokens=tokens,
        )
