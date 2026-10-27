"""Structured classifier output for overlapping reviewed topics."""

from __future__ import annotations

from typing import Annotated, Literal, Union
from uuid import UUID

from pydantic import BaseModel, Field, field_validator, model_validator


class FindingEvidence(BaseModel):
    source_type: Literal["finding"] = "finding"
    source_uid: UUID
    text_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    explanation: str = Field(min_length=1, max_length=1000)
    rank: int = Field(ge=1)


class RecommendationEvidence(BaseModel):
    source_type: Literal["recommendation"] = "recommendation"
    source_uid: UUID
    text_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    explanation: str = Field(min_length=1, max_length=1000)
    rank: int = Field(ge=1)


class ReportMetadataEvidence(BaseModel):
    source_type: Literal["report_metadata"] = "report_metadata"
    field_name: Literal[
        "report_title",
        "audit_organization",
        "audit_scope",
        "overall_conclusion",
        "potential_objective_summary",
    ]
    value_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    explanation: str = Field(min_length=1, max_length=1000)
    rank: int = Field(ge=1)


Evidence = Annotated[
    Union[FindingEvidence, RecommendationEvidence, ReportMetadataEvidence],
    Field(discriminator="source_type"),
]


class TopicClassification(BaseModel):
    topic_key: str = Field(min_length=1, max_length=80)
    decision: Literal["include", "exclude", "uncertain"]
    rationale: str = Field(min_length=1, max_length=2000)
    confidence: float | None = Field(default=None, ge=0, le=1)
    evidence: list[Evidence] = Field(default_factory=list, max_length=20)

    @model_validator(mode="after")
    def validate_included_evidence(self):
        if self.decision == "include" and not self.evidence:
            raise ValueError("Included topics require at least one evidence item")
        ranks = [item.rank for item in self.evidence]
        if len(ranks) != len(set(ranks)):
            raise ValueError("Evidence ranks must be unique within a topic")
        return self


class AdjudicationOutput(BaseModel):
    schema_version: Literal["topic-adjudication/1"] = "topic-adjudication/1"
    decision: Literal["include", "exclude"]
    rationale: str = Field(min_length=1, max_length=2000)
    evidence: list[Evidence] = Field(default_factory=list, max_length=20)

    @model_validator(mode="after")
    def validate_included_evidence(self):
        if self.decision == "include" and not self.evidence:
            raise ValueError("An include adjudication requires at least one evidence item")
        ranks = [item.rank for item in self.evidence]
        if len(ranks) != len(set(ranks)):
            raise ValueError("Evidence ranks must be unique")
        return self


class ClassificationOutput(BaseModel):
    schema_version: Literal["topic-proposal/1"] = "topic-proposal/1"
    topics: list[TopicClassification]

    @field_validator("topics")
    @classmethod
    def validate_unique_topic_keys(
        cls, value: list[TopicClassification]
    ) -> list[TopicClassification]:
        keys = [item.topic_key for item in value]
        if len(keys) != len(set(keys)):
            raise ValueError("Duplicate topic_key values")
        return value
