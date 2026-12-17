"""Structured extraction contract for source and subject jurisdictions."""

from __future__ import annotations

from typing import Any, Literal, Mapping, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

from .constants import CANONICAL_JURISDICTION_CODES


_VALID_SCOPE_TYPES = {
    "single_jurisdiction",
    "multi_jurisdiction",
    "national",
    "unknown",
}
_VALID_RELATIONSHIPS = {
    "primary_subject",
    "included_in_scope",
    "case_study",
}
_VALID_EVIDENCE_SOURCES = {
    "report_title",
    "audit_objective",
    "audit_scope",
    "source_metadata",
    "source_document",
}
_RELATIONSHIP_PRIORITY = {
    "case_study": 1,
    "included_in_scope": 2,
    "primary_subject": 3,
}


def normalize_extraction_jurisdiction_payload(value: Any) -> Any:
    """Repair a best-effort AI proposal before strict jurisdiction validation.

    The strict models below remain the publication contract. This adapter is intended
    only for untrusted extraction output, where dropping an invalid proposal is safer
    than discarding an otherwise useful report extraction.
    """
    if not isinstance(value, Mapping):
        return value

    payload = dict(value)

    source_code = payload.get("source_jurisdiction_code")
    if isinstance(source_code, str):
        source_code = source_code.strip().upper()
    if source_code not in CANONICAL_JURISDICTION_CODES:
        source_code = None
    payload["source_jurisdiction_code"] = source_code

    scope_type = payload.get("jurisdiction_scope_type", "unknown")
    if scope_type not in _VALID_SCOPE_TYPES:
        scope_type = "unknown"

    raw_subjects = payload.get("subject_jurisdictions")
    if not isinstance(raw_subjects, list):
        raw_subjects = []

    subjects_by_code: dict[str, dict[str, str]] = {}
    code_order: list[str] = []
    for raw_subject in raw_subjects:
        if hasattr(raw_subject, "model_dump"):
            raw_subject = raw_subject.model_dump()
        if not isinstance(raw_subject, Mapping):
            continue

        code = raw_subject.get("code")
        relationship = raw_subject.get("relationship")
        evidence_source = raw_subject.get("evidence_source")
        evidence_snapshot = raw_subject.get("evidence_snapshot")

        if not isinstance(code, str):
            continue
        code = code.strip().upper()
        if code not in CANONICAL_JURISDICTION_CODES or code == "US":
            continue
        if relationship not in _VALID_RELATIONSHIPS:
            continue
        if evidence_source not in _VALID_EVIDENCE_SOURCES:
            continue
        if not isinstance(evidence_snapshot, str):
            continue
        evidence_snapshot = " ".join(evidence_snapshot.split())
        if not evidence_snapshot:
            continue

        subject = {
            "code": code,
            "relationship": relationship,
            "evidence_source": evidence_source,
            "evidence_snapshot": evidence_snapshot,
        }
        existing = subjects_by_code.get(code)
        if existing is None:
            subjects_by_code[code] = subject
            code_order.append(code)
        elif _RELATIONSHIP_PRIORITY[relationship] > _RELATIONSHIP_PRIORITY[
            existing["relationship"]
        ]:
            subjects_by_code[code] = subject

    subjects = [subjects_by_code[code] for code in code_order]

    primary_seen = False
    for subject in subjects:
        if subject["relationship"] != "primary_subject":
            continue
        if primary_seen:
            subject["relationship"] = "included_in_scope"
        else:
            primary_seen = True

    public_subjects = [
        subject
        for subject in subjects
        if subject["relationship"] in {"primary_subject", "included_in_scope"}
    ]
    if scope_type == "single_jurisdiction":
        if len(public_subjects) == 1:
            public_subjects[0]["relationship"] = "primary_subject"
        else:
            scope_type = "unknown"
    elif scope_type == "multi_jurisdiction" and len(public_subjects) < 2:
        scope_type = "unknown"
    elif scope_type == "national":
        subjects = [
            subject for subject in subjects if subject["relationship"] == "case_study"
        ]

    payload["jurisdiction_scope_type"] = scope_type
    payload["subject_jurisdictions"] = subjects
    return payload


class SubjectJurisdictionData(BaseModel):
    code: str = Field(
        ...,
        description="Canonical two-letter jurisdiction code explicitly examined by the report.",
    )
    relationship: Literal[
        "primary_subject", "included_in_scope", "case_study"
    ] = Field(..., description="How the report substantively examines this jurisdiction.")
    evidence_source: Literal[
        "report_title",
        "audit_objective",
        "audit_scope",
        "source_metadata",
        "source_document",
    ]
    evidence_snapshot: str = Field(
        ...,
        min_length=1,
        description="Exact supporting text from the selected evidence source.",
    )

    @field_validator("code")
    @classmethod
    def validate_code(cls, value: str) -> str:
        code = value.strip().upper()
        if code not in CANONICAL_JURISDICTION_CODES or code == "US":
            raise ValueError("Subject jurisdiction must be a canonical state, district, or territory")
        return code

    @field_validator("evidence_snapshot")
    @classmethod
    def validate_evidence(cls, value: str) -> str:
        cleaned = " ".join(value.split())
        if not cleaned:
            raise ValueError("Jurisdiction evidence may not be empty")
        return cleaned


class JurisdictionExtractionFields(BaseModel):
    source_jurisdiction_code: Optional[str] = Field(
        None,
        description=(
            "Jurisdiction of the publishing or commissioning authority. Use US for "
            "HHS OIG, CMS, or GAO. Leave null rather than guessing."
        ),
    )
    jurisdiction_scope_type: Literal[
        "single_jurisdiction", "multi_jurisdiction", "national", "unknown"
    ] = "unknown"
    subject_jurisdictions: list[SubjectJurisdictionData] = Field(default_factory=list)

    @field_validator("source_jurisdiction_code")
    @classmethod
    def validate_source_code(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        code = value.strip().upper()
        if code not in CANONICAL_JURISDICTION_CODES:
            raise ValueError("Source jurisdiction code is not canonical")
        return code

    @model_validator(mode="after")
    def validate_scope_and_subjects(self):
        codes = [item.code for item in self.subject_jurisdictions]
        if len(codes) != len(set(codes)):
            raise ValueError("Duplicate subject jurisdiction codes are not allowed")

        primary_count = sum(
            item.relationship == "primary_subject"
            for item in self.subject_jurisdictions
        )
        if primary_count > 1:
            raise ValueError("At most one primary subject is allowed")

        public_subjects = [
            item
            for item in self.subject_jurisdictions
            if item.relationship in {"primary_subject", "included_in_scope"}
        ]
        if self.jurisdiction_scope_type == "single_jurisdiction":
            if len(public_subjects) != 1 or primary_count != 1:
                raise ValueError(
                    "single_jurisdiction requires exactly one primary subject"
                )
        elif self.jurisdiction_scope_type == "multi_jurisdiction":
            if len(public_subjects) < 2:
                raise ValueError(
                    "multi_jurisdiction requires at least two included subjects"
                )
        elif self.jurisdiction_scope_type == "national" and public_subjects:
            raise ValueError(
                "national reports may not contain primary or included-in-scope states"
            )
        return self
