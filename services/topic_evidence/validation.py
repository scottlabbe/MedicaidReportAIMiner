"""Deterministic validation of model proposals against immutable inputs."""

from __future__ import annotations

from dataclasses import dataclass

from utils.source_identity import entity_text_sha256

from .schemas import ClassificationOutput


REPORT_FIELD_MAP = {
    "report_title": "title",
    "audit_organization": "auditOrganization",
    "audit_scope": "auditScope",
    "overall_conclusion": "overallConclusion",
    "potential_objective_summary": "potentialObjectiveSummary",
}


@dataclass(frozen=True)
class ProposalValidationError:
    code: str
    message: str
    topic_key: str | None = None


def validate_classification_output(
    output: ClassificationOutput,
    classifier_input: dict,
) -> list[ProposalValidationError]:
    errors: list[ProposalValidationError] = []
    taxonomy_keys = {
        topic["key"] for topic in classifier_input.get("taxonomy", {}).get("topics", [])
    }
    output_keys = {topic.topic_key for topic in output.topics}

    for missing_key in sorted(taxonomy_keys - output_keys):
        errors.append(
            ProposalValidationError(
                "missing-topic-decision",
                f"No decision was returned for taxonomy topic {missing_key}",
                missing_key,
            )
        )
    for unknown_key in sorted(output_keys - taxonomy_keys):
        errors.append(
            ProposalValidationError(
                "unknown-topic-key",
                f"Unknown taxonomy topic {unknown_key}",
                unknown_key,
            )
        )

    content = classifier_input.get("content", {})
    for topic in output.topics:
        errors.extend(
            validate_evidence_items(topic.evidence, content, topic.topic_key)
        )
    return errors


def validate_evidence_items(
    evidence_items,
    content: dict,
    topic_key: str | None,
) -> list[ProposalValidationError]:
    """Validate evidence citations against an immutable classifier-input payload."""
    errors: list[ProposalValidationError] = []
    findings = {
        item["sourceUid"]: item for item in content.get("findings", [])
    }
    recommendations = {
        item["sourceUid"]: item for item in content.get("recommendations", [])
    }
    report_fields = content.get("report", {})

    for evidence in evidence_items:
        if evidence.source_type == "finding":
            source = findings.get(str(evidence.source_uid))
            if source is None:
                errors.append(
                    ProposalValidationError(
                        "finding-not-owned-by-report",
                        f"Finding {evidence.source_uid} is not in the classifier input",
                        topic_key,
                    )
                )
            elif source["textSha256"] != evidence.text_sha256:
                errors.append(
                    ProposalValidationError(
                        "finding-hash-mismatch",
                        f"Finding {evidence.source_uid} hash does not match",
                        topic_key,
                    )
                )
        elif evidence.source_type == "recommendation":
            source = recommendations.get(str(evidence.source_uid))
            if source is None:
                errors.append(
                    ProposalValidationError(
                        "recommendation-not-owned-by-report",
                        f"Recommendation {evidence.source_uid} is not in the classifier input",
                        topic_key,
                    )
                )
            elif source["textSha256"] != evidence.text_sha256:
                errors.append(
                    ProposalValidationError(
                        "recommendation-hash-mismatch",
                        f"Recommendation {evidence.source_uid} hash does not match",
                        topic_key,
                    )
                )
        else:
            input_field = REPORT_FIELD_MAP[evidence.field_name]
            value = report_fields.get(input_field)
            if not isinstance(value, str) or not value.strip():
                errors.append(
                    ProposalValidationError(
                        "report-metadata-missing",
                        f"Report metadata field {evidence.field_name} is empty",
                        topic_key,
                    )
                )
            elif entity_text_sha256(value) != evidence.value_sha256:
                errors.append(
                    ProposalValidationError(
                        "report-metadata-hash-mismatch",
                        f"Report metadata field {evidence.field_name} hash does not match",
                        topic_key,
                    )
                )
    return errors
