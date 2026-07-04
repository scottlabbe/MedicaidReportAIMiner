"""Pure evidence and decision logic used by the topic review workflow."""

from __future__ import annotations

from typing import Any, Iterable

from utils.source_identity import entity_text_sha256


REPORT_EVIDENCE_FIELDS = {
    "report_title": "report_title",
    "audit_organization": "audit_organization",
    "audit_scope": "audit_scope",
    "overall_conclusion": "overall_conclusion",
    "potential_objective_summary": "potential_objective_summary",
}


def evidence_candidates(report: Any) -> list[dict]:
    candidates: list[dict] = []
    for finding in sorted(report.findings, key=lambda item: item.id):
        candidates.append(
            {
                "token": f"finding:{finding.source_uid}",
                "sourceType": "finding",
                "sourceUid": str(finding.source_uid),
                "localId": finding.id,
                "textSha256": entity_text_sha256(finding.finding_text),
                "snapshot": finding.finding_text,
                "label": f"Finding {finding.id}",
            }
        )
    for recommendation in sorted(report.recommendations, key=lambda item: item.id):
        candidates.append(
            {
                "token": f"recommendation:{recommendation.source_uid}",
                "sourceType": "recommendation",
                "sourceUid": str(recommendation.source_uid),
                "localId": recommendation.id,
                "textSha256": entity_text_sha256(
                    recommendation.recommendation_text
                ),
                "snapshot": recommendation.recommendation_text,
                "label": f"Recommendation {recommendation.id}",
            }
        )
    for field_name, attribute in REPORT_EVIDENCE_FIELDS.items():
        value = getattr(report, attribute)
        if isinstance(value, str) and value.strip():
            candidates.append(
                {
                    "token": f"report_metadata:{field_name}",
                    "sourceType": "report_metadata",
                    "fieldName": field_name,
                    "valueSha256": entity_text_sha256(value),
                    "snapshot": value,
                    "label": f"Report metadata: {field_name.replace('_', ' ')}",
                }
            )
    return candidates


def resolved_evidence(
    candidate_map: dict[str, dict],
    tokens: Iterable[str],
) -> list[dict]:
    resolved: list[dict] = []
    seen: set[str] = set()
    for token in tokens:
        if token in seen:
            continue
        candidate = candidate_map.get(token)
        if candidate is None:
            raise ValueError(f"Evidence does not belong to this report: {token}")
        seen.add(token)
        evidence = {
            key: value
            for key, value in candidate.items()
            if key not in {"token", "label"}
        }
        evidence["rank"] = len(resolved) + 1
        resolved.append(evidence)
    return resolved


def decision_kind(
    proposal: Any,
    final_state: str,
    rationale: str,
    evidence: list[dict],
    original_tokens: set[str],
) -> str:
    if final_state == "ambiguous":
        return "ambiguous"
    selected_tokens = {
        (
            f"{item['sourceType']}:{item.get('sourceUid')}"
            if item["sourceType"] != "report_metadata"
            else f"report_metadata:{item['fieldName']}"
        )
        for item in evidence
    }
    unchanged = (
        proposal.proposed_state == final_state
        and (proposal.model_rationale or "").strip() == rationale.strip()
        and selected_tokens == original_tokens
        and proposal.proposed_state != "invalid"
    )
    if unchanged:
        return "approve"
    if proposal.proposed_state == "include" and final_state == "exclude":
        return "reject"
    return "corrected"
