"""Canonical classifier inputs and deterministic change detection."""

from __future__ import annotations

import hashlib
import json
import unicodedata
from datetime import date, datetime
from typing import Any

from utils.source_identity import entity_text_sha256


def _json_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            str(key): _json_value(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, str):
        return unicodedata.normalize("NFC", value)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return str(value)


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        _json_value(value),
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def sha256_canonical_json(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def _entity_payload(entity: Any, text_attribute: str) -> dict[str, Any]:
    text = getattr(entity, text_attribute)
    return {
        "sourceUid": str(entity.source_uid),
        "text": text,
        "textSha256": entity_text_sha256(text),
    }


def build_report_content_payload(report: Any) -> dict[str, Any]:
    """Return exactly the source fields used to classify a report."""
    publication_date = getattr(report, "publication_date", None)
    if publication_date is None:
        publication_date = {
            "year": report.publication_year,
            "month": report.publication_month,
            "day": report.publication_day,
        }
    payload = {
        "reportSourceUid": str(report.source_uid),
        "report": {
            "title": report.report_title,
            "auditOrganization": report.audit_organization,
            "publicationDate": publication_date,
            "state": report.state,
            "auditScope": report.audit_scope,
            "overallConclusion": report.overall_conclusion,
            "potentialObjectiveSummary": report.potential_objective_summary,
        },
        "objectives": [
            _entity_payload(item, "objective_text")
            for item in sorted(report.objectives, key=lambda row: str(row.source_uid))
        ],
        "findings": [
            _entity_payload(item, "finding_text")
            for item in sorted(report.findings, key=lambda row: str(row.source_uid))
        ],
        "recommendations": [
            _entity_payload(item, "recommendation_text")
            for item in sorted(
                report.recommendations, key=lambda row: str(row.source_uid)
            )
        ],
    }
    return _json_value(payload)


def build_classifier_input(
    report: Any,
    *,
    taxonomy: dict[str, Any],
    taxonomy_sha256: str,
    prompt_version: str,
    prompt_sha256: str,
    output_schema_version: str,
    provider: str,
    model: str,
    model_revision: str | None = None,
) -> tuple[dict[str, Any], str, str]:
    content = build_report_content_payload(report)
    content_sha256 = sha256_canonical_json(content)
    payload = {
        "schemaVersion": "topic-classifier-input/1",
        "content": content,
        "contentSha256": content_sha256,
        "taxonomy": taxonomy,
        "taxonomySha256": taxonomy_sha256,
        "prompt": {
            "version": prompt_version,
            "sha256": prompt_sha256,
        },
        "outputSchemaVersion": output_schema_version,
        "classifier": {
            "provider": provider,
            "model": model,
            "modelRevision": model_revision,
        },
    }
    payload = _json_value(payload)
    return payload, content_sha256, sha256_canonical_json(payload)
