"""Build, validate, sign, and record reviewed topic evidence bundles."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import rfc8785
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from jsonschema import Draft202012Validator, FormatChecker

from utils.report_visibility import LIFECYCLE_ACTIVE

from .digest import build_classifier_input


BUNDLE_SCHEMA_VERSION = "topic-evidence-bundle/1"
DEFAULT_CONTRACT_NAME = "topic-evidence-bundle-v1.schema.json"


def _utc_iso(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def canonical_bundle_payload(bundle_without_integrity: dict[str, Any]) -> bytes:
    """Return the RFC 8785 canonical bytes covered by the bundle signature."""
    return rfc8785.dumps(bundle_without_integrity)


def sign_bundle(
    bundle_without_integrity: dict[str, Any],
    private_key: Ed25519PrivateKey,
    *,
    key_id: str,
) -> dict[str, Any]:
    canonical = canonical_bundle_payload(bundle_without_integrity)
    signature = private_key.sign(canonical)
    return {
        **bundle_without_integrity,
        "integrity": {
            "canonicalization": "RFC8785-JCS",
            "payloadSha256": hashlib.sha256(canonical).hexdigest(),
            "signatureAlgorithm": "Ed25519",
            "keyId": key_id,
            "detachedSignature": base64.b64encode(signature).decode("ascii"),
        },
    }


def verify_bundle_signature(
    bundle: dict[str, Any],
    public_key: Ed25519PublicKey,
) -> None:
    integrity = bundle["integrity"]
    unsigned = {key: value for key, value in bundle.items() if key != "integrity"}
    canonical = canonical_bundle_payload(unsigned)
    digest = hashlib.sha256(canonical).hexdigest()
    if digest != integrity["payloadSha256"]:
        raise ValueError("Bundle payload SHA-256 does not match canonical content")
    public_key.verify(
        base64.b64decode(integrity["detachedSignature"], validate=True),
        canonical,
    )


def default_contract_path() -> Path:
    configured = os.environ.get("TOPIC_BUNDLE_SCHEMA_PATH")
    if configured:
        return Path(configured).expanduser()
    sibling = (
        Path(__file__).resolve().parents[3]
        / "MedicaidAuditIntelligence"
        / "shared"
        / "contracts"
        / DEFAULT_CONTRACT_NAME
    )
    return sibling


def validate_bundle(bundle: dict[str, Any], contract_path: Path | None = None) -> None:
    path = contract_path or default_contract_path()
    if not path.is_file():
        raise ValueError(
            f"Bundle contract not found at {path}. "
            "Pass --schema or set TOPIC_BUNDLE_SCHEMA_PATH."
        )
    schema = json.loads(path.read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema, format_checker=FormatChecker())
    errors = sorted(validator.iter_errors(bundle), key=lambda item: list(item.path))
    if errors:
        details = "; ".join(
            f"{'.'.join(str(part) for part in error.path) or '<root>'}: "
            f"{error.message}"
            for error in errors[:10]
        )
        raise ValueError(f"Bundle contract validation failed: {details}")


def load_private_key(path: Path) -> Ed25519PrivateKey:
    key = serialization.load_pem_private_key(path.read_bytes(), password=None)
    if not isinstance(key, Ed25519PrivateKey):
        raise ValueError(f"Private key at {path} is not an Ed25519 key")
    return key


def load_public_key(path: Path) -> Ed25519PublicKey:
    key = serialization.load_pem_public_key(path.read_bytes())
    if not isinstance(key, Ed25519PublicKey):
        raise ValueError(f"Public key at {path} is not an Ed25519 key")
    return key


def generate_signing_keypair(
    private_path: Path,
    public_path: Path,
    *,
    force: bool = False,
) -> None:
    if not force:
        existing = [path for path in (private_path, public_path) if path.exists()]
        if existing:
            raise FileExistsError(f"Refusing to overwrite existing key: {existing[0]}")
    private_path.parent.mkdir(parents=True, exist_ok=True)
    public_path.parent.mkdir(parents=True, exist_ok=True)
    private_key = Ed25519PrivateKey.generate()
    private_path.write_bytes(
        private_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    private_path.chmod(0o600)
    public_path.write_bytes(
        private_key.public_key().public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    )


def _export_evidence(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    exported = []
    for item in items:
        if item["sourceType"] in {"finding", "recommendation"}:
            exported.append(
                {
                    "sourceType": item["sourceType"],
                    "sourceUid": item["sourceUid"],
                    "websiteId": item.get("localId"),
                    "textSha256": item["textSha256"],
                    "snapshot": item["snapshot"],
                    "rank": item["rank"],
                }
            )
        elif item["sourceType"] == "report_metadata":
            exported.append(
                {
                    "sourceType": "report_metadata",
                    "fieldName": item["fieldName"],
                    "valueSha256": item["valueSha256"],
                    "snapshot": item["snapshot"],
                    "rank": item["rank"],
                }
            )
        else:
            raise ValueError(f"Unsupported evidence source type: {item['sourceType']}")
    return exported


def _build_report_entry(
    db_session,
    classifier_input: Any,
    run: Any,
    taxonomy: Any,
    prompt: Any,
) -> dict[str, Any]:
    from models import (
        Report,
        TopicProposal,
        TopicReportReview,
        TopicReviewDecision,
    )

    report = db_session.get(Report, classifier_input.report_id)
    if report is None:
        raise ValueError(f"Report {classifier_input.report_id} no longer exists")
    if report.hidden or report.lifecycle_status != LIFECYCLE_ACTIVE:
        raise ValueError(f"Report {report.id} is no longer active and visible")
    if report.source_uid != classifier_input.report_source_uid:
        raise ValueError(f"Report {report.id} source identity changed")

    _, content_digest, input_digest = build_classifier_input(
        report,
        taxonomy=taxonomy.definitions,
        taxonomy_sha256=taxonomy.definition_sha256,
        prompt_version=prompt.version,
        prompt_sha256=prompt.template_sha256,
        output_schema_version=prompt.output_schema_version,
        provider=run.provider,
        model=run.model,
        model_revision=run.model_revision,
    )
    if (
        content_digest != classifier_input.report_content_sha256
        or input_digest != classifier_input.classifier_input_sha256
    ):
        raise ValueError(
            f"Report {report.id} changed after classification; snapshot and review it again"
        )

    reviews = (
        db_session.query(TopicReportReview)
        .filter_by(input_id=classifier_input.id, state="complete")
        .all()
    )
    if len(reviews) != 1:
        raise ValueError(
            f"Input {classifier_input.id} must have exactly one current completed review"
        )
    review = reviews[0]
    if review.reviewed_at is None:
        raise ValueError(f"Completed review {review.id} has no completion timestamp")

    rows = (
        db_session.query(TopicReviewDecision, TopicProposal)
        .join(TopicProposal, TopicReviewDecision.proposal_id == TopicProposal.id)
        .filter(TopicReviewDecision.review_id == review.id)
        .order_by(TopicProposal.topic_key)
        .all()
    )
    assignments = []
    for decision, proposal in rows:
        if decision.final_state != "include":
            continue
        evidence = _export_evidence(decision.final_evidence)
        if not evidence:
            raise ValueError(
                f"Included topic {proposal.topic_key} in review {review.id} has no evidence"
            )
        assignments.append(
            {
                "assignmentUid": str(decision.id),
                "topicKey": proposal.topic_key,
                "operation": "activate",
                "rationale": decision.final_rationale,
                "modelConfidence": proposal.model_confidence,
                "confidenceCalibrated": False,
                "evidence": evidence,
            }
        )

    return {
        "sourceIdentity": {"reportUid": str(report.source_uid)},
        "websiteIdentity": {"reportId": report.id},
        "sourceContentSha256": classifier_input.report_content_sha256,
        "classifierInputSha256": classifier_input.classifier_input_sha256,
        "review": {
            "state": "complete",
            "reviewId": str(review.id),
            "reviewerId": review.reviewer_id,
            "completedAt": _utc_iso(review.reviewed_at),
            "origin": review.review_origin,
            "auditStatus": review.audit_status,
            "autoFlags": review.auto_flags or [],
        },
        "replacement": {
            "mode": "replace-all-reviewed-topics",
            "previousAssignmentSetSha256": None,
            "retireTopicKeys": [],
        },
        "assignments": assignments,
        "validation": {
            "status": "valid",
            "checks": [
                "review-complete",
                "report-active-and-visible",
                "classifier-input-current",
            ],
        },
    }


def build_reviewed_bundle(
    db_session,
    run: Any,
    *,
    created_by: str,
    private_key: Ed25519PrivateKey,
    key_id: str,
    report_ids: list[int] | None = None,
) -> dict[str, Any]:
    from models import (
        TopicClassificationInput,
        TopicPromptRevision,
        TopicTaxonomyRevision,
    )

    taxonomy = db_session.get(TopicTaxonomyRevision, run.taxonomy_revision_id)
    prompt = db_session.get(TopicPromptRevision, run.prompt_revision_id)
    if taxonomy is None or prompt is None:
        raise ValueError(f"Run {run.id} references a missing taxonomy or prompt revision")

    query = db_session.query(TopicClassificationInput).filter_by(run_id=run.id)
    if report_ids:
        query = query.filter(TopicClassificationInput.report_id.in_(report_ids))
    inputs = query.order_by(TopicClassificationInput.report_id).all()
    if not inputs:
        raise ValueError(f"Run {run.id} has no matching classification inputs")

    reports = [
        _build_report_entry(db_session, item, run, taxonomy, prompt)
        for item in inputs
    ]
    unsigned = {
        "schemaVersion": BUNDLE_SCHEMA_VERSION,
        "bundleId": str(uuid.uuid4()),
        "bundleKind": "reviewed-report-snapshot-delta",
        "createdAt": _utc_iso(datetime.now(timezone.utc)),
        "producer": {
            "sourceSystem": "medicaid-report-ai-miner",
            "codeRevision": run.code_revision,
            "classificationRunId": str(run.id),
        },
        "taxonomy": {
            "version": taxonomy.version,
            "sha256": taxonomy.definition_sha256,
        },
        "classifier": {
            "provider": run.provider,
            "model": run.model,
            "modelRevision": run.model_revision,
            "promptVersion": prompt.version,
            "outputSchemaVersion": prompt.output_schema_version,
        },
        "reports": reports,
    }
    return sign_bundle(unsigned, private_key, key_id=key_id)


def write_and_record_bundle(
    db_session,
    bundle: dict[str, Any],
    output_path: Path,
    *,
    taxonomy_revision_id: uuid.UUID,
    created_by: str,
    force: bool = False,
) -> Any:
    from models import TopicExportRecord

    output_path = output_path.expanduser().resolve()
    if output_path.exists() and not force:
        raise FileExistsError(f"Refusing to overwrite existing bundle: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(bundle, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    assignment_count = sum(
        len(report["assignments"]) for report in bundle["reports"]
    )
    record = TopicExportRecord(
        id=uuid.uuid4(),
        bundle_id=uuid.UUID(bundle["bundleId"]),
        schema_version=bundle["schemaVersion"],
        payload_sha256=bundle["integrity"]["payloadSha256"],
        taxonomy_revision_id=taxonomy_revision_id,
        created_by=created_by,
        report_count=len(bundle["reports"]),
        assignment_count=assignment_count,
        path=str(output_path),
        signature_key_id=bundle["integrity"]["keyId"],
        status="created",
    )
    db_session.add(record)
    return record
