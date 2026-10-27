"""Structured topic classification and proposal persistence."""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime

import instructor
from instructor import Mode
from openai import OpenAI

from models import (
    Finding,
    Recommendation,
    TopicClassificationInput,
    TopicClassificationAttempt,
    TopicClassificationRun,
    TopicProposal,
    TopicProposalFindingEvidence,
    TopicProposalRecommendationEvidence,
    TopicProposalReportEvidence,
)

from .schemas import ClassificationOutput
from .validation import validate_classification_output


class TopicClassifierService:
    def __init__(self, db_session, api_key: str | None = None):
        resolved_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not resolved_key:
            raise ValueError("OPENAI_API_KEY is required for topic classification")
        self.db_session = db_session
        self.client = instructor.patch(OpenAI(api_key=resolved_key), mode=Mode.TOOLS)

    def classify_input(
        self,
        run: TopicClassificationRun,
        classifier_input: TopicClassificationInput,
        prompt_template: str,
    ) -> ClassificationOutput:
        return self.client.chat.completions.create(
            model=run.model,
            response_model=ClassificationOutput,
            max_retries=2,
            messages=[
                {"role": "system", "content": prompt_template},
                {
                    "role": "user",
                    "content": json.dumps(
                        classifier_input.payload,
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                },
            ],
        )

    def persist_output(
        self,
        classifier_input: TopicClassificationInput,
        output: ClassificationOutput,
    ) -> list[TopicProposal]:
        validation_errors = validate_classification_output(
            output, classifier_input.payload
        )
        errors_by_topic: dict[str | None, list[dict[str, str]]] = {}
        for error in validation_errors:
            errors_by_topic.setdefault(error.topic_key, []).append(
                {"code": error.code, "message": error.message}
            )

        content = classifier_input.payload["content"]
        finding_snapshots = {
            item["sourceUid"]: item for item in content.get("findings", [])
        }
        recommendation_snapshots = {
            item["sourceUid"]: item for item in content.get("recommendations", [])
        }
        report_field_map = {
            "report_title": "title",
            "audit_organization": "auditOrganization",
            "audit_scope": "auditScope",
            "overall_conclusion": "overallConclusion",
            "potential_objective_summary": "potentialObjectiveSummary",
        }
        proposals: list[TopicProposal] = []

        for topic in output.topics:
            topic_errors = errors_by_topic.get(topic.topic_key, []) + errors_by_topic.get(
                None, []
            )
            proposal = TopicProposal(
                id=uuid.uuid4(),
                input_id=classifier_input.id,
                topic_key=topic.topic_key,
                proposed_state="invalid" if topic_errors else topic.decision,
                model_rationale=topic.rationale,
                model_confidence=topic.confidence,
                raw_output_fragment=topic.model_dump(mode="json"),
                validation_errors=topic_errors,
                origin="model",
            )
            self.db_session.add(proposal)
            self.db_session.flush()
            proposals.append(proposal)

            seen_findings: set[str] = set()
            seen_recommendations: set[str] = set()
            seen_fields: set[str] = set()
            for evidence in topic.evidence:
                if evidence.source_type == "finding":
                    if str(evidence.source_uid) in seen_findings:
                        continue
                    seen_findings.add(str(evidence.source_uid))
                    snapshot = finding_snapshots.get(str(evidence.source_uid))
                    finding = self.db_session.query(Finding).filter_by(
                        report_id=classifier_input.report_id,
                        source_uid=evidence.source_uid,
                    ).first()
                    if snapshot is not None and finding is not None:
                        self.db_session.add(
                            TopicProposalFindingEvidence(
                                proposal_id=proposal.id,
                                finding_source_uid=evidence.source_uid,
                                finding_id=finding.id,
                                text_sha256=evidence.text_sha256,
                                snapshot=snapshot["text"],
                                rank=evidence.rank,
                                model_explanation=evidence.explanation,
                            )
                        )
                elif evidence.source_type == "recommendation":
                    if str(evidence.source_uid) in seen_recommendations:
                        continue
                    seen_recommendations.add(str(evidence.source_uid))
                    snapshot = recommendation_snapshots.get(str(evidence.source_uid))
                    recommendation = self.db_session.query(Recommendation).filter_by(
                        report_id=classifier_input.report_id,
                        source_uid=evidence.source_uid,
                    ).first()
                    if snapshot is not None and recommendation is not None:
                        self.db_session.add(
                            TopicProposalRecommendationEvidence(
                                proposal_id=proposal.id,
                                recommendation_source_uid=evidence.source_uid,
                                recommendation_id=recommendation.id,
                                text_sha256=evidence.text_sha256,
                                snapshot=snapshot["text"],
                                rank=evidence.rank,
                                model_explanation=evidence.explanation,
                            )
                        )
                else:
                    if evidence.field_name in seen_fields:
                        continue
                    seen_fields.add(evidence.field_name)
                    input_field = report_field_map[evidence.field_name]
                    value = content["report"].get(input_field)
                    if isinstance(value, str) and value.strip():
                        self.db_session.add(
                            TopicProposalReportEvidence(
                                proposal_id=proposal.id,
                                field_name=evidence.field_name,
                                value_sha256=evidence.value_sha256,
                                snapshot=value,
                                rank=evidence.rank,
                                model_explanation=evidence.explanation,
                            )
                        )
        returned_keys = {topic.topic_key for topic in output.topics}
        taxonomy_keys = {
            topic["key"]
            for topic in classifier_input.payload["taxonomy"].get("topics", [])
        }
        for missing_key in sorted(taxonomy_keys - returned_keys):
            topic_errors = errors_by_topic.get(missing_key, [])
            proposal = TopicProposal(
                id=uuid.uuid4(),
                input_id=classifier_input.id,
                topic_key=missing_key,
                proposed_state="invalid",
                model_rationale="Classifier omitted the required topic decision.",
                validation_errors=topic_errors,
                origin="model",
            )
            self.db_session.add(proposal)
            proposals.append(proposal)
        return proposals


def classify_pending_inputs(
    db_session,
    run: TopicClassificationRun,
    *,
    limit: int = 100,
) -> tuple[int, int]:
    service = TopicClassifierService(db_session)
    prompt_template = run.prompt_revision.template
    inputs = (
        db_session.query(TopicClassificationInput)
        .filter(TopicClassificationInput.run_id == run.id)
        .outerjoin(
            TopicProposal,
            TopicProposal.input_id == TopicClassificationInput.id,
        )
        .filter(TopicProposal.id.is_(None))
        .order_by(TopicClassificationInput.created_at, TopicClassificationInput.id)
        .limit(limit)
        .all()
    )
    completed = 0
    failed = 0
    run.status = "running"
    run.started_at = run.started_at or datetime.utcnow()
    db_session.commit()

    for classifier_input in inputs:
        attempt_number = (
            db_session.query(TopicClassificationAttempt)
            .filter(TopicClassificationAttempt.input_id == classifier_input.id)
            .count()
            + 1
        )
        attempt = TopicClassificationAttempt(
            id=uuid.uuid4(),
            input_id=classifier_input.id,
            attempt_number=attempt_number,
            status="running",
        )
        db_session.add(attempt)
        db_session.commit()
        try:
            output = service.classify_input(run, classifier_input, prompt_template)
            service.persist_output(classifier_input, output)
            attempt.status = "completed"
            attempt.raw_response = output.model_dump(mode="json")
            attempt.completed_at = datetime.utcnow()
            db_session.commit()
            completed += 1
        except Exception as exc:
            db_session.rollback()
            run = db_session.get(TopicClassificationRun, run.id)
            attempt = db_session.get(TopicClassificationAttempt, attempt.id)
            attempt.status = "failed"
            attempt.error_details = str(exc)
            attempt.completed_at = datetime.utcnow()
            run.error_summary = str(exc)
            db_session.commit()
            failed += 1

    remaining = (
        db_session.query(TopicClassificationInput)
        .filter(TopicClassificationInput.run_id == run.id)
        .outerjoin(
            TopicProposal,
            TopicProposal.input_id == TopicClassificationInput.id,
        )
        .filter(TopicProposal.id.is_(None))
        .count()
    )
    run.status = "partial" if failed or remaining else "completed"
    if not remaining:
        run.completed_at = datetime.utcnow()
    db_session.commit()
    return completed, failed
