"""Human review state transitions for topic classification proposals."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime
from models import (
    Report,
    TopicClassificationInput,
    TopicProposal,
    TopicProposalFindingEvidence,
    TopicProposalRecommendationEvidence,
    TopicProposalReportEvidence,
    TopicReportReview,
    TopicReviewDecision,
)

from .digest import sha256_canonical_json
from .review_logic import decision_kind, evidence_candidates, resolved_evidence


@dataclass(frozen=True)
class ReviewChoice:
    proposal_id: uuid.UUID
    final_state: str
    rationale: str
    evidence_tokens: tuple[str, ...] = ()


def proposal_evidence_tokens(db_session, proposal_id: uuid.UUID) -> set[str]:
    tokens = {
        f"finding:{row.finding_source_uid}"
        for row in db_session.query(TopicProposalFindingEvidence)
        .filter_by(proposal_id=proposal_id)
        .all()
    }
    tokens.update(
        f"recommendation:{row.recommendation_source_uid}"
        for row in db_session.query(TopicProposalRecommendationEvidence)
        .filter_by(proposal_id=proposal_id)
        .all()
    )
    tokens.update(
        f"report_metadata:{row.field_name}"
        for row in db_session.query(TopicProposalReportEvidence)
        .filter_by(proposal_id=proposal_id)
        .all()
    )
    return tokens


def build_review_context(db_session, classifier_input: TopicClassificationInput) -> dict:
    report = db_session.get(Report, classifier_input.report_id)
    if report is None:
        raise ValueError(f"Report {classifier_input.report_id} no longer exists")
    candidates = evidence_candidates(report)
    proposals = (
        db_session.query(TopicProposal)
        .filter_by(input_id=classifier_input.id)
        .order_by(TopicProposal.topic_key)
        .all()
    )
    reviews = (
        db_session.query(TopicReportReview)
        .filter_by(input_id=classifier_input.id)
        .order_by(TopicReportReview.reviewed_at.desc().nullslast())
        .all()
    )
    decisions_by_review = {
        review.id: db_session.query(TopicReviewDecision)
        .filter_by(review_id=review.id)
        .order_by(TopicReviewDecision.decided_at, TopicReviewDecision.id)
        .all()
        for review in reviews
    }
    current_review = next(
        (review for review in reviews if review.state != "superseded"),
        None,
    )
    current_decisions = {
        decision.proposal_id: decision
        for decision in (
            decisions_by_review.get(current_review.id, []) if current_review else []
        )
    }
    proposal_rows = []
    for proposal in proposals:
        current_decision = current_decisions.get(proposal.id)
        if current_decision:
            selected_tokens = {
                (
                    f"{item['sourceType']}:{item.get('sourceUid')}"
                    if item["sourceType"] != "report_metadata"
                    else f"report_metadata:{item['fieldName']}"
                )
                for item in current_decision.final_evidence
            }
            reviewed_state = current_decision.final_state
            reviewed_rationale = current_decision.final_rationale
        else:
            selected_tokens = proposal_evidence_tokens(db_session, proposal.id)
            reviewed_state = (
                "ambiguous"
                if proposal.proposed_state in {"invalid", "uncertain"}
                else proposal.proposed_state
            )
            reviewed_rationale = proposal.model_rationale or ""
        proposal_rows.append(
            {
                "proposal": proposal,
                "selected_tokens": selected_tokens,
                "reviewed_state": reviewed_state,
                "reviewed_rationale": reviewed_rationale,
            }
        )
    return {
        "input": classifier_input,
        "report": report,
        "candidates": candidates,
        "proposal_rows": proposal_rows,
        "reviews": reviews,
        "current_review": current_review,
        "decisions_by_review": decisions_by_review,
    }


def record_review(
    db_session,
    classifier_input: TopicClassificationInput,
    *,
    reviewer_id: str,
    choices: list[ReviewChoice],
    complete: bool,
    confirm_zero_topics: bool = False,
    notes: str | None = None,
    review_origin: str = "human",
    auto_flags: list[dict] | None = None,
) -> TopicReportReview:
    reviewer_id = reviewer_id.strip()
    if not reviewer_id:
        raise ValueError("Reviewer ID is required")
    if review_origin not in {"human", "agent"}:
        raise ValueError(f"Invalid review origin: {review_origin}")

    proposals = {
        proposal.id: proposal
        for proposal in db_session.query(TopicProposal)
        .filter_by(input_id=classifier_input.id)
        .all()
    }
    if not proposals:
        raise ValueError("This input has no proposals to review")
    choice_map = {choice.proposal_id: choice for choice in choices}
    if set(choice_map) != set(proposals):
        raise ValueError("Every topic proposal must have one review decision")

    report = db_session.get(Report, classifier_input.report_id)
    if report is None:
        raise ValueError("The report no longer exists")
    candidate_map = {
        candidate["token"]: candidate for candidate in evidence_candidates(report)
    }

    prepared: list[dict] = []
    for proposal_id, proposal in proposals.items():
        choice = choice_map[proposal_id]
        if choice.final_state not in {"include", "exclude", "ambiguous"}:
            raise ValueError(f"Invalid final state for {proposal.topic_key}")
        rationale = choice.rationale.strip()
        if not rationale:
            raise ValueError(f"Rationale is required for {proposal.topic_key}")
        evidence = resolved_evidence(candidate_map, choice.evidence_tokens)
        if choice.final_state == "include" and not evidence:
            raise ValueError(
                f"Included topic {proposal.topic_key} requires supporting evidence"
            )
        if choice.final_state != "include":
            evidence = []
        prepared.append(
            {
                "proposal": proposal,
                "choice": choice,
                "rationale": rationale,
                "evidence": evidence,
                "decision": decision_kind(
                    proposal,
                    choice.final_state,
                    rationale,
                    evidence,
                    proposal_evidence_tokens(db_session, proposal.id),
                ),
            }
        )

    if complete and any(
        item["choice"].final_state == "ambiguous" for item in prepared
    ):
        raise ValueError("Ambiguous topics must be resolved before completing review")
    if (
        complete
        and not any(item["choice"].final_state == "include" for item in prepared)
        and not confirm_zero_topics
    ):
        raise ValueError(
            "Confirm that the report has no supported topics before completing review"
        )

    current_reviews = (
        db_session.query(TopicReportReview)
        .filter(
            TopicReportReview.input_id == classifier_input.id,
            TopicReportReview.state != "superseded",
        )
        .all()
    )
    supersedes_review_id = None
    for current in current_reviews:
        current.state = "superseded"
        if review_origin == "human" and current.review_origin == "agent":
            current.audit_status = "corrected"
        supersedes_review_id = current.id

    final_assignments = [
        {
            "topicKey": item["proposal"].topic_key,
            "rationale": item["rationale"],
            "evidence": item["evidence"],
        }
        for item in prepared
        if item["choice"].final_state == "include"
    ]
    final_assignments.sort(key=lambda item: item["topicKey"])
    now = datetime.utcnow()
    review = TopicReportReview(
        id=uuid.uuid4(),
        input_id=classifier_input.id,
        state="complete" if complete else "in_progress",
        reviewer_id=reviewer_id,
        review_origin=review_origin,
        auto_flags=auto_flags or [],
        audit_status="unaudited" if review_origin == "agent" else "not_required",
        reviewed_at=now,
        final_assignment_sha256=sha256_canonical_json(final_assignments),
        notes=(notes or "").strip() or None,
        supersedes_review_id=supersedes_review_id,
    )
    db_session.add(review)
    db_session.flush()

    for item in prepared:
        db_session.add(
            TopicReviewDecision(
                id=uuid.uuid4(),
                review_id=review.id,
                proposal_id=item["proposal"].id,
                decision=item["decision"],
                final_state=item["choice"].final_state,
                final_rationale=item["rationale"],
                final_evidence=item["evidence"],
                reviewer_id=reviewer_id,
                decided_at=now,
            )
        )
    return review
