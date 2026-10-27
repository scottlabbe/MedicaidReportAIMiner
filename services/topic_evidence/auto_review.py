"""Agent-managed review that completes proposals without a blocking human gate.

Clean proposals are approved as-is; uncertain, invalid, or low-confidence
include proposals go to a second-pass adjudicator. Anything still unresolved
defaults to exclude, because an exclusion can be corrected by a superseding
human review while a wrong inclusion ships downstream. Every non-obvious
outcome is flagged so the human monitoring queue can audit it after export.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from typing import Callable

from .adjudicator import AdjudicationResult


AGENT_REVIEWER_ID = "agent:topic-auto-review/v1"
DEFAULT_CONFIDENCE_THRESHOLD = 0.6
DEFAULT_SAMPLE_RATE = 0.1

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PlannedDecision:
    final_state: str
    rationale: str
    evidence_tokens: tuple[str, ...]
    flags: tuple[dict, ...] = field(default_factory=tuple)


def is_sampled(input_id, sample_rate: float) -> bool:
    """Deterministically select a fraction of inputs for monitoring audits.

    Hash-based so the same input is always in or out of the sample regardless
    of when or how often auto-review runs.
    """
    if sample_rate <= 0:
        return False
    if sample_rate >= 1:
        return True
    digest = hashlib.sha256(str(input_id).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < sample_rate


def needs_adjudication(proposal, *, confidence_threshold: float) -> bool:
    if proposal.proposed_state in {"uncertain", "invalid"}:
        return True
    if proposal.proposed_state == "include":
        return (
            proposal.model_confidence is None
            or proposal.model_confidence < confidence_threshold
        )
    return False


def _default_exclude(proposal, reason: str) -> PlannedDecision:
    rationale = (
        f"Auto-review defaulted to exclude: {reason} "
        f"Original model state was '{proposal.proposed_state}'."
    )
    if proposal.model_rationale:
        rationale += f" Model rationale: {proposal.model_rationale}"
    return PlannedDecision(
        final_state="exclude",
        rationale=rationale[:2000],
        evidence_tokens=(),
        flags=(
            {"code": "defaulted-exclude", "topicKey": proposal.topic_key},
        ),
    )


def plan_proposal_decision(
    proposal,
    model_evidence_tokens: set[str],
    *,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    adjudicate: Callable[[], AdjudicationResult | None] | None = None,
) -> PlannedDecision:
    """Decide the final reviewed state for one proposal without human input."""
    if not needs_adjudication(proposal, confidence_threshold=confidence_threshold):
        if proposal.proposed_state == "include" and not model_evidence_tokens:
            return _default_exclude(
                proposal,
                "the include proposal has no usable persisted evidence.",
            )
        return PlannedDecision(
            final_state=proposal.proposed_state,
            rationale=proposal.model_rationale
            or "Approved model proposal without changes.",
            evidence_tokens=tuple(sorted(model_evidence_tokens)),
        )

    result = adjudicate() if adjudicate is not None else None
    if result is None:
        return _default_exclude(
            proposal,
            "adjudication was unavailable or did not produce a valid decision.",
        )
    flags = ({"code": "adjudicated", "topicKey": proposal.topic_key},)
    if result.decision == "include":
        if not result.evidence_tokens:
            return _default_exclude(
                proposal, "the adjudicator returned an include without evidence."
            )
        return PlannedDecision(
            final_state="include",
            rationale=result.rationale,
            evidence_tokens=result.evidence_tokens,
            flags=flags,
        )
    return PlannedDecision(
        final_state="exclude",
        rationale=result.rationale,
        evidence_tokens=(),
        flags=flags,
    )


def auto_review_input(
    db_session,
    classifier_input,
    *,
    adjudicator=None,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    sample_rate: float = DEFAULT_SAMPLE_RATE,
    reviewer_id: str = AGENT_REVIEWER_ID,
):
    from models import TopicProposal

    from .review import ReviewChoice, proposal_evidence_tokens, record_review

    proposals = (
        db_session.query(TopicProposal)
        .filter_by(input_id=classifier_input.id)
        .order_by(TopicProposal.topic_key)
        .all()
    )
    if not proposals:
        raise ValueError("This input has no proposals to auto-review")

    choices: list[ReviewChoice] = []
    flags: list[dict] = []
    for proposal in proposals:
        adjudicate = None
        if adjudicator is not None:
            adjudicate = lambda p=proposal: adjudicator.adjudicate(
                classifier_input, p
            )
        planned = plan_proposal_decision(
            proposal,
            proposal_evidence_tokens(db_session, proposal.id),
            confidence_threshold=confidence_threshold,
            adjudicate=adjudicate,
        )
        flags.extend(planned.flags)
        choices.append(
            ReviewChoice(
                proposal_id=proposal.id,
                final_state=planned.final_state,
                rationale=planned.rationale,
                evidence_tokens=planned.evidence_tokens,
            )
        )

    if not any(choice.final_state == "include" for choice in choices):
        flags.append({"code": "zero-topics"})
    if not flags and is_sampled(classifier_input.id, sample_rate):
        flags.append({"code": "sampled"})

    adjudicator_model = getattr(adjudicator, "model", None)
    notes = (
        f"Completed by {reviewer_id} with confidence threshold "
        f"{confidence_threshold}"
        + (f"; adjudicator model {adjudicator_model}" if adjudicator_model else "")
        + "."
    )
    return record_review(
        db_session,
        classifier_input,
        reviewer_id=reviewer_id,
        choices=choices,
        complete=True,
        confirm_zero_topics=True,
        notes=notes,
        review_origin="agent",
        auto_flags=flags,
    )


def auto_review_run(
    db_session,
    run,
    *,
    limit: int = 100,
    adjudicator=None,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    sample_rate: float = DEFAULT_SAMPLE_RATE,
) -> tuple[int, int]:
    """Auto-review every input in a run that has proposals but no current review."""
    from sqlalchemy import exists, select

    from models import TopicClassificationInput, TopicProposal, TopicReportReview

    current_review = exists(
        select(TopicReportReview.id).where(
            TopicReportReview.input_id == TopicClassificationInput.id,
            TopicReportReview.state != "superseded",
        )
    )
    has_proposals = exists(
        select(TopicProposal.id).where(
            TopicProposal.input_id == TopicClassificationInput.id
        )
    )
    inputs = (
        db_session.query(TopicClassificationInput)
        .filter(
            TopicClassificationInput.run_id == run.id,
            has_proposals,
            ~current_review,
        )
        .order_by(TopicClassificationInput.created_at, TopicClassificationInput.id)
        .limit(limit)
        .all()
    )
    completed = 0
    failed = 0
    for classifier_input in inputs:
        try:
            auto_review_input(
                db_session,
                classifier_input,
                adjudicator=adjudicator,
                confidence_threshold=confidence_threshold,
                sample_rate=sample_rate,
            )
            db_session.commit()
            completed += 1
        except Exception:
            db_session.rollback()
            logger.exception(
                "Auto-review failed for input %s; it remains pending for human review",
                classifier_input.id,
            )
            failed += 1
    return completed, failed
