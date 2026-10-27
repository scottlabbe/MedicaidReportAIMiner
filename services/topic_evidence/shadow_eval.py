"""Replay the auto-reviewer against completed human reviews without persisting.

Measures how often the agent would have matched the human decision, which
topics it misses, and how often the default-exclude policy would fire. Use
this to pick the confidence threshold and to monitor drift over time.
"""

from __future__ import annotations

from .auto_review import DEFAULT_CONFIDENCE_THRESHOLD, plan_proposal_decision


def classify_disagreement(agent_state: str, human_state: str) -> str:
    if agent_state == human_state:
        return "agree"
    if agent_state == "include":
        return "false-include"
    return "missed-include"


def aggregate_rows(rows: list[dict]) -> dict:
    """Aggregate per-proposal comparison rows into overall and per-topic stats."""

    def empty() -> dict:
        return {
            "total": 0,
            "agree": 0,
            "falseIncludes": 0,
            "missedIncludes": 0,
            "defaultedExcludes": 0,
            "adjudicated": 0,
        }

    overall = empty()
    per_topic: dict[str, dict] = {}
    for row in rows:
        outcome = classify_disagreement(row["agentState"], row["humanState"])
        for bucket in (overall, per_topic.setdefault(row["topicKey"], empty())):
            bucket["total"] += 1
            if outcome == "agree":
                bucket["agree"] += 1
            elif outcome == "false-include":
                bucket["falseIncludes"] += 1
            else:
                bucket["missedIncludes"] += 1
            if row["defaulted"]:
                bucket["defaultedExcludes"] += 1
            if row["adjudicated"]:
                bucket["adjudicated"] += 1
    for bucket in [overall, *per_topic.values()]:
        bucket["agreementRate"] = (
            round(bucket["agree"] / bucket["total"], 4) if bucket["total"] else None
        )
    return {
        "overall": overall,
        "perTopic": dict(sorted(per_topic.items())),
    }


def shadow_eval(
    db_session,
    *,
    limit: int = 1000,
    adjudicator=None,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> dict:
    """Compare planned agent decisions against current complete human reviews."""
    from models import (
        TopicClassificationInput,
        TopicProposal,
        TopicReportReview,
        TopicReviewDecision,
    )

    from .review import proposal_evidence_tokens

    reviews = (
        db_session.query(TopicReportReview, TopicClassificationInput)
        .join(
            TopicClassificationInput,
            TopicClassificationInput.id == TopicReportReview.input_id,
        )
        .filter(
            TopicReportReview.state == "complete",
            TopicReportReview.review_origin == "human",
        )
        .order_by(TopicReportReview.reviewed_at.desc())
        .limit(limit)
        .all()
    )
    # Load everything from the database first, then run the (slow) model
    # calls against plain snapshots — a session held open across minutes of
    # LLM latency loses its connection.
    from types import SimpleNamespace

    work: list[dict] = []
    for review, classifier_input in reviews:
        human_decisions = {
            decision.proposal_id: decision
            for decision in db_session.query(TopicReviewDecision)
            .filter_by(review_id=review.id)
            .all()
        }
        proposals = (
            db_session.query(TopicProposal)
            .filter_by(input_id=classifier_input.id)
            .order_by(TopicProposal.topic_key)
            .all()
        )
        for proposal in proposals:
            human = human_decisions.get(proposal.id)
            if human is None:
                continue
            work.append(
                {
                    "input_id": str(classifier_input.id),
                    "input_snapshot": SimpleNamespace(
                        payload=classifier_input.payload
                    ),
                    "proposal": SimpleNamespace(
                        topic_key=proposal.topic_key,
                        proposed_state=proposal.proposed_state,
                        model_rationale=proposal.model_rationale,
                        model_confidence=proposal.model_confidence,
                        validation_errors=proposal.validation_errors,
                    ),
                    "evidence_tokens": proposal_evidence_tokens(
                        db_session, proposal.id
                    ),
                    "human_state": human.final_state,
                    "human_decision": human.decision,
                }
            )

    # Everything is snapshotted; release the connection so it cannot go
    # stale while the model calls run.
    db_session.close()

    rows: list[dict] = []
    for item in work:
        proposal = item["proposal"]
        adjudicate = None
        if adjudicator is not None:
            adjudicate = lambda p=proposal, ci=item["input_snapshot"]: (
                adjudicator.adjudicate(ci, p)
            )
        planned = plan_proposal_decision(
            proposal,
            item["evidence_tokens"],
            confidence_threshold=confidence_threshold,
            adjudicate=adjudicate,
        )
        flag_codes = {flag["code"] for flag in planned.flags}
        rows.append(
            {
                "inputId": item["input_id"],
                "topicKey": proposal.topic_key,
                "proposedState": proposal.proposed_state,
                "agentState": planned.final_state,
                "humanState": item["human_state"],
                "humanDecisionKind": item["human_decision"],
                "defaulted": "defaulted-exclude" in flag_codes,
                "adjudicated": "adjudicated" in flag_codes,
            }
        )
    summary = aggregate_rows(rows)
    summary["reviewsCompared"] = len(reviews)
    summary["confidenceThreshold"] = confidence_threshold
    summary["adjudicatorModel"] = getattr(adjudicator, "model", None)
    summary["rows"] = rows
    return summary
