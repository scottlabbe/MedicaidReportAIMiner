"""Human review routes for topic-evidence proposals."""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path

from flask import (
    Blueprint,
    abort,
    flash,
    redirect,
    render_template,
    request,
    url_for,
)
from datetime import datetime

from sqlalchemy import String, cast, exists, func, or_, select

from app import db
from models import (
    Report,
    TopicClassificationInput,
    TopicExportRecord,
    TopicProposal,
    TopicReportReview,
    TopicReviewDecision,
)
from services.topic_evidence.review import (
    ReviewChoice,
    build_review_context,
    record_review,
)
from services.topic_evidence.taxonomy import load_taxonomy


topic_review_bp = Blueprint("topic_review", __name__)


def _input_or_404(input_id: str) -> TopicClassificationInput:
    try:
        parsed_id = uuid.UUID(input_id)
    except ValueError:
        abort(404)
    classifier_input = db.session.get(TopicClassificationInput, parsed_id)
    if classifier_input is None:
        abort(404)
    return classifier_input


def _uuid_or_404(value: str) -> uuid.UUID:
    try:
        return uuid.UUID(value)
    except ValueError:
        abort(404)


@topic_review_bp.route("/topic-review")
def topic_review_queue():
    page = max(1, request.args.get("page", 1, type=int))
    per_page = min(max(request.args.get("per_page", 25, type=int), 10), 100)
    status = (request.args.get("status") or "flagged").lower()
    search = (request.args.get("search") or "").strip()
    if status not in {"flagged", "unaudited", "pending", "completed", "all"}:
        status = "flagged"

    completed_review = exists(
        select(TopicReportReview.id).where(
            TopicReportReview.input_id == TopicClassificationInput.id,
            TopicReportReview.state == "complete",
        )
    )
    unaudited_agent_review = exists(
        select(TopicReportReview.id).where(
            TopicReportReview.input_id == TopicClassificationInput.id,
            TopicReportReview.state == "complete",
            TopicReportReview.review_origin == "agent",
            TopicReportReview.audit_status == "unaudited",
        )
    )
    flagged_agent_review = exists(
        select(TopicReportReview.id).where(
            TopicReportReview.input_id == TopicClassificationInput.id,
            TopicReportReview.state == "complete",
            TopicReportReview.review_origin == "agent",
            TopicReportReview.audit_status == "unaudited",
            func.jsonb_array_length(TopicReportReview.auto_flags) > 0,
        )
    )
    query = (
        db.session.query(TopicClassificationInput, Report)
        .join(Report, Report.id == TopicClassificationInput.report_id)
        .filter(
            exists(
                select(TopicProposal.id).where(
                    TopicProposal.input_id == TopicClassificationInput.id
                )
            )
        )
    )
    if status == "pending":
        query = query.filter(~completed_review)
    elif status == "completed":
        query = query.filter(completed_review)
    elif status == "unaudited":
        query = query.filter(unaudited_agent_review)
    elif status == "flagged":
        query = query.filter(flagged_agent_review)
    if search:
        like = f"%{search}%"
        query = query.filter(
            or_(
                Report.report_title.ilike(like),
                Report.audit_organization.ilike(like),
                cast(Report.id, String).ilike(like),
            )
        )

    pagination = query.order_by(
        TopicClassificationInput.created_at.desc(),
        TopicClassificationInput.id,
    ).paginate(page=page, per_page=per_page, error_out=False)
    rows = []
    for classifier_input, report in pagination.items:
        proposals = (
            db.session.query(TopicProposal)
            .filter_by(input_id=classifier_input.id)
            .all()
        )
        current_review = (
            db.session.query(TopicReportReview)
            .filter(
                TopicReportReview.input_id == classifier_input.id,
                TopicReportReview.state != "superseded",
            )
            .order_by(TopicReportReview.reviewed_at.desc().nullslast())
            .first()
        )
        rows.append(
            {
                "input": classifier_input,
                "report": report,
                "proposal_count": len(proposals),
                "include_count": sum(
                    proposal.proposed_state == "include" for proposal in proposals
                ),
                "invalid_count": sum(
                    proposal.proposed_state == "invalid" for proposal in proposals
                ),
                "review": current_review,
            }
        )
    return render_template(
        "topic_review_queue.html",
        rows=rows,
        pagination=pagination,
        filters={"status": status, "search": search, "per_page": per_page},
    )


@topic_review_bp.route("/topic-review/metrics")
def topic_review_metrics():
    reviews = db.session.query(TopicReportReview).all()
    agent_reviews = [r for r in reviews if r.review_origin == "agent"]
    current_agent = [r for r in agent_reviews if r.state == "complete"]
    summary = {
        "human_complete": sum(
            1
            for r in reviews
            if r.review_origin == "human" and r.state == "complete"
        ),
        "agent_complete": len(current_agent),
        "unaudited": sum(1 for r in current_agent if r.audit_status == "unaudited"),
        "endorsed": sum(1 for r in current_agent if r.audit_status == "endorsed"),
        "corrected": sum(1 for r in agent_reviews if r.audit_status == "corrected"),
        "flagged_unaudited": sum(
            1
            for r in current_agent
            if r.audit_status == "unaudited" and r.auto_flags
        ),
    }
    audited = summary["endorsed"] + summary["corrected"]
    summary["correction_rate"] = (
        round(summary["corrected"] / audited, 4) if audited else None
    )

    flag_counts: dict[str, int] = {}
    for review in agent_reviews:
        for flag in review.auto_flags or []:
            flag_counts[flag["code"]] = flag_counts.get(flag["code"], 0) + 1

    # Per-topic outcomes across all current complete reviews (human and agent).
    topic_rows: dict[str, dict] = {}
    current_decisions = (
        db.session.query(TopicReviewDecision, TopicProposal, TopicReportReview)
        .join(TopicProposal, TopicReviewDecision.proposal_id == TopicProposal.id)
        .join(
            TopicReportReview,
            TopicReviewDecision.review_id == TopicReportReview.id,
        )
        .filter(TopicReportReview.state == "complete")
        .all()
    )
    for decision, proposal, review in current_decisions:
        row = topic_rows.setdefault(
            proposal.topic_key,
            {
                "total": 0,
                "included": 0,
                "agent_decided": 0,
                "human_changed": 0,
            },
        )
        row["total"] += 1
        if decision.final_state == "include":
            row["included"] += 1
        if review.review_origin == "agent":
            row["agent_decided"] += 1

    # Where a human corrected an agent review, compare decisions per proposal.
    corrections = (
        db.session.query(TopicReportReview)
        .filter(
            TopicReportReview.review_origin == "human",
            TopicReportReview.supersedes_review_id.isnot(None),
        )
        .all()
    )
    reviews_by_id = {review.id: review for review in reviews}
    for human_review in corrections:
        agent_review = reviews_by_id.get(human_review.supersedes_review_id)
        if agent_review is None or agent_review.review_origin != "agent":
            continue
        agent_decisions = {
            decision.proposal_id: decision
            for decision in db.session.query(TopicReviewDecision)
            .filter_by(review_id=agent_review.id)
            .all()
        }
        human_decisions = (
            db.session.query(TopicReviewDecision, TopicProposal)
            .join(TopicProposal, TopicReviewDecision.proposal_id == TopicProposal.id)
            .filter(TopicReviewDecision.review_id == human_review.id)
            .all()
        )
        for decision, proposal in human_decisions:
            agent_decision = agent_decisions.get(decision.proposal_id)
            if (
                agent_decision is not None
                and agent_decision.final_state != decision.final_state
            ):
                row = topic_rows.setdefault(
                    proposal.topic_key,
                    {
                        "total": 0,
                        "included": 0,
                        "agent_decided": 0,
                        "human_changed": 0,
                    },
                )
                row["human_changed"] += 1

    taxonomy = load_taxonomy()
    topic_names = {topic["key"]: topic["name"] for topic in taxonomy["topics"]}
    return render_template(
        "topic_review_metrics.html",
        summary=summary,
        flag_counts=dict(sorted(flag_counts.items())),
        topic_rows=dict(sorted(topic_rows.items())),
        topic_names=topic_names,
    )


@topic_review_bp.route("/topic-review/<input_id>/endorse", methods=["POST"])
def topic_review_endorse(input_id: str):
    classifier_input = _input_or_404(input_id)
    auditor_id = (request.form.get("auditor_id") or "").strip()
    if not auditor_id:
        flash("Auditor ID is required to endorse an agent review.", "danger")
        return redirect(
            url_for("topic_review.topic_review_detail", input_id=classifier_input.id)
        )
    review = (
        db.session.query(TopicReportReview)
        .filter(
            TopicReportReview.input_id == classifier_input.id,
            TopicReportReview.state == "complete",
            TopicReportReview.review_origin == "agent",
        )
        .first()
    )
    if review is None:
        flash("There is no completed agent review to endorse.", "danger")
    elif review.audit_status == "endorsed":
        flash("This agent review is already endorsed.", "info")
    else:
        review.audit_status = "endorsed"
        review.audited_by = auditor_id
        review.audited_at = datetime.utcnow()
        db.session.commit()
        flash("Agent review endorsed. It stays exported unchanged.", "success")
    return redirect(
        url_for("topic_review.topic_review_detail", input_id=classifier_input.id)
    )


@topic_review_bp.route("/topic-review/exports")
def topic_export_index():
    exports = (
        db.session.query(TopicExportRecord)
        .order_by(TopicExportRecord.created_at.desc())
        .all()
    )
    return render_template("topic_export_index.html", exports=exports)


@topic_review_bp.route("/topic-review/exports/<bundle_id>")
def topic_export_detail(bundle_id: str):
    export = TopicExportRecord.query.filter_by(
        bundle_id=_uuid_or_404(bundle_id)
    ).first()
    if export is None:
        abort(404)
    path = Path(export.path)
    if not path.is_file():
        abort(404, description="The exported bundle file is no longer available")
    bundle = json.loads(path.read_text(encoding="utf-8"))
    report_uids = [
        item["sourceIdentity"]["reportUid"] for item in bundle["reports"]
    ]
    reports_by_uid = {
        str(report.source_uid): report
        for report in Report.query.filter(Report.source_uid.in_(report_uids)).all()
    }
    taxonomy = load_taxonomy()
    topics_by_key = {
        topic["key"]: topic for topic in taxonomy["topics"]
    }
    rows = [
        {
            "bundle_report": item,
            "report": reports_by_uid.get(item["sourceIdentity"]["reportUid"]),
        }
        for item in bundle["reports"]
    ]
    return render_template(
        "topic_export_detail.html",
        export=export,
        bundle=bundle,
        rows=rows,
        topics_by_key=topics_by_key,
    )


@topic_review_bp.route("/topic-review/<input_id>", methods=["GET", "POST"])
def topic_review_detail(input_id: str):
    classifier_input = _input_or_404(input_id)
    taxonomy = load_taxonomy()
    topic_definitions = {topic["key"]: topic for topic in taxonomy["topics"]}
    topic_order = {
        topic["key"]: index for index, topic in enumerate(taxonomy["topics"])
    }

    if request.method == "POST":
        proposals = (
            db.session.query(TopicProposal)
            .filter_by(input_id=classifier_input.id)
            .all()
        )
        choices = []
        for proposal in proposals:
            proposal_key = str(proposal.id)
            final_state = (request.form.get(f"state_{proposal_key}") or "").strip()
            rationale = request.form.get(f"rationale_{proposal_key}") or ""
            choices.append(
                ReviewChoice(
                    proposal_id=proposal.id,
                    final_state=final_state,
                    rationale=rationale,
                    evidence_tokens=tuple(
                        request.form.getlist(f"evidence_{proposal_key}")
                    ),
                )
            )
        try:
            action = request.form.get("action") or "save"
            review = record_review(
                db.session,
                classifier_input,
                reviewer_id=request.form.get("reviewer_id") or "",
                choices=choices,
                complete=action == "complete",
                confirm_zero_topics=request.form.get("confirm_zero_topics") == "yes",
                notes=request.form.get("notes"),
                review_origin="human",
            )
            db.session.commit()
            if review.state == "complete":
                flash(
                    "Topic review completed and is eligible for export.",
                    "success",
                )
                return redirect(url_for("topic_review.topic_review_queue"))
            flash("Topic review saved as in progress.", "success")
        except Exception as exc:
            db.session.rollback()
            flash(f"Unable to save topic review: {exc}", "danger")
        return redirect(
            url_for("topic_review.topic_review_detail", input_id=classifier_input.id)
        )

    context = build_review_context(db.session, classifier_input)
    context["proposal_rows"].sort(
        key=lambda row: topic_order.get(row["proposal"].topic_key, 999)
    )
    return render_template(
        "topic_review_detail.html",
        **context,
        topic_definitions=topic_definitions,
        default_reviewer=(
            context["current_review"].reviewer_id
            if context["current_review"]
            else os.environ.get("USER", "")
        ),
    )
