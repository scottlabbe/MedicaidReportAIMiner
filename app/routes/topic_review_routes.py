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
from sqlalchemy import String, cast, exists, or_, select

from app import db
from models import (
    Report,
    TopicClassificationInput,
    TopicExportRecord,
    TopicProposal,
    TopicReportReview,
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
    status = (request.args.get("status") or "pending").lower()
    search = (request.args.get("search") or "").strip()
    if status not in {"pending", "completed", "all"}:
        status = "pending"

    completed_review = exists(
        select(TopicReportReview.id).where(
            TopicReportReview.input_id == TopicClassificationInput.id,
            TopicReportReview.state == "complete",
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
