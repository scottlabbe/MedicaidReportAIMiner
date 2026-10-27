"""CLI entry points for reproducible topic classification snapshots."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import uuid
from pathlib import Path

from .digest import build_classifier_input
from .taxonomy import load_taxonomy, taxonomy_sha256


PROMPT_PATH = Path(__file__).with_name("prompt_v1.txt")
PROMPT_VERSION = "topic-prompt/1"
OUTPUT_SCHEMA_VERSION = "topic-proposal/1"


def _code_revision() -> str:
    configured = os.environ.get("TOPIC_CLASSIFIER_CODE_REVISION")
    if configured:
        return configured
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "working-tree-unknown"


def _get_or_create_revisions():
    from app import db
    from models import TopicPromptRevision, TopicTaxonomyRevision

    taxonomy = load_taxonomy()
    taxonomy_digest = taxonomy_sha256(taxonomy)
    taxonomy_revision = TopicTaxonomyRevision.query.filter_by(
        definition_sha256=taxonomy_digest
    ).first()
    if taxonomy_revision is None:
        taxonomy_revision = TopicTaxonomyRevision(
            id=uuid.uuid4(),
            version=taxonomy["version"],
            schema_version=taxonomy["schemaVersion"],
            definition_sha256=taxonomy_digest,
            definitions=taxonomy,
        )
        db.session.add(taxonomy_revision)

    prompt = PROMPT_PATH.read_text(encoding="utf-8")
    prompt_digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    prompt_revision = TopicPromptRevision.query.filter_by(
        template_sha256=prompt_digest
    ).first()
    if prompt_revision is None:
        prompt_revision = TopicPromptRevision(
            id=uuid.uuid4(),
            version=PROMPT_VERSION,
            template=prompt,
            template_sha256=prompt_digest,
            output_schema_version=OUTPUT_SCHEMA_VERSION,
        )
        db.session.add(prompt_revision)
    db.session.flush()
    return taxonomy, taxonomy_revision, prompt_revision


def _snapshot_core(args: argparse.Namespace):
    """Create a run with immutable inputs; returns the run or None (needs app context)."""
    from app import db
    from models import Report, TopicClassificationInput, TopicClassificationRun
    from utils.report_visibility import active_report_filter

    taxonomy, taxonomy_revision, prompt_revision = _get_or_create_revisions()
    query = Report.query
    if not args.include_hidden:
        query = query.filter(active_report_filter(Report))
    if args.report_id:
        query = query.filter(Report.id.in_(args.report_id))

    prepared_inputs = []
    skipped = 0
    for report in query.order_by(Report.id).yield_per(100):
        payload, content_digest, input_digest = build_classifier_input(
            report,
            taxonomy=taxonomy,
            taxonomy_sha256=taxonomy_revision.definition_sha256,
            prompt_version=prompt_revision.version,
            prompt_sha256=prompt_revision.template_sha256,
            output_schema_version=prompt_revision.output_schema_version,
            provider=args.provider,
            model=args.model,
            model_revision=args.model_revision,
        )
        already_snapshotted = (
            TopicClassificationInput.query.filter_by(
                report_source_uid=report.source_uid,
                classifier_input_sha256=input_digest,
            ).first()
            is not None
        )
        if already_snapshotted and not args.include_existing:
            skipped += 1
            continue
        prepared_inputs.append(
            (report, payload, content_digest, input_digest)
        )
        if len(prepared_inputs) >= args.limit:
            break

    if not prepared_inputs:
        db.session.commit()
        print(
            "No new immutable inputs found"
            f" ({skipped} identical inputs skipped)"
        )
        return None

    run = TopicClassificationRun(
        id=uuid.uuid4(),
        taxonomy_revision_id=taxonomy_revision.id,
        prompt_revision_id=prompt_revision.id,
        provider=args.provider,
        model=args.model,
        model_revision=args.model_revision,
        parameters={},
        code_revision=args.code_revision or _code_revision(),
        status="running",
        initiated_by=args.initiated_by,
    )
    db.session.add(run)
    db.session.flush()

    for report, payload, content_digest, input_digest in prepared_inputs:
        db.session.add(
            TopicClassificationInput(
                id=uuid.uuid4(),
                run_id=run.id,
                report_id=report.id,
                report_source_uid=report.source_uid,
                report_content_sha256=content_digest,
                classifier_input_sha256=input_digest,
                payload=payload,
            )
        )

    run.status = "queued"
    db.session.commit()
    print(
        f"Created run {run.id} with {len(prepared_inputs)} immutable inputs"
        f" ({skipped} identical inputs skipped)"
    )
    return run


def snapshot_reports(args: argparse.Namespace) -> int:
    from app import app

    with app.app_context():
        _snapshot_core(args)
        return 0


def classify_run(args: argparse.Namespace) -> int:
    from app import app, db
    from models import TopicClassificationRun

    from .classifier import classify_pending_inputs

    with app.app_context():
        run = db.session.get(TopicClassificationRun, uuid.UUID(args.run_id))
        if run is None:
            raise SystemExit(f"Topic classification run not found: {args.run_id}")
        completed, failed = classify_pending_inputs(
            db.session,
            run,
            limit=args.limit,
        )
        print(
            f"Classified {completed} inputs for run {run.id}; "
            f"{failed} failed; status={run.status}"
        )
        return 1 if failed else 0


def _build_adjudicator(args: argparse.Namespace):
    if args.no_adjudicator:
        return None
    from .adjudicator import TopicAdjudicator

    return TopicAdjudicator(model=args.adjudicator_model)


def auto_review(args: argparse.Namespace) -> int:
    from app import app, db
    from models import TopicClassificationRun

    from .auto_review import auto_review_run

    with app.app_context():
        run = db.session.get(TopicClassificationRun, uuid.UUID(args.run_id))
        if run is None:
            raise SystemExit(f"Topic classification run not found: {args.run_id}")
        completed, failed = auto_review_run(
            db.session,
            run,
            limit=args.limit,
            adjudicator=_build_adjudicator(args),
            confidence_threshold=args.confidence_threshold,
            sample_rate=args.sample_rate,
        )
        print(
            f"Auto-reviewed {completed} inputs for run {run.id}; {failed} failed"
            " and remain pending for human review"
        )
        return 1 if failed else 0


def shadow_eval_command(args: argparse.Namespace) -> int:
    from app import app, db

    from .shadow_eval import shadow_eval

    with app.app_context():
        summary = shadow_eval(
            db.session,
            limit=args.limit,
            adjudicator=_build_adjudicator(args),
            confidence_threshold=args.confidence_threshold,
        )
    overall = summary["overall"]
    print(
        f"Compared {summary['reviewsCompared']} human-reviewed reports"
        f" ({overall['total']} topic decisions)"
    )
    print(
        f"Agreement: {overall['agree']}/{overall['total']}"
        f" ({overall['agreementRate']});"
        f" false includes: {overall['falseIncludes']};"
        f" missed includes: {overall['missedIncludes']};"
        f" defaulted excludes: {overall['defaultedExcludes']};"
        f" adjudicated: {overall['adjudicated']}"
    )
    print(f"{'topic':40} {'total':>6} {'agree':>6} {'false+':>7} {'missed':>7}")
    for topic_key, stats in summary["perTopic"].items():
        print(
            f"{topic_key:40} {stats['total']:>6} {stats['agree']:>6}"
            f" {stats['falseIncludes']:>7} {stats['missedIncludes']:>7}"
        )
    if args.output:
        output_path = Path(args.output).expanduser()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Wrote detailed results to {output_path}")
    disagreements = overall["falseIncludes"] + overall["missedIncludes"]
    return 1 if disagreements and args.fail_on_disagreement else 0


def run_pipeline(args: argparse.Namespace) -> int:
    """Snapshot, classify, auto-review, and optionally export in one pass."""
    from app import app, db

    from .auto_review import auto_review_run
    from .classifier import classify_pending_inputs

    export_args = [args.private_key, args.key_id, args.output]
    if any(export_args) and not all(export_args):
        raise SystemExit(
            "Export requires --private-key, --key-id, and --output together"
        )

    with app.app_context():
        run = _snapshot_core(args)
        if run is None:
            return 0
        classified, classify_failed = classify_pending_inputs(
            db.session, run, limit=args.limit
        )
        print(
            f"Classified {classified} inputs for run {run.id}; "
            f"{classify_failed} failed; status={run.status}"
        )
        reviewed, review_failed = auto_review_run(
            db.session,
            run,
            limit=args.limit,
            adjudicator=_build_adjudicator(args),
            confidence_threshold=args.confidence_threshold,
            sample_rate=args.sample_rate,
        )
        print(
            f"Auto-reviewed {reviewed} inputs; {review_failed} failed"
            " and remain pending for human review"
        )
        if classify_failed or review_failed:
            print("Skipping export because some inputs are not reviewed")
            return 1
        if not all(export_args):
            return 0

        from .exporter import (
            build_reviewed_bundle,
            load_private_key,
            validate_bundle,
            verify_bundle_signature,
            write_and_record_bundle,
        )

        private_key = load_private_key(Path(args.private_key).expanduser())
        bundle = build_reviewed_bundle(
            db.session,
            run,
            created_by=args.initiated_by,
            private_key=private_key,
            key_id=args.key_id,
        )
        contract_path = Path(args.schema).expanduser() if args.schema else None
        validate_bundle(bundle, contract_path)
        verify_bundle_signature(bundle, private_key.public_key())
        record = write_and_record_bundle(
            db.session,
            bundle,
            Path(args.output).expanduser(),
            taxonomy_revision_id=run.taxonomy_revision_id,
            created_by=args.initiated_by,
            force=args.force,
        )
        try:
            db.session.commit()
        except Exception:
            db.session.rollback()
            raise
        print(
            f"Created signed bundle {record.bundle_id} at {record.path} "
            f"with {record.report_count} reports and "
            f"{record.assignment_count} assignments"
        )
        return 0


def generate_keys(args: argparse.Namespace) -> int:
    from .exporter import generate_signing_keypair

    private_path = Path(args.private_key).expanduser()
    public_path = Path(args.public_key).expanduser()
    generate_signing_keypair(
        private_path,
        public_path,
        force=args.force,
    )
    print(f"Created Ed25519 private key at {private_path}")
    print(f"Created Ed25519 public key at {public_path}")
    return 0


def export_run(args: argparse.Namespace) -> int:
    from app import app, db
    from models import TopicClassificationRun

    from .exporter import (
        build_reviewed_bundle,
        load_private_key,
        validate_bundle,
        verify_bundle_signature,
        write_and_record_bundle,
    )

    output_path = Path(args.output).expanduser()
    contract_path = Path(args.schema).expanduser() if args.schema else None
    private_key = load_private_key(Path(args.private_key).expanduser())
    with app.app_context():
        run = db.session.get(TopicClassificationRun, uuid.UUID(args.run_id))
        if run is None:
            raise SystemExit(f"Topic classification run not found: {args.run_id}")
        bundle = build_reviewed_bundle(
            db.session,
            run,
            created_by=args.created_by,
            private_key=private_key,
            key_id=args.key_id,
            report_ids=args.report_id,
        )
        validate_bundle(bundle, contract_path)
        verify_bundle_signature(bundle, private_key.public_key())
        record = write_and_record_bundle(
            db.session,
            bundle,
            output_path,
            taxonomy_revision_id=run.taxonomy_revision_id,
            created_by=args.created_by,
            force=args.force,
        )
        try:
            db.session.commit()
        except Exception:
            db.session.rollback()
            raise
        print(
            f"Created signed bundle {record.bundle_id} at {record.path} "
            f"with {record.report_count} reports and "
            f"{record.assignment_count} assignments"
        )
        return 0


def verify_export(args: argparse.Namespace) -> int:
    from .exporter import load_public_key, validate_bundle, verify_bundle_signature

    bundle_path = Path(args.bundle).expanduser()
    contract_path = Path(args.schema).expanduser() if args.schema else None
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    validate_bundle(bundle, contract_path)
    verify_bundle_signature(
        bundle,
        load_public_key(Path(args.public_key).expanduser()),
    )
    print(
        f"Bundle {bundle['bundleId']} passed contract, digest, and signature checks"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    snapshot = subparsers.add_parser(
        "snapshot", help="Create an immutable classification run and inputs"
    )
    snapshot.add_argument("--report-id", action="append", type=int)
    snapshot.add_argument("--limit", type=int, default=100)
    snapshot.add_argument("--provider", default="openai")
    snapshot.add_argument("--model", default="gpt-5-mini")
    snapshot.add_argument("--model-revision")
    snapshot.add_argument("--initiated-by", required=True)
    snapshot.add_argument("--code-revision")
    snapshot.add_argument("--include-hidden", action="store_true")
    snapshot.add_argument(
        "--include-existing",
        action="store_true",
        help="Include reports whose exact classifier input was already snapshotted",
    )
    snapshot.set_defaults(handler=snapshot_reports)
    classify = subparsers.add_parser(
        "classify", help="Classify pending immutable inputs for a run"
    )
    classify.add_argument("--run-id", required=True)
    classify.add_argument("--limit", type=int, default=100)
    classify.set_defaults(handler=classify_run)

    def add_auto_review_arguments(subparser):
        subparser.add_argument(
            "--confidence-threshold",
            type=float,
            default=0.6,
            help="Include proposals below this self-score are adjudicated",
        )
        subparser.add_argument(
            "--adjudicator-model",
            default="gpt-5-mini",
            help="Model used for second-pass adjudication of disputed topics",
        )
        subparser.add_argument(
            "--no-adjudicator",
            action="store_true",
            help="Skip the adjudication pass; disputed topics default to exclude",
        )
        subparser.add_argument(
            "--sample-rate",
            type=float,
            default=0.1,
            help="Fraction of clean reviews flagged 'sampled' for monitoring audits",
        )

    review = subparsers.add_parser(
        "auto-review",
        help="Complete agent reviews for a run; disputed topics default to exclude",
    )
    review.add_argument("--run-id", required=True)
    review.add_argument("--limit", type=int, default=100)
    add_auto_review_arguments(review)
    review.set_defaults(handler=auto_review)

    shadow = subparsers.add_parser(
        "shadow-eval",
        help="Replay the auto-reviewer against completed human reviews (no writes)",
    )
    shadow.add_argument("--limit", type=int, default=1000)
    shadow.add_argument("--output", help="Optional path for a detailed JSON report")
    shadow.add_argument(
        "--fail-on-disagreement",
        action="store_true",
        help="Exit non-zero when the agent disagrees with any human decision",
    )
    add_auto_review_arguments(shadow)
    shadow.set_defaults(handler=shadow_eval_command)

    pipeline = subparsers.add_parser(
        "pipeline",
        help="Snapshot, classify, auto-review, and optionally export in one pass",
    )
    pipeline.add_argument("--report-id", action="append", type=int)
    pipeline.add_argument("--limit", type=int, default=100)
    pipeline.add_argument("--provider", default="openai")
    pipeline.add_argument("--model", default="gpt-5-mini")
    pipeline.add_argument("--model-revision")
    pipeline.add_argument("--initiated-by", required=True)
    pipeline.add_argument("--code-revision")
    pipeline.add_argument("--include-hidden", action="store_true")
    pipeline.add_argument(
        "--include-existing",
        action="store_true",
        help="Include reports whose exact classifier input was already snapshotted",
    )
    add_auto_review_arguments(pipeline)
    pipeline.add_argument("--output", help="Bundle path; enables the export step")
    pipeline.add_argument("--private-key")
    pipeline.add_argument("--key-id")
    pipeline.add_argument("--schema")
    pipeline.add_argument("--force", action="store_true")
    pipeline.set_defaults(handler=run_pipeline)
    keygen = subparsers.add_parser(
        "keygen", help="Create an Ed25519 signing key pair"
    )
    keygen.add_argument("--private-key", required=True)
    keygen.add_argument("--public-key", required=True)
    keygen.add_argument("--force", action="store_true")
    keygen.set_defaults(handler=generate_keys)
    export = subparsers.add_parser(
        "export", help="Create a contract-validated signed reviewed bundle"
    )
    export.add_argument("--run-id", required=True)
    export.add_argument("--report-id", action="append", type=int)
    export.add_argument("--output", required=True)
    export.add_argument("--created-by", required=True)
    export.add_argument("--private-key", required=True)
    export.add_argument("--key-id", required=True)
    export.add_argument("--schema")
    export.add_argument("--force", action="store_true")
    export.set_defaults(handler=export_run)
    verify = subparsers.add_parser(
        "verify", help="Verify an exported bundle contract and signature"
    )
    verify.add_argument("--bundle", required=True)
    verify.add_argument("--public-key", required=True)
    verify.add_argument("--schema")
    verify.set_defaults(handler=verify_export)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
