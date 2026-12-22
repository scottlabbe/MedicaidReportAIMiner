"""Report parsing commands.

The pilot and rescore commands write only under tmp/. preserve-approval copies
the reviewed decision and summaries into the reconciliation run ledger once;
pilot-verify checks that preserved copy.

Production commands:
    python -m scripts.report_parsing status
    python -m scripts.report_parsing enqueue --asset-uid <uuid> --dry-run
    python -m scripts.report_parsing enqueue --run-uid <reviewed-run-uid>
    python -m scripts.report_parsing work --drain
    python -m scripts.report_parsing show --report-id 123 --page 12
    python -m scripts.report_parsing verify --all-parses
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def command_pilot(args: argparse.Namespace) -> int:
    from services.report_parsing.pilot import run_pilot

    pilot_dir = run_pilot(
        output=args.output,
        models_path=args.models_path,
        sample_size=args.sample_size,
        resume_uid=args.resume,
        selection_from=args.selection_from,
        variant_assets=args.variant_assets,
        variant_pages=args.variant_pages,
        include_mps=not args.no_mps,
    )
    print(pilot_dir)
    return 0


def command_rescore(args: argparse.Namespace) -> int:
    from services.report_parsing.pilot import rescore_pilot

    print(rescore_pilot(output=args.output, pilot_uid=args.pilot_uid))
    return 0


def _print_json(value) -> None:
    import json

    print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, default=str))


def command_preserve_approval(args: argparse.Namespace) -> int:
    from services.report_parsing.approval import preserve_pilot_approval

    result = preserve_pilot_approval(args.pilot_uid, args.validation_uid, actor=args.actor)
    _print_json(result)
    return 0


def command_pilot_verify(args: argparse.Namespace) -> int:
    from services.report_parsing.approval import ApprovalError, verify_preserved_approval

    try:
        result = verify_preserved_approval(args.pilot_uid)
    except ApprovalError as error:
        _print_json({"pilot_uid": args.pilot_uid, "verified": False, "error": str(error)})
        return 1
    _print_json(result)
    return 0


def _with_session(action) -> int:
    """Run a production command inside the app context. Docling is never imported here."""

    from app import app, db

    with app.app_context():
        return action(db.session)


def command_status(args: argparse.Namespace) -> int:
    from services.report_parsing.resolve import parsing_status
    from services.report_parsing.verification import latest_verification

    def action(session) -> int:
        _print_json({**parsing_status(session), "last_full_verification": latest_verification(PROJECT_ROOT)})
        return 0

    return _with_session(action)


def command_enqueue(args: argparse.Namespace) -> int:
    from services.report_parsing.jobs import ProposalError, apply_proposal, propose

    targets = (args.asset_uid is not None) + (args.report_id is not None) + bool(args.all_assets)
    if args.run_uid and (targets or args.dry_run):
        print("--run-uid applies a reviewed proposal and takes no target or --dry-run", file=sys.stderr)
        return 2
    if not args.run_uid and not (args.dry_run and targets == 1):
        print(
            "choose one target with --dry-run, then apply it with --run-uid", file=sys.stderr
        )
        return 2

    def action(session) -> int:
        try:
            if args.run_uid:
                result = apply_proposal(session, args.run_uid, root=PROJECT_ROOT, actor=args.actor)
            else:
                result = propose(
                    session,
                    root=PROJECT_ROOT,
                    asset_uid=args.asset_uid,
                    report_id=args.report_id,
                    all_assets=args.all_assets,
                    actor=args.actor,
                )
        except ProposalError as error:
            print(str(error), file=sys.stderr)
            return 1
        _print_json(result)
        return 0

    return _with_session(action)


def command_work(args: argparse.Namespace) -> int:
    import json

    from services.report_parsing.converter import ConverterError
    from services.report_parsing.jobs import WorkerBusy
    from services.report_parsing.service import drain

    def action(session) -> int:
        try:
            totals = drain(
                session,
                root=PROJECT_ROOT,
                max_jobs=args.max_jobs,
                emit=lambda event: print(json.dumps(event, default=str), flush=True),
            )
        except WorkerBusy as error:
            print(str(error), file=sys.stderr)
            return 3
        except ConverterError as error:
            print(f"converter did not start ({error.error_class}): {error}", file=sys.stderr)
            return 1
        print(json.dumps({"summary": totals}))
        return 1 if totals["failed"] or totals["lease_lost"] else 0

    return _with_session(action)


def command_show(args: argparse.Namespace) -> int:
    from services.report_parsing.resolve import show_report

    def action(session) -> int:
        try:
            result = show_report(
                session, args.report_id, root=PROJECT_ROOT, page=args.page, block_ref=args.block_ref
            )
        except LookupError as error:
            print(str(error), file=sys.stderr)
            return 1
        _print_json(result)
        return 0

    return _with_session(action)


def command_anchor(args: argparse.Namespace) -> int:
    from services.report_parsing.anchoring import apply_anchors, propose_anchors
    from services.report_parsing.jobs import ProposalError

    targets = (args.report_id is not None) + bool(args.all_reports)
    if args.run_uid and (targets or args.dry_run) or not args.run_uid and not (args.dry_run and targets == 1):
        print("choose one target with --dry-run, then apply it with --run-uid", file=sys.stderr)
        return 2

    def action(session) -> int:
        try:
            if args.run_uid:
                result = apply_anchors(session, args.run_uid, root=PROJECT_ROOT)
            else:
                result = propose_anchors(session, root=PROJECT_ROOT, report_id=args.report_id)
        except ProposalError as error:
            print(str(error), file=sys.stderr)
            return 1
        _print_json(result)
        return 0

    return _with_session(action)


def command_verify(args: argparse.Namespace) -> int:
    from services.report_parsing.anchoring import anchor_problems
    from services.report_parsing.verification import verify_parses

    def action(session) -> int:
        result = verify_parses(
            session, root=PROJECT_ROOT, asset_uid=args.asset_uid, report_id=args.report_id
        )
        if args.all_parses:
            result["anchor_problems"] = {
                name: {"count": len(items), "first": items[:5]}
                for name, items in anchor_problems(session, PROJECT_ROOT).items()
            }
            result["passed"] = result["passed"] and not result["anchor_problems"]
        _print_json(result)
        return 0 if result["passed"] else 1

    return _with_session(action)


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    pilot = subparsers.add_parser(
        "pilot",
        help="Run or resume the tmp-only Docling review pilot",
    )
    pilot.add_argument("--output", default="tmp/report_parsing/pilot")
    pilot.add_argument(
        "--models-path",
        default="tmp/report_parsing/docling-2.150.1/models",
    )
    pilot.add_argument("--sample-size", type=int, default=15)
    pilot.add_argument("--resume", help="Resume an existing pilot UID")
    pilot.add_argument(
        "--selection-from",
        help="Start a new pilot that reuses the sample of an earlier pilot UID "
        "(re-resolved through the PDF locator)",
    )
    pilot.add_argument(
        "--variant-assets",
        type=int,
        default=4,
        help="Reports used for recipe, determinism, and device comparisons (0 to skip)",
    )
    pilot.add_argument(
        "--variant-pages",
        type=int,
        default=12,
        help="Pages per comparison window; the window with the most tables is used",
    )
    pilot.add_argument(
        "--no-mps",
        action="store_true",
        help="Skip the Apple GPU (MPS) device comparison",
    )
    pilot.set_defaults(handler=command_pilot)

    rescore = subparsers.add_parser(
        "rescore",
        help="Recompute quality checks and the review site from saved Docling JSON",
    )
    rescore.add_argument("pilot_uid")
    rescore.add_argument("--output", default="tmp/report_parsing/pilot")
    rescore.set_defaults(handler=command_rescore)

    preserve = subparsers.add_parser(
        "preserve-approval",
        help="Copy the approved pilot decision and summaries into "
        "storage/reconciliation/runs/<pilot_uid>/ (once, immutable)",
    )
    preserve.add_argument("--pilot-uid", required=True, help="Pilot UID holding the decision record")
    preserve.add_argument(
        "--validation-uid", required=True, help="Corpus-validation pilot UID named by the decision"
    )
    preserve.add_argument("--actor", help="Identity recorded in the manifest")
    preserve.set_defaults(handler=command_preserve_approval)

    verify = subparsers.add_parser(
        "pilot-verify", help="Verify a preserved pilot approval against its manifest"
    )
    verify.add_argument("--pilot-uid", required=True)
    verify.set_defaults(handler=command_pilot_verify)

    status = subparsers.add_parser("status", help="Count reports and parses by state")
    status.set_defaults(handler=command_status)

    enqueue = subparsers.add_parser(
        "enqueue", help="Propose parse work (--dry-run), then apply a reviewed run UID"
    )
    enqueue.add_argument("--asset-uid")
    enqueue.add_argument("--report-id", type=int)
    enqueue.add_argument("--all-assets", action="store_true")
    enqueue.add_argument("--dry-run", action="store_true", help="Write a proposal; change no rows")
    enqueue.add_argument("--run-uid", help="Apply this reviewed proposal")
    enqueue.add_argument("--actor", help="Identity recorded on the work items")
    enqueue.set_defaults(handler=command_enqueue)

    work = subparsers.add_parser("work", help="Parse pending work in this process")
    work.add_argument("--drain", action="store_true", required=True, help="Stop when no work is left")
    work.add_argument("--max-jobs", type=_positive)
    work.set_defaults(handler=command_work)

    anchor = subparsers.add_parser(
        "anchor", help="Match findings, recommendations, and objectives to source passages"
    )
    anchor.add_argument("--all-reports", action="store_true")
    anchor.add_argument("--report-id", type=int)
    anchor.add_argument("--dry-run", action="store_true", help="Write a proposal; change no rows")
    anchor.add_argument("--run-uid", help="Apply this reviewed proposal")
    anchor.set_defaults(handler=command_anchor)

    show = subparsers.add_parser("show", help="Resolve a report to its parsed content")
    show.add_argument("--report-id", type=int, required=True)
    show.add_argument("--page", type=_positive)
    show.add_argument("--block-ref", help="For example '#/texts/41'")
    show.set_defaults(handler=command_show)

    verify_parsed = subparsers.add_parser("verify", help="Verify completed parses and bundles")
    scope = verify_parsed.add_mutually_exclusive_group(required=True)
    scope.add_argument("--all-parses", action="store_true")
    scope.add_argument("--report-id", type=int)
    scope.add_argument("--asset-uid")
    verify_parsed.set_defaults(handler=command_verify)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())

