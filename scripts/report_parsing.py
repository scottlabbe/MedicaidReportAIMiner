"""Report parsing commands.

The pilot and rescore commands write only under tmp/. preserve-approval copies
the reviewed decision and summaries into the reconciliation run ledger once;
pilot-verify checks that preserved copy.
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
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())

