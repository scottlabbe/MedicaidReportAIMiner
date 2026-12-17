"""Inventory, locate, reconcile, and verify report PDF assets.

Examples:
    python -m scripts.pdf_assets inventory --all-reports
    python -m scripts.pdf_assets locate --report-id 123
    python -m scripts.pdf_assets missing --format csv
    python -m scripts.pdf_assets reconcile --dry-run
    python -m scripts.pdf_assets reconcile --apply --run-uid <uuid>
    python -m scripts.pdf_assets verify --all-reports
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import uuid


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _report_query(visible_only: bool):
    from app import db
    from models import Report, ReportAssetLink
    from services.pdf_assets.registration import asset_tables_available
    from sqlalchemy.orm import selectinload

    query = Report.query.order_by(Report.id)
    if asset_tables_available(db.session):
        query = query.options(
            selectinload(Report.asset_links).selectinload(ReportAssetLink.asset)
        )
    if visible_only:
        query = query.filter(Report.hidden.is_(False))
    return query.all()


def _print_json(value) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, default=str))


def _emit_text(value: str, output: str | None = None) -> None:
    if not output:
        print(value, end="" if value.endswith("\n") else "\n")
        return
    destination = (PROJECT_ROOT / output).resolve()
    if destination != PROJECT_ROOT and PROJECT_ROOT not in destination.parents:
        raise ValueError("output path must stay inside the project root")
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def command_inventory(args) -> int:
    from services.pdf_assets.inventory import create_inventory_run

    reports = _report_query(args.visible_only)
    result = create_inventory_run(
        reports,
        mode="inventory",
        project_root=PROJECT_ROOT,
    )
    _print_json(result["summary"])
    return 0


def command_missing(args) -> int:
    from services.pdf_assets.inventory import create_inventory_run

    result = create_inventory_run(
        _report_query(args.visible_only),
        mode="inventory",
        project_root=PROJECT_ROOT,
    )
    unresolved = [
        row for row in result["reports"]
        if row["status"] not in {"verified_asset", "verified_legacy"}
    ]
    fields = [
        "report_id",
        "report_source_uid",
        "report_title",
        "hidden",
        "status",
        "source_url",
        "legacy_pdf_storage_path",
        "database_raw_sha256",
        "database_text_sha256",
        "selected_path",
        "proposed_action",
    ]
    if args.format == "json":
        payload = json.dumps(
            unresolved, ensure_ascii=False, indent=2, sort_keys=True, default=str
        ) + "\n"
    else:
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(unresolved)
        payload = stream.getvalue()
    _emit_text(payload, args.output)
    return 0


def command_locate(args) -> int:
    from models import Report, ReportAssetLink
    from services.pdf_assets.registration import asset_tables_available
    from utils.pdf_storage import pdf_relative_path, resolve_storage_path
    from app import db

    if args.report_id is not None:
        report = db.session.get(Report, args.report_id)
    else:
        try:
            source_uid = uuid.UUID(args.source_uid)
        except ValueError:
            print("source UID must be a valid UUID", file=sys.stderr)
            return 2
        report = Report.query.filter_by(source_uid=source_uid).one_or_none()
    if report is None:
        print("report not found", file=sys.stderr)
        return 2

    payload = {
        "report_id": report.id,
        "report_source_uid": str(report.source_uid),
        "report_title": report.report_title,
        "asset": None,
        "legacy_candidates": [],
    }
    if asset_tables_available(db.session):
        link = ReportAssetLink.query.filter(
            ReportAssetLink.report_id == report.id,
            ReportAssetLink.is_primary.is_(True),
            ReportAssetLink.superseded_at.is_(None),
            ReportAssetLink.review_status.in_(("verified", "provisional")),
        ).one_or_none()
        if link is not None:
            payload["asset"] = {
                "asset_uid": str(link.asset.id),
                "storage_key": link.asset.storage_key,
                "absolute_path": str((PROJECT_ROOT / link.asset.storage_key).resolve()),
                "raw_sha256": link.asset.raw_sha256,
                "text_sha256": link.asset.text_sha256,
                "validation_status": link.asset.validation_status,
                "review_status": link.review_status,
                "link_basis": link.link_basis,
            }
    candidates = []
    if report.pdf_storage_path:
        candidates.append(report.pdf_storage_path)
    if report.content_sha256:
        candidates.append(pdf_relative_path(report.content_sha256))
    for candidate in dict.fromkeys(candidates):
        path = Path(resolve_storage_path(candidate))
        payload["legacy_candidates"].append({
            "storage_path": candidate,
            "absolute_path": str(path),
            "exists": path.is_file(),
        })
    _print_json(payload)
    return 0


def command_reconcile(args) -> int:
    from app import db
    from services.pdf_assets.inventory import create_inventory_run
    from services.pdf_assets.reconciliation import apply_reconciliation_run

    if args.dry_run:
        result = create_inventory_run(
            _report_query(args.visible_only),
            mode="dry_run",
            project_root=PROJECT_ROOT,
        )
        _print_json(result["summary"])
        return 0
    result = apply_reconciliation_run(
        db.session,
        args.run_uid,
        actor=args.actor,
        project_root=PROJECT_ROOT,
    )
    _print_json(result)
    return 0


def command_verify(args) -> int:
    from app import db
    from models import ReportAssetLink
    from services.pdf_assets.inventory import create_inventory_run
    from services.pdf_assets.inventory import _atomic_json
    from services.pdf_assets.registration import asset_tables_available

    result = create_inventory_run(
        _report_query(args.visible_only),
        mode="verify",
        project_root=PROJECT_ROOT,
    )
    summary = result["summary"]
    unresolved = sum(
        count for status, count in summary["report_status_counts"].items()
        if status not in {"verified_asset", "verified_legacy"}
    )
    report_ids = [row["report_id"] for row in result["reports"]]
    ledger_available = asset_tables_available(db.session)
    ledger_link_count = 0
    if ledger_available and report_ids:
        ledger_link_count = ReportAssetLink.query.join(ReportAssetLink.asset).filter(
            ReportAssetLink.report_id.in_(report_ids),
            ReportAssetLink.is_primary.is_(True),
            ReportAssetLink.review_status == "verified",
            ReportAssetLink.superseded_at.is_(None),
            ReportAssetLink.asset.has(validation_status="verified_pdf"),
        ).count()
    ledger_unlinked = len(report_ids) - ledger_link_count
    summary["asset_ledger_available"] = ledger_available
    summary["verified_asset_link_count"] = ledger_link_count
    summary["asset_ledger_unlinked_report_count"] = ledger_unlinked
    summary["verification_passed"] = unresolved == 0 and ledger_unlinked == 0
    summary["unresolved_report_count"] = unresolved
    _atomic_json(PROJECT_ROOT / summary["run_directory"] / "summary.json", summary)
    _print_json(summary)
    return 0 if summary["verification_passed"] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_scope_options(subparser):
        scope = subparser.add_mutually_exclusive_group()
        scope.add_argument(
            "--all-reports",
            action="store_true",
            help="Include hidden and quarantined reports (the default).",
        )
        scope.add_argument(
            "--visible-only",
            action="store_true",
            help="Limit the command to non-hidden reports.",
        )

    inventory = subparsers.add_parser("inventory", help="Create a read-only inventory run")
    add_scope_options(inventory)
    inventory.set_defaults(handler=command_inventory)

    missing = subparsers.add_parser("missing", help="List unresolved report PDFs")
    add_scope_options(missing)
    missing.add_argument("--format", choices=("csv", "json"), default="json")
    missing.add_argument(
        "--output",
        help="Atomically write the queue to a project-relative path instead of stdout",
    )
    missing.set_defaults(handler=command_missing)

    locate = subparsers.add_parser("locate", help="Locate the PDF for one report")
    identity = locate.add_mutually_exclusive_group(required=True)
    identity.add_argument("--report-id", type=int)
    identity.add_argument("--source-uid")
    locate.set_defaults(handler=command_locate)

    reconcile = subparsers.add_parser("reconcile", help="Propose or apply exact-hash links")
    mode = reconcile.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--apply", action="store_true")
    reconcile.add_argument("--run-uid", help="Reviewed dry-run UUID; required with --apply")
    reconcile.add_argument("--actor", help="Identity recorded on applied links")
    add_scope_options(reconcile)
    reconcile.set_defaults(handler=command_reconcile)

    verify = subparsers.add_parser("verify", help="Verify complete report PDF coverage")
    add_scope_options(verify)
    verify.set_defaults(handler=command_verify)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "reconcile" and args.apply and not args.run_uid:
        parser.error("reconcile --apply requires --run-uid from a reviewed dry run")

    from app import app

    with app.app_context():
        return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
