"""Propose and apply report visibility decisions from a reviewed PDF recovery CSV."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import getpass
import hashlib
import json
from pathlib import Path
import sys
import uuid


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from services.pdf_assets.inventory import _atomic_json, _write_jsonl, load_jsonl  # noqa: E402


REQUIRED_COLUMNS = {"report_id", "report_source_uid", "hidden", "action"}


def _is_true(value: str | None) -> bool:
    return (value or "").strip().casefold() in {"1", "true", "yes", "y"}


def _proposal_action(csv_action: str, currently_hidden: bool, hide_unavailable: bool) -> str:
    action = (csv_action or "").strip().casefold()
    if currently_hidden:
        return "skip_already_hidden"
    if action in {"hidden", "should be hidden"}:
        return "exclude"
    if action == "no longer available" and hide_unavailable:
        return "exclude_unavailable"
    return "no_change"


def propose(csv_path: str, *, hide_unavailable: bool = False) -> dict:
    from app import app, db
    from models import Report

    source = Path(csv_path).expanduser().resolve()
    raw_bytes = source.read_bytes()
    source_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    with source.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        columns = set(reader.fieldnames or [])
        missing = REQUIRED_COLUMNS - columns
        if missing:
            raise ValueError(f"review CSV is missing columns: {sorted(missing)}")
        csv_rows = list(reader)

    seen_report_ids: set[int] = set()
    decisions: list[dict] = []
    with app.app_context():
        for csv_row in csv_rows:
            report_id = int(csv_row["report_id"])
            if report_id in seen_report_ids:
                raise ValueError(f"duplicate report_id in review CSV: {report_id}")
            seen_report_ids.add(report_id)
            report = db.session.get(Report, report_id)
            if report is None:
                raise ValueError(f"report not found: {report_id}")
            expected_source_uid = str(csv_row["report_source_uid"]).strip()
            if str(report.source_uid) != expected_source_uid:
                raise ValueError(f"source UID changed for report {report_id}")
            if _is_true(csv_row.get("hidden")) != bool(report.hidden):
                raise ValueError(f"hidden state changed for report {report_id}")
            proposed_action = _proposal_action(
                csv_row.get("action", ""), bool(report.hidden), hide_unavailable
            )
            decisions.append({
                "report_id": report.id,
                "report_source_uid": str(report.source_uid),
                "report_title": report.report_title,
                "csv_action": (csv_row.get("action") or "").strip(),
                "csv_new_url": (csv_row.get("new_url") or "").strip(),
                "csv_filename": (csv_row.get("filename") or "").strip(),
                "previous_hidden": bool(report.hidden),
                "previous_lifecycle_status": report.lifecycle_status,
                "proposed_action": proposed_action,
            })

    run_id = uuid.uuid4()
    run_dir = PROJECT_ROOT / "storage/reconciliation/runs" / str(run_id)
    run_dir.mkdir(parents=True)
    decisions_path = run_dir / "visibility-decisions.jsonl"
    _write_jsonl(decisions_path, decisions)
    decisions_sha256 = hashlib.sha256(decisions_path.read_bytes()).hexdigest()
    summary = {
        "run_uid": str(run_id),
        "mode": "pdf_recovery_visibility_proposal",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_csv_name": source.name,
        "source_csv_sha256": source_sha256,
        "hide_unavailable": hide_unavailable,
        "decision_count": len(decisions),
        "action_counts": dict(sorted(Counter(
            decision["proposed_action"] for decision in decisions
        ).items())),
        "decisions_path": decisions_path.relative_to(PROJECT_ROOT).as_posix(),
        "decisions_sha256": decisions_sha256,
    }
    _atomic_json(run_dir / "visibility-summary.json", summary)
    return summary


def apply(run_uid: str, *, actor: str | None = None) -> dict:
    from app import app, db
    from models import Report
    from utils.report_visibility import LIFECYCLE_EXCLUDED

    run_id = uuid.UUID(run_uid)
    run_dir = PROJECT_ROOT / "storage/reconciliation/runs" / str(run_id)
    summary_path = run_dir / "visibility-summary.json"
    apply_summary_path = run_dir / "visibility-apply-summary.json"
    if apply_summary_path.is_file():
        return json.loads(apply_summary_path.read_text("utf-8"))
    summary = json.loads(summary_path.read_text("utf-8"))
    decisions_path = PROJECT_ROOT / summary["decisions_path"]
    digest = hashlib.sha256(decisions_path.read_bytes()).hexdigest()
    if digest != summary["decisions_sha256"]:
        raise ValueError("visibility decision digest does not match reviewed run")
    decisions = load_jsonl(decisions_path)
    actor = actor or getpass.getuser()
    results: list[dict] = []

    with app.app_context():
        for decision in decisions:
            action = decision["proposed_action"]
            if action not in {"exclude", "exclude_unavailable"}:
                results.append({
                    "report_id": decision["report_id"],
                    "outcome": "skipped",
                    "reason": action,
                })
                continue
            try:
                report = db.session.get(Report, decision["report_id"])
                if report is None:
                    raise ValueError("report no longer exists")
                if str(report.source_uid) != decision["report_source_uid"]:
                    raise ValueError("report source UID changed after proposal")
                if report.hidden:
                    results.append({
                        "report_id": report.id,
                        "outcome": "already_excluded",
                    })
                    continue
                if report.lifecycle_status != decision["previous_lifecycle_status"]:
                    raise ValueError("report lifecycle changed after proposal")
                report.hidden = True
                report.lifecycle_status = LIFECYCLE_EXCLUDED
                if action == "exclude_unavailable":
                    report.exclusion_reason = "Source document is not publicly available"
                else:
                    report.exclusion_reason = "Excluded during PDF recovery review"
                report.exclusion_note = (
                    f"Reviewed CSV {summary['source_csv_name']}; decision run {run_id}"
                )
                report.excluded_by = actor
                report.excluded_at = datetime.now(timezone.utc)
                db.session.commit()
                results.append({"report_id": report.id, "outcome": "excluded"})
            except Exception as exc:
                db.session.rollback()
                results.append({
                    "report_id": decision["report_id"],
                    "outcome": "failed",
                    "error": f"{type(exc).__name__}: {str(exc)[:1000]}",
                })

    results_path = run_dir / "visibility-results.jsonl"
    _write_jsonl(results_path, results)
    counts = dict(sorted(Counter(result["outcome"] for result in results).items()))
    final_summary = {
        **summary,
        "applied_at": datetime.now(timezone.utc).isoformat(),
        "actor": actor,
        "apply_counts": counts,
        "results_path": results_path.relative_to(PROJECT_ROOT).as_posix(),
    }
    _atomic_json(apply_summary_path, final_summary)
    return final_summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    propose_parser = subparsers.add_parser("propose")
    propose_parser.add_argument("--csv", required=True)
    propose_parser.add_argument("--hide-unavailable", action="store_true")
    apply_parser = subparsers.add_parser("apply")
    apply_parser.add_argument("--run-uid", required=True)
    apply_parser.add_argument("--actor")
    args = parser.parse_args()
    if args.command == "propose":
        result = propose(args.csv, hide_unavailable=args.hide_unavailable)
    else:
        result = apply(args.run_uid, actor=args.actor)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
