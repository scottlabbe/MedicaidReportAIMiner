#!/usr/bin/env python3
"""Plan and record source coverage for Medicaid report discovery.

The CSV is intentionally a current-state table, not a run log. A completed
source advances its coverage watermark. Partial and failed checks never do.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REGISTRY = ROOT / ".agents/skills/medicaid-report-discovery/references/source-registry.json"
DEFAULT_COVERAGE = ROOT / "storage/discovery/source-coverage.csv"
DEFAULT_PLAN = ROOT / "storage/discovery/temp/coverage-plan.json"

WEEKLY_SOURCE_IDS = {
    "hhs-oig-medicaid",
    "gao-medicaid",
    "cms-program-integrity-reports",
    "medicaid-managed-care-reporting",
    "federal-audit-clearinghouse-medicaid",
    "ca-auditor-medi-cal",
    "mo-state-auditor",
    "ny-osc-medicaid",
    "oh-auditor-medicaid",
    "or-audits-division",
}

COVERAGE_FIELDS = [
    "source_id",
    "last_attempted_at",
    "requested_window_start",
    "requested_window_end",
    "coverage_status",
    "last_complete_through",
    "next_page_or_cursor",
    "last_error",
    "candidate_count",
]


@dataclass(frozen=True)
class CoverageOptions:
    bootstrap_days: int = 45
    overlap_days: int = 7
    cohort_count: int = 3


def parse_date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as error:
        raise ValueError(f"invalid ISO date: {value}") from error


def load_registry(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    sources = payload.get("sources")
    if not isinstance(sources, list) or not sources:
        raise ValueError("source registry must contain a non-empty sources array")
    ids = [source.get("id") for source in sources]
    if any(not isinstance(source_id, str) or not source_id for source_id in ids):
        raise ValueError("every registry source must have an id")
    if len(ids) != len(set(ids)):
        raise ValueError("source registry contains duplicate ids")
    return sources


def load_coverage(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != COVERAGE_FIELDS:
            raise ValueError("coverage CSV has unexpected columns")
        rows = list(reader)
    return {row["source_id"]: row for row in rows}


def source_cohorts(sources: list[dict[str, Any]], cohort_count: int) -> dict[str, int]:
    rotating = [source["id"] for source in sources if source["id"] not in WEEKLY_SOURCE_IDS]
    return {source_id: index % cohort_count for index, source_id in enumerate(rotating)}


def planned_window(
    as_of: date,
    coverage_row: dict[str, str] | None,
    options: CoverageOptions,
) -> tuple[date, date]:
    if coverage_row and coverage_row.get("last_complete_through"):
        complete_through = parse_date(coverage_row["last_complete_through"])
        start = complete_through - timedelta(days=max(options.overlap_days - 1, 0))
    elif coverage_row and coverage_row.get("requested_window_start"):
        start = parse_date(coverage_row["requested_window_start"])
    else:
        start = as_of - timedelta(days=max(options.bootstrap_days - 1, 0))
    return min(start, as_of), as_of


def build_plan(
    sources: list[dict[str, Any]],
    coverage: dict[str, dict[str, str]],
    as_of: date,
    options: CoverageOptions = CoverageOptions(),
) -> dict[str, Any]:
    cohort = as_of.isocalendar().week % options.cohort_count
    cohorts = source_cohorts(sources, options.cohort_count)
    planned: list[dict[str, Any]] = []

    for source in sources:
        source_id = source["id"]
        prior = coverage.get(source_id)
        retry = bool(prior and prior.get("coverage_status") in {"partial", "failed"})
        is_weekly = source_id in WEEKLY_SOURCE_IDS
        source_cohort = cohorts.get(source_id)
        if not (is_weekly or retry or source_cohort == cohort):
            continue
        window_start, window_end = planned_window(as_of, prior, options)
        planned.append({
            "source_id": source_id,
            "organization": source.get("organization"),
            "jurisdiction": source.get("jurisdiction"),
            "landing_page": source.get("landingPage"),
            "include_terms": source.get("includeTerms", []),
            "known_access_limitations": source.get("knownAccessLimitations"),
            "window_start": window_start.isoformat(),
            "window_end": window_end.isoformat(),
            "cadence": "weekly" if is_weekly else f"cohort-{source_cohort + 1}",
            "retrying_incomplete_check": retry,
        })

    identity = json.dumps(
        [{"source_id": item["source_id"], "window_start": item["window_start"], "window_end": item["window_end"]}
         for item in planned],
        sort_keys=True,
        separators=(",", ":"),
    )
    return {
        "schema_version": 1,
        "plan_id": hashlib.sha256(identity.encode("utf-8")).hexdigest(),
        "as_of": as_of.isoformat(),
        "cohort": cohort + 1,
        "cohort_count": options.cohort_count,
        "sources": planned,
    }


def validate_results(plan: dict[str, Any], payload: dict[str, Any]) -> list[dict[str, Any]]:
    if payload.get("plan_id") != plan.get("plan_id"):
        raise ValueError("coverage result plan_id does not match the plan")
    results = payload.get("results")
    if not isinstance(results, list):
        raise ValueError("coverage results must contain a results array")

    planned = {item["source_id"]: item for item in plan["sources"]}
    seen: set[str] = set()
    for result in results:
        if not isinstance(result, dict):
            raise ValueError("every coverage result must be an object")
        source_id = result.get("source_id")
        if source_id not in planned:
            raise ValueError(f"unplanned source in coverage results: {source_id}")
        if source_id in seen:
            raise ValueError(f"duplicate coverage result: {source_id}")
        seen.add(source_id)
        if result.get("status") not in {"complete", "partial", "failed"}:
            raise ValueError(f"invalid coverage status for {source_id}")
        if result.get("status") != "complete" and not str(result.get("detail", "")).strip():
            raise ValueError(f"partial or failed result requires detail: {source_id}")
        count = result.get("candidate_count", 0)
        if not isinstance(count, int) or count < 0:
            raise ValueError(f"candidate_count must be a non-negative integer: {source_id}")

    missing = sorted(set(planned) - seen)
    if missing:
        raise ValueError(f"coverage results missing planned sources: {', '.join(missing)}")
    return results


def write_coverage(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COVERAGE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def record_results(
    sources: list[dict[str, Any]],
    coverage: dict[str, dict[str, str]],
    plan: dict[str, Any],
    payload: dict[str, Any],
    attempted_at: str,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    results = validate_results(plan, payload)
    plan_by_id = {item["source_id"]: item for item in plan["sources"]}
    result_by_id = {item["source_id"]: item for item in results}
    output_rows: list[dict[str, str]] = []

    for source in sources:
        source_id = source["id"]
        prior = coverage.get(source_id, {})
        result = result_by_id.get(source_id)
        if result is None:
            if prior:
                output_rows.append({field: prior.get(field, "") for field in COVERAGE_FIELDS})
            continue
        planned = plan_by_id[source_id]
        status = result["status"]
        complete_through = prior.get("last_complete_through", "")
        if status == "complete":
            previous = parse_date(complete_through) if complete_through else None
            window_end = parse_date(planned["window_end"])
            complete_through = max(previous, window_end).isoformat() if previous else window_end.isoformat()
        output_rows.append({
            "source_id": source_id,
            "last_attempted_at": attempted_at,
            "requested_window_start": planned["window_start"],
            "requested_window_end": planned["window_end"],
            "coverage_status": status,
            "last_complete_through": complete_through,
            "next_page_or_cursor": str(result.get("next_page_or_cursor", "")),
            "last_error": "" if status == "complete" else str(result.get("detail", "")).strip(),
            "candidate_count": str(result.get("candidate_count", 0)),
        })

    complete = sum(result["status"] == "complete" for result in results)
    failures = [
        {"source_id": result["source_id"], "status": result["status"], "detail": result.get("detail", "")}
        for result in results if result["status"] != "complete"
    ]
    return output_rows, {
        "sources_planned": len(results),
        "sources_complete": complete,
        "sources_failed": len(failures),
        "failures": failures,
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--coverage", type=Path, default=DEFAULT_COVERAGE)
    subparsers = parser.add_subparsers(dest="command", required=True)

    plan = subparsers.add_parser("plan", help="select due sources and explicit date windows")
    plan.add_argument("--as-of", default=date.today().isoformat())
    plan.add_argument("--output", type=Path, default=DEFAULT_PLAN)
    plan.add_argument("--bootstrap-days", type=int, default=45)
    plan.add_argument("--overlap-days", type=int, default=7)

    record = subparsers.add_parser("record", help="validate and record one result per planned source")
    record.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    record.add_argument("--input", type=Path, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    sources = load_registry(args.registry)
    coverage = load_coverage(args.coverage)

    if args.command == "plan":
        options = CoverageOptions(args.bootstrap_days, args.overlap_days)
        if options.bootstrap_days < 1 or options.overlap_days < 1:
            raise ValueError("bootstrap and overlap days must be positive")
        payload = build_plan(sources, coverage, parse_date(args.as_of), options)
        write_json(args.output, payload)
        print(json.dumps({
            "plan": str(args.output),
            "sources_planned": len(payload["sources"]),
            "window_end": payload["as_of"],
            "cohort": payload["cohort"],
        }, indent=2))
        return

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    attempted_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows, summary = record_results(sources, coverage, plan, payload, attempted_at)
    write_coverage(args.coverage, rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, json.JSONDecodeError) as error:
        raise SystemExit(f"Discovery coverage failed: {error}")
