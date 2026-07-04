"""
Evaluation runner for SQL query patterns.

Usage:
    python -m services.research.eval.run_eval
    python -m services.research.eval.run_eval --case agg_01
    python -m services.research.eval.run_eval --category ranking
"""
import argparse
import json
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Optional

from services.research.query_runner import run_query


EVAL_DIR = Path(__file__).parent
GOLDEN_PATH = EVAL_DIR / "golden_test_set.json"
CASE_META_PATH = EVAL_DIR / "eval_case_metadata.json"
RESULTS_DIR = EVAL_DIR / "results"


def load_test_set() -> dict:
    with open(GOLDEN_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def load_case_metadata() -> dict:
    if not CASE_META_PATH.exists():
        return {}
    with open(CASE_META_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _to_date(value):
    if value is None:
        return None
    if isinstance(value, date):
        return value
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).date()
        except ValueError:
            return None
    return None


def _infer_source_type(row: dict) -> Optional[str]:
    explicit = row.get("source_type")
    if explicit in {"federal", "state"}:
        return explicit

    org = (row.get("audit_organization") or "").upper()
    if any(token in org for token in ("OIG", "GAO", "CMS", "HHS")):
        return "federal"
    if row.get("state"):
        return "state"
    return None


def check_expectations(result: dict, expectations: dict, case_params: dict) -> list:
    checks = []
    data = result["data"]
    row_count = result["row_count"]

    if result["error"]:
        checks.append(("no_error", False, f"Query error: {result['error']}"))
        return checks
    checks.append(("no_error", True, "Query executed successfully"))

    if "min_rows" in expectations:
        passed = row_count >= expectations["min_rows"]
        checks.append(("min_rows", passed, f"Expected >= {expectations['min_rows']}, got {row_count}"))

    if "max_rows" in expectations:
        passed = row_count <= expectations["max_rows"]
        checks.append(("max_rows", passed, f"Expected <= {expectations['max_rows']}, got {row_count}"))

    if "exact_rows" in expectations:
        passed = row_count == expectations["exact_rows"]
        checks.append(("exact_rows", passed, f"Expected {expectations['exact_rows']}, got {row_count}"))

    if "required_columns" in expectations and data:
        cols = set(data[0].keys())
        missing = set(expectations["required_columns"]) - cols
        checks.append(
            (
                "required_columns",
                len(missing) == 0,
                "All required columns present" if not missing else f"Missing columns: {sorted(missing)}",
            )
        )

    if expectations.get("results_sorted_by_severity_desc") and len(data) > 1:
        scores = [(row.get("severity_score") or -1) for row in data]
        passed = all(a >= b for a, b in zip(scores, scores[1:]))
        checks.append(("severity_sort", passed, "Sorted descending" if passed else f"Not sorted: {scores[:10]}"))

    if "all_severity_gte" in expectations and data:
        threshold = expectations["all_severity_gte"]
        violations = [row for row in data if (row.get("severity_score") or 0) < threshold]
        checks.append(
            (
                "all_severity_gte",
                len(violations) == 0,
                f"All rows >= {threshold}" if not violations else f"{len(violations)} rows below {threshold}",
            )
        )

    if expectations.get("all_deltas_zero") and data:
        non_zero = [row for row in data if (row.get("delta") or 0) != 0]
        checks.append(
            (
                "all_deltas_zero",
                len(non_zero) == 0,
                "All deltas are zero" if not non_zero else f"{len(non_zero)} rows have non-zero deltas",
            )
        )

    if "co_occurrence_gte" in expectations and data:
        threshold = expectations["co_occurrence_gte"]
        violations = [row for row in data if (row.get("co_occurrence_count") or 0) < threshold]
        checks.append(
            (
                "co_occurrence_gte",
                len(violations) == 0,
                f"All rows have co-occurrence >= {threshold}"
                if not violations
                else f"{len(violations)} rows below co-occurrence threshold",
            )
        )

    if expectations.get("has_nonzero_financial_data") and data:
        has_money = any((row.get("total_amount_cents") or 0) > 0 for row in data)
        checks.append(
            (
                "has_nonzero_financial_data",
                has_money,
                "Financial totals present" if has_money else "No non-zero financial totals",
            )
        )

    if expectations.get("has_nonzero_amount") and data:
        has_amount = any((row.get("extracted_amount_cents") or 0) > 0 for row in data)
        checks.append(
            (
                "has_nonzero_amount",
                has_amount,
                "Finding amounts present" if has_amount else "No non-zero finding amounts",
            )
        )

    if expectations.get("no_null_categories") and data:
        nulls = [row for row in data if row.get("category") is None]
        checks.append(
            (
                "no_null_categories",
                len(nulls) == 0,
                "No null categories" if not nulls else f"{len(nulls)} rows with null category",
            )
        )

    if expectations.get("all_rows_federal") and data:
        non_federal = [row for row in data if _infer_source_type(row) != "federal"]
        checks.append(
            (
                "all_rows_federal",
                len(non_federal) == 0,
                "Rows are federal-scoped" if not non_federal else f"{len(non_federal)} non-federal rows",
            )
        )

    if expectations.get("all_rows_state") and data:
        non_state = [row for row in data if _infer_source_type(row) != "state"]
        checks.append(
            (
                "all_rows_state",
                len(non_state) == 0,
                "Rows are state-scoped" if not non_state else f"{len(non_state)} non-state rows",
            )
        )

    if expectations.get("all_rows_within_date_range") and data:
        start = _to_date(case_params.get("start_date"))
        end = _to_date(case_params.get("end_date"))
        bad_rows = []
        for row in data:
            row_date = _to_date(row.get("publication_date"))
            if row_date is None:
                continue
            if start and row_date < start:
                bad_rows.append(row)
            if end and row_date > end:
                bad_rows.append(row)
        checks.append(
            (
                "all_rows_within_date_range",
                len(bad_rows) == 0,
                "Rows satisfy date range" if not bad_rows else f"{len(bad_rows)} rows out of range",
            )
        )

    return checks


def run_eval_detailed(db_session, case_filter: Optional[str] = None, category_filter: Optional[str] = None) -> dict:
    test_set = load_test_set()
    case_metadata = load_case_metadata()
    cases = test_set.get("test_cases", [])

    if case_filter:
        cases = [c for c in cases if c["id"] == case_filter]
    if category_filter:
        cases = [c for c in cases if c["category"] == category_filter]

    results = []
    passed_total = 0
    failed_total = 0

    print(f"\n{'=' * 72}")
    print("  Medicaid Research SQL Evaluation (Phase 0.5b)")
    print(f"  Running {len(cases)} test cases")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'=' * 72}\n")

    for case in cases:
        case_id = case["id"]
        meta = case_metadata.get(case_id, {})
        measurement_goal = (
            case.get("measurement_goal")
            or meta.get("measurement_goal")
            or "No measurement goal documented."
        )
        importance = (
            case.get("importance")
            or meta.get("importance")
            or "No importance rationale documented."
        )
        failure_implication = (
            case.get("failure_implication")
            or meta.get("failure_implication")
            or "No failure implication documented."
        )

        result = run_query(db_session, case["pattern"], case.get("params", {}))
        checks = check_expectations(result, case.get("expectations", {}), case.get("params", {}))
        case_passed = all(check[1] for check in checks)

        if case_passed:
            passed_total += 1
            status = "PASS"
        else:
            failed_total += 1
            status = "FAIL"

        print(f"[{status}] {case['id']} ({case['category']})")
        print(f"       Pattern: {case['pattern']} -> {result['row_count']} rows")
        print(f"       Q: {case['question']}")
        print(f"       Measures: {measurement_goal}")
        print(f"       Why important: {importance}")
        print(f"       If fails: {failure_implication}")
        print(f"       SQL: {'captured' if result.get('sql_template') else 'unavailable'}")

        for name, passed, detail in checks:
            marker = "✓" if passed else "✗"
            print(f"       {marker} {name}: {detail}")
        print()

        results.append(
            {
                "case_id": case["id"],
                "category": case["category"],
                "question": case["question"],
                "pattern": case["pattern"],
                "measurement_goal": measurement_goal,
                "importance": importance,
                "failure_implication": failure_implication,
                "params": case.get("params", {}),
                "row_count": result["row_count"],
                "sql_template": result.get("sql_template"),
                "sql_params": result.get("sql_params", {}),
                "result_preview": result.get("result_preview", []),
                "error": result["error"],
                "passed": case_passed,
                "checks": [{"name": n, "passed": p, "detail": d} for n, p, d in checks],
            }
        )

    total = passed_total + failed_total
    print(f"{'=' * 72}")
    print(f"  Results: {passed_total}/{total} passed, {failed_total} failed")
    print(f"{'=' * 72}\n")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = RESULTS_DIR / f"eval_{timestamp}.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "timestamp": timestamp,
                "total": total,
                "passed": passed_total,
                "failed": failed_total,
                "case_metadata_path": str(CASE_META_PATH),
                "results": results,
            },
            f,
            indent=2,
            default=str,
        )

    print(f"Results saved to: {output_path}\n")
    return {
        "timestamp": timestamp,
        "total": total,
        "passed": passed_total,
        "failed": failed_total,
        "results": results,
        "output_path": str(output_path),
        "case_filter": case_filter,
        "category_filter": category_filter,
    }


def run_eval(db_session, case_filter: Optional[str] = None, category_filter: Optional[str] = None):
    summary = run_eval_detailed(db_session, case_filter=case_filter, category_filter=category_filter)
    return summary["passed"], summary["failed"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run SQL query evaluation")
    parser.add_argument("--case", help="Run a single test case by ID")
    parser.add_argument("--category", help="Run all cases in a category")
    args = parser.parse_args()

    from app import app, db

    with app.app_context():
        _, failed = run_eval(db.session, args.case, args.category)
        sys.exit(0 if failed == 0 else 1)
