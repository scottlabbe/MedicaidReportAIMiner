"""Run basic smoke eval checks for Research Agent v4 SQL safety."""
from __future__ import annotations

import json
from pathlib import Path

from app import db
from services.research_v4.schema_catalog import load_schema_catalog
from services.research_v4.sql_safety import validate_and_normalize_sql

EVAL_DIR = Path(__file__).resolve().parent
CASES_PATH = EVAL_DIR / "v4_smoke_cases.json"


def run_smoke_eval() -> dict:
    with open(CASES_PATH, "r", encoding="utf-8") as f:
        cases = json.load(f).get("cases", [])

    catalog = load_schema_catalog(db.session)
    results = []
    passed = 0

    for case in cases:
        result = validate_and_normalize_sql(
            sql=case["sql"],
            catalog=catalog,
            row_limit_default=500,
            row_limit_hard_max=2000,
        )
        ok = result.approved == case["expect_approved"]
        if ok:
            passed += 1
        results.append(
            {
                "id": case["id"],
                "sql": case["sql"],
                "expected": case["expect_approved"],
                "actual": result.approved,
                "reasons": result.reasons,
                "pass": ok,
            }
        )

    return {
        "total": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "results": results,
    }


if __name__ == "__main__":
    from app import app

    with app.app_context():
        summary = run_smoke_eval()
        print(json.dumps(summary, indent=2))
