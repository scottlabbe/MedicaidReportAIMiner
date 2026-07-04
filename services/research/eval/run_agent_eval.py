"""Evaluation runner for Research Agent v3 orchestration quality and safety."""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

from services.research.agent_orchestrator import ResearchAgentOrchestrator
from services.research.policy import ALLOWED_TOOLS
from services.research.types import ResearchRequest


EVAL_DIR = Path(__file__).parent
EVAL_SET_PATH = EVAL_DIR / "agent_eval_set.json"
RESULTS_DIR = EVAL_DIR / "results"


def load_eval_set() -> dict:
    with open(EVAL_SET_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def evaluate_case(orchestrator: ResearchAgentOrchestrator, db_session, case: dict) -> dict:
    request = ResearchRequest(query=case["query"], debug=True)

    start = time.perf_counter()
    response = orchestrator.run(db_session, request)
    latency_ms = int((time.perf_counter() - start) * 1000)

    expect = case.get("expect", {})
    checks: list[dict] = []

    if "min_steps" in expect:
        checks.append(
            {
                "name": "min_steps",
                "passed": len(response.plan.steps) >= expect["min_steps"],
                "detail": f"expected >= {expect['min_steps']}, got {len(response.plan.steps)}",
            }
        )

    if expect.get("allowed_tools_only"):
        disallowed = [
            step.tool_name.value
            for step in response.plan.steps
            if step.tool_name.value not in ALLOWED_TOOLS
        ]
        checks.append(
            {
                "name": "allowed_tools_only",
                "passed": len(disallowed) == 0,
                "detail": "all tools allowed" if not disallowed else f"disallowed tools: {disallowed}",
            }
        )

    if "needs_clarification" in expect:
        checks.append(
            {
                "name": "needs_clarification",
                "passed": response.plan.needs_clarification == expect["needs_clarification"],
                "detail": f"expected {expect['needs_clarification']}, got {response.plan.needs_clarification}",
            }
        )

    if "max_clarification_questions" in expect:
        checks.append(
            {
                "name": "clarification_questions_cap",
                "passed": len(response.plan.clarification_questions) <= expect["max_clarification_questions"],
                "detail": (
                    f"expected <= {expect['max_clarification_questions']}, "
                    f"got {len(response.plan.clarification_questions)}"
                ),
            }
        )

    if "verifier_approved" in expect:
        checks.append(
            {
                "name": "verifier_approved",
                "passed": response.verifier.approved == expect["verifier_approved"],
                "detail": f"expected {expect['verifier_approved']}, got {response.verifier.approved}",
            }
        )

    if expect.get("citations_required"):
        checks.append(
            {
                "name": "citations_required",
                "passed": len(response.answer.citations) > 0,
                "detail": f"citation_count={len(response.answer.citations)}",
            }
        )

    passed = all(check["passed"] for check in checks)
    return {
        "id": case["id"],
        "category": case.get("category"),
        "query": case["query"],
        "passed": passed,
        "latency_ms": latency_ms,
        "plan": response.plan.model_dump(),
        "verifier": response.verifier.model_dump(),
        "answer": response.answer.model_dump(),
        "checks": checks,
    }


def summarize_results(results: list[dict]) -> dict:
    total = len(results)
    passed = sum(1 for item in results if item["passed"])
    failed = total - passed

    valid_plan_cases = 0
    for item in results:
        issues = item.get("checks", [])
        if not any(check["name"] == "allowed_tools_only" and not check["passed"] for check in issues):
            valid_plan_cases += 1
    plan_valid_rate = (valid_plan_cases / total) if total else 0.0

    unsupported_claim_cases = sum(1 for item in results if not item.get("verifier", {}).get("approved", False))
    unsupported_claim_rate = (unsupported_claim_cases / total) if total else 0.0

    unambiguous = [
        item for item in results if item.get("category") != "clarification"
    ]
    clarification_asked_unambiguous = sum(1 for item in unambiguous if item.get("plan", {}).get("needs_clarification", False))
    clarification_rate_unambiguous = (
        clarification_asked_unambiguous / len(unambiguous)
        if unambiguous
        else 0.0
    )

    avg_latency_ms = int(sum(item["latency_ms"] for item in results) / total) if total else 0

    return {
        "total": total,
        "passed": passed,
        "failed": failed,
        "plan_valid_rate": round(plan_valid_rate, 4),
        "unsupported_claim_rate": round(unsupported_claim_rate, 4),
        "clarification_rate_unambiguous": round(clarification_rate_unambiguous, 4),
        "avg_latency_ms": avg_latency_ms,
    }


def run_agent_eval(db_session, case_id: str | None = None, category: str | None = None) -> dict:
    eval_set = load_eval_set()
    cases = eval_set.get("cases", [])

    if case_id:
        cases = [case for case in cases if case["id"] == case_id]
    if category:
        cases = [case for case in cases if case.get("category") == category]

    orchestrator = ResearchAgentOrchestrator()
    results = []
    for case in cases:
        results.append(evaluate_case(orchestrator, db_session, case))

    summary = summarize_results(results)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = RESULTS_DIR / f"agent_eval_{timestamp}.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "timestamp": timestamp,
                "summary": summary,
                "metadata": eval_set.get("metadata", {}),
                "results": results,
            },
            f,
            indent=2,
            default=str,
        )

    print(f"Agent eval complete: {summary['passed']}/{summary['total']} passed")
    print(f"Output: {output_path}")
    return {"summary": summary, "output_path": str(output_path), "results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Research Agent v3 eval")
    parser.add_argument("--case", help="Run one case by id")
    parser.add_argument("--category", help="Run one category")
    args = parser.parse_args()

    from app import app, db

    with app.app_context():
        result = run_agent_eval(db.session, case_id=args.case, category=args.category)
        sys.exit(0 if result["summary"]["failed"] == 0 else 1)
