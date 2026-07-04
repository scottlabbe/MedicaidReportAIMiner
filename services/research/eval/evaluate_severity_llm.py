"""
Evaluate LLM severity scoring quality against a manually labeled gold set.

Gold set schema:
{
  "cases": [
    {
      "finding_id": 123,
      "expected_score": 7,
      "expected_label": "significant_deficiency"
    }
  ]
}
"""
from __future__ import annotations

import json
from pathlib import Path

from app import app, db
from models import Finding

EVAL_DIR = Path(__file__).parent
GOLD_SET_PATH = EVAL_DIR / "severity_gold_set.json"


def run_eval(tolerance: int = 1) -> dict:
    with open(GOLD_SET_PATH, "r", encoding="utf-8") as f:
        gold = json.load(f)
    cases = gold.get("cases", [])
    if not cases:
        return {
            "total_cases": 0,
            "exact_score_accuracy": None,
            "within_tolerance_accuracy": None,
            "label_accuracy": None,
            "low_confidence_case_count": 0,
            "missing_findings": [],
            "case_results": [],
        }

    exact_score_hits = 0
    tolerance_hits = 0
    label_hits = 0
    low_confidence_count = 0
    missing_findings = []
    case_results = []

    for case in cases:
        finding = db.session.query(Finding).filter(Finding.id == case["finding_id"]).first()
        if finding is None:
            missing_findings.append(case["finding_id"])
            continue

        predicted_score = finding.severity_score if finding.severity_score is not None else -1
        expected_score = int(case["expected_score"])
        predicted_label = (finding.severity_label or "").strip().lower()
        expected_label = (case["expected_label"] or "").strip().lower()
        confidence = finding.severity_confidence or 0.0
        score_delta = predicted_score - expected_score
        exact_score_match = predicted_score == expected_score
        within_tolerance_match = abs(score_delta) <= tolerance
        label_match = predicted_label == expected_label

        if exact_score_match:
            exact_score_hits += 1
        if within_tolerance_match:
            tolerance_hits += 1
        if label_match:
            label_hits += 1
        if confidence < 0.75:
            low_confidence_count += 1
        case_results.append({
            "finding_id": finding.id,
            "expected_score": expected_score,
            "predicted_score": predicted_score,
            "score_delta": score_delta,
            "exact_score_match": exact_score_match,
            "within_tolerance_match": within_tolerance_match,
            "expected_label": expected_label,
            "predicted_label": predicted_label,
            "label_match": label_match,
            "confidence": confidence,
            "needs_review": bool(finding.severity_needs_review),
            "overall_pass": within_tolerance_match and label_match,
        })

    total = len(case_results)
    return {
        "total_cases": len(cases),
        "evaluated_cases": total,
        "missing_findings": missing_findings,
        "exact_score_accuracy": round(exact_score_hits / total, 4) if total else None,
        "within_tolerance_accuracy": round(tolerance_hits / total, 4) if total else None,
        "label_accuracy": round(label_hits / total, 4) if total else None,
        "low_confidence_case_count": low_confidence_count,
        "overall_pass_count": sum(1 for result in case_results if result["overall_pass"]),
        "case_results": case_results,
    }


if __name__ == "__main__":
    with app.app_context():
        results = run_eval()
        print(json.dumps(results, indent=2))
