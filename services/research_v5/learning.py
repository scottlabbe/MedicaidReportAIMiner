"""Learning memory manager for v5."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .types import LearningUpdates


class LearningMemoryManager:
    def __init__(self, root: str):
        self.root = Path(root) / "learning"
        self.log_path = self.root / "learning_log.jsonl"
        self.candidates_path = self.root / "rules.candidates.json"
        self.active_path = self.root / "rules.active.json"
        self.review_path = self.root / "review.md"

    def ensure_initialized(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        if not self.active_path.exists():
            self._write_json(self.active_path, {"rules": []})
        if not self.candidates_path.exists():
            self._write_json(self.candidates_path, {"candidates": []})
        if not self.review_path.exists():
            self.review_path.write_text("# Research v5 Learning Review\n\n", encoding="utf-8")
        if not self.log_path.exists():
            self.log_path.touch()

    def load_active_rules(self) -> list[dict[str, Any]]:
        self.ensure_initialized()
        payload = self._read_json(self.active_path, default={"rules": []})
        return list(payload.get("rules") or [])

    def apply_run_learning(
        self,
        *,
        run_id: int,
        query: str,
        report_band: str,
        report_relevance_score: float,
    ) -> LearningUpdates:
        self.ensure_initialized()
        active_payload = self._read_json(self.active_path, default={"rules": []})
        candidate_payload = self._read_json(self.candidates_path, default={"candidates": []})

        active_rules = list(active_payload.get("rules") or [])
        candidates = list(candidate_payload.get("candidates") or [])
        updates = LearningUpdates(
            applied_rules=[item.get("rule_id", "") for item in active_rules if item.get("rule_id")],
            new_candidates=[],
            promoted_rules=[],
        )

        proposed = self._propose_candidates(
            query=query,
            report_band=report_band,
            report_relevance_score=report_relevance_score,
        )

        for item in proposed:
            existing = next((cand for cand in candidates if cand.get("rule_id") == item["rule_id"]), None)
            support = {
                "run_id": run_id,
                "report_band": report_band,
                "relevance_score": report_relevance_score,
                "ts": datetime.now(timezone.utc).isoformat(),
            }
            if existing is None:
                item["supporting_runs"] = [support]
                candidates.append(item)
                updates.new_candidates.append(item["rule_id"])
                existing = item
            else:
                existing.setdefault("supporting_runs", []).append(support)

            if self._is_promotable(existing) and not any(rule.get("rule_id") == existing["rule_id"] for rule in active_rules):
                active_rules.append(
                    {
                        "rule_id": existing["rule_id"],
                        "description": existing.get("description"),
                        "promoted_at": datetime.now(timezone.utc).isoformat(),
                    }
                )
                updates.promoted_rules.append(existing["rule_id"])

        self._write_json(self.candidates_path, {"candidates": candidates})
        self._write_json(self.active_path, {"rules": active_rules})

        log_row = {
            "run_id": run_id,
            "query": query,
            "report_band": report_band,
            "relevance_score": report_relevance_score,
            "updates": updates.model_dump(),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(log_row) + "\n")

        with self.review_path.open("a", encoding="utf-8") as handle:
            handle.write(
                f"- {datetime.now(timezone.utc).isoformat()} run_id={run_id} band={report_band} score={report_relevance_score:.1f}; "
                f"new={updates.new_candidates}; promoted={updates.promoted_rules}\n"
            )

        return updates

    @staticmethod
    def _propose_candidates(*, query: str, report_band: str, report_relevance_score: float) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        if report_band == "none":
            out.append(
                {
                    "rule_id": "expand_keyword_variants_when_none",
                    "description": "When no evidence is found, widen query variants with topic synonyms before finalizing.",
                }
            )
        if report_band in {"none", "sparse"}:
            out.append(
                {
                    "rule_id": "prefer_observation_mode_for_sparse",
                    "description": "For sparse relevance bands, keep output observational and avoid prescriptive actions.",
                }
            )
        if report_band == "adequate" and report_relevance_score > 70:
            out.append(
                {
                    "rule_id": "prioritize_top_matched_reports_first",
                    "description": "When relevance is strong, structure findings around top matched reports before secondary signals.",
                }
            )
        return out

    @staticmethod
    def _is_promotable(candidate: dict[str, Any]) -> bool:
        runs = candidate.get("supporting_runs") or []
        if len(runs) < 3:
            return False
        first_score = float(runs[0].get("relevance_score") or 0.0)
        last_score = float(runs[-1].get("relevance_score") or 0.0)
        return last_score >= first_score

    @staticmethod
    def _read_json(path: Path, *, default: dict[str, Any]) -> dict[str, Any]:
        if not path.exists():
            return default
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return default

    @staticmethod
    def _write_json(path: Path, payload: dict[str, Any]) -> None:
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
