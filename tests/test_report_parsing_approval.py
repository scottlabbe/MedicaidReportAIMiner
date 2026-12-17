import json
from pathlib import Path
import tempfile
import unittest

from services.report_parsing.approval import (
    ApprovalError,
    preserve_pilot_approval,
    verify_preserved_approval,
)


PILOT = "20261215T151117Z-b94b3b64"
VALIDATION = "20261217T033116Z-f1398526"
CONFIG = "c" * 64
QUALITY = "pilot-quality-v5-provisional"


def _write(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _result(asset_uid: str, grade: str, config: str = CONFIG, quality: str = QUALITY) -> dict:
    return {
        "asset": {
            "asset_uid": asset_uid,
            "raw_sha256": asset_uid[0] * 64,
            "page_count": 3,
            "reports": [{"source_uid": f"{asset_uid}-report"}],
        },
        "status": "completed",
        "recipe": {"configuration_sha256": config},
        "quality_recipe": quality,
        "quality": {
            "grade": grade,
            "grade_reasons": [] if grade == "pass" else ["1 table(s) failed table checks"],
            "number_support": {"support": 1.0},
            "numbers": {"recall": 1.0},
            "text": {"recall": 1.0},
        },
        "table_grades": {"pass": 1},
    }


class ApprovalPreservationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        root = Path(self.temporary.name)
        self.pilot_root = root / "tmp/report_parsing/pilot"
        self.runs_root = root / "storage/reconciliation/runs"
        self.decision = {
            "decision": "approved_with_changes",
            "pilot_uid": PILOT,
            "reviewed_by": "reviewer",
            "reviewed_at": "2026-12-17T00:00:00+00:00",
            "approved_recipe": {"configuration_sha256": CONFIG, "name": "accurate-layout-text"},
            "approved_device": "cpu",
            "quality_recipe": QUALITY,
            "corpus_validation": {
                "run_uid": VALIDATION,
                "grades": {"pass": 1, "review": 1, "fail": 0},
                "review_grade_decision": {"decision": "accepted"},
            },
        }
        _write(self.pilot_root / PILOT / "decision-template.json", self.decision)
        for uid, count in ((PILOT, 15), (VALIDATION, 2)):
            _write(self.pilot_root / uid / "pilot.json", {"pilot_uid": uid})
            _write(
                self.pilot_root / uid / "pilot-summary.json",
                {"status": "complete", "quality_recipe": QUALITY, "completed_assets": count},
            )
        _write(self.pilot_root / VALIDATION / "reports/a1/result.json", _result("a1", "pass"))
        _write(self.pilot_root / VALIDATION / "reports/b2/result.json", _result("b2", "review"))

    def tearDown(self):
        self.temporary.cleanup()

    def _preserve(self):
        return preserve_pilot_approval(
            PILOT, VALIDATION, actor="tester", pilot_root=self.pilot_root, runs_root=self.runs_root
        )

    def test_preserves_records_with_hashes_and_is_idempotent(self):
        first = self._preserve()
        self.assertEqual(first["outcome"], "preserved")
        directory = self.runs_root / PILOT
        self.assertEqual(
            sorted(path.name for path in directory.iterdir()),
            sorted([
                "corpus-validation-grades.jsonl",
                "corpus-validation-pilot.json",
                "corpus-validation-summary.json",
                "decision.json",
                "manifest.json",
                "pilot-summary.json",
                "pilot.json",
            ]),
        )
        grades = [json.loads(line) for line in (directory / "corpus-validation-grades.jsonl").read_text().splitlines()]
        self.assertEqual([row["asset_uid"] for row in grades], ["a1", "b2"])
        self.assertEqual(first["validation_grade_counts"], {"pass": 1, "review": 1})
        self.assertTrue(verify_preserved_approval(PILOT, runs_root=self.runs_root)["verified"])
        self.assertEqual(self._preserve()["outcome"], "already_preserved")
        self.assertEqual(list(self.runs_root.glob(".*.tmp")), [])

    def test_preserved_approval_is_immutable(self):
        self._preserve()
        self.decision["reviewed_by"] = "someone-else"
        _write(self.pilot_root / PILOT / "decision-template.json", self.decision)
        with self.assertRaises(FileExistsError):
            self._preserve()

    def test_verification_detects_changed_and_extra_files(self):
        self._preserve()
        directory = self.runs_root / PILOT
        (directory / "pilot-summary.json").write_text("{}\n", encoding="utf-8")
        (directory / "notes.txt").write_text("x", encoding="utf-8")
        with self.assertRaises(ApprovalError) as raised:
            verify_preserved_approval(PILOT, runs_root=self.runs_root)
        self.assertIn("changed pilot-summary.json", str(raised.exception))
        self.assertIn("unexpected notes.txt", str(raised.exception))

    def test_refuses_unapproved_or_inconsistent_records(self):
        cases = {
            "pending decision": lambda d: d.update(decision="pending"),
            "other validation run": lambda d: d["corpus_validation"].update(run_uid=PILOT),
            "review grades not accepted": lambda d: d["corpus_validation"].update(review_grade_decision={}),
            "grade counts differ": lambda d: d["corpus_validation"].update(grades={"pass": 2}),
            "other quality recipe": lambda d: d.update(quality_recipe="pilot-quality-v3-provisional"),
        }
        original = json.loads(json.dumps(self.decision))
        for label, change in cases.items():
            with self.subTest(label):
                decision = json.loads(json.dumps(original))
                change(decision)
                _write(self.pilot_root / PILOT / "decision-template.json", decision)
                with self.assertRaises(ApprovalError):
                    self._preserve()
                self.assertFalse((self.runs_root / PILOT).exists())

    def test_refuses_results_from_another_recipe(self):
        _write(
            self.pilot_root / VALIDATION / "reports/b2/result.json",
            _result("b2", "review", config="d" * 64),
        )
        with self.assertRaises(ApprovalError):
            self._preserve()

    def test_rejects_path_like_uids(self):
        with self.assertRaises(ApprovalError):
            preserve_pilot_approval(
                "../../etc", VALIDATION, pilot_root=self.pilot_root, runs_root=self.runs_root
            )


if __name__ == "__main__":
    unittest.main()
