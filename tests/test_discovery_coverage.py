import tempfile
import unittest
from datetime import date
from pathlib import Path

from scripts.discovery_coverage import (
    COVERAGE_FIELDS,
    CoverageOptions,
    build_plan,
    load_coverage,
    record_results,
    write_coverage,
)


SOURCES = [
    {"id": "hhs-oig-medicaid", "organization": "HHS OIG"},
    {"id": "state-a", "organization": "State A"},
    {"id": "state-b", "organization": "State B"},
    {"id": "state-c", "organization": "State C"},
]


class DiscoveryCoverageTests(unittest.TestCase):
    def test_plan_includes_weekly_source_and_one_rotating_cohort(self):
        plan = build_plan(SOURCES, {}, date(2026, 11, 16), CoverageOptions())
        ids = {source["source_id"] for source in plan["sources"]}
        self.assertIn("hhs-oig-medicaid", ids)
        self.assertEqual(len(ids), 2)
        self.assertEqual(
            {source["window_start"] for source in plan["sources"]},
            {"2026-10-03"},
        )

    def test_failed_source_is_retried_outside_its_cohort(self):
        coverage = {
            "state-a": {
                "source_id": "state-a",
                "coverage_status": "failed",
                "requested_window_start": "2026-09-01",
                "last_complete_through": "",
            }
        }
        plan = build_plan(SOURCES, coverage, date(2026, 11, 16), CoverageOptions())
        source = next(item for item in plan["sources"] if item["source_id"] == "state-a")
        self.assertTrue(source["retrying_incomplete_check"])
        self.assertEqual(source["window_start"], "2026-09-01")

    def test_partial_result_does_not_advance_complete_through(self):
        coverage = {
            "hhs-oig-medicaid": {
                field: value for field, value in zip(COVERAGE_FIELDS, [
                    "hhs-oig-medicaid", "", "", "", "complete", "2026-11-01", "", "", "0"
                ])
            }
        }
        plan = build_plan(SOURCES, coverage, date(2026, 11, 16), CoverageOptions())
        planned_ids = [source["source_id"] for source in plan["sources"]]
        results = []
        for source_id in planned_ids:
            status = "partial" if source_id == "hhs-oig-medicaid" else "complete"
            results.append({
                "source_id": source_id,
                "status": status,
                "detail": "pagination ceiling reached" if status == "partial" else "",
                "candidate_count": 0,
            })
        rows, summary = record_results(
            SOURCES,
            coverage,
            plan,
            {"plan_id": plan["plan_id"], "results": results},
            "2026-11-16T12:00:00+00:00",
        )
        hhs = next(row for row in rows if row["source_id"] == "hhs-oig-medicaid")
        self.assertEqual(hhs["last_complete_through"], "2026-11-01")
        self.assertEqual(summary["sources_failed"], 1)

    def test_record_requires_every_planned_source(self):
        plan = build_plan(SOURCES, {}, date(2026, 11, 16), CoverageOptions())
        with self.assertRaisesRegex(ValueError, "missing planned sources"):
            record_results(
                SOURCES,
                {},
                plan,
                {"plan_id": plan["plan_id"], "results": []},
                "2026-11-16T12:00:00+00:00",
            )

    def test_csv_round_trip_uses_stable_columns(self):
        row = {field: "" for field in COVERAGE_FIELDS}
        row["source_id"] = "hhs-oig-medicaid"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "coverage.csv"
            write_coverage(path, [row])
            self.assertEqual(load_coverage(path)["hhs-oig-medicaid"], row)


if __name__ == "__main__":
    unittest.main()
