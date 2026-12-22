import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import fitz

from services.report_parsing.extract import _quality_text_of, export_tables
from services.report_parsing.files import atomic_write_json
from services.report_parsing.pilot import (
    _count_label,
    _review_warnings,
    _write_decision_template,
    best_table_window,
    choose_review_pages,
    diff_runs,
    render_asset_page,
    select_tables_for_review,
)
from services.report_parsing.quality import (
    QUALITY_THRESHOLDS,
    _counter_metrics,
    _support_metrics,
    _words_in_clip,
    calculate_quality,
    extract_numbers,
    grade_asset,
    grade_table,
    match_table_warnings,
    normalize_number,
    normalize_tokens,
)


def _block(text, pages, label="text", layer="body", bbox=None, ref=None):
    regions = [
        {"page": page, "bbox": bbox or [0, 0, 10, 10], "bbox_origin": "TOPLEFT"}
        for page in pages
    ]
    return {
        "block_ref": ref or f"#/texts/{abs(hash(text)) % 1000}",
        "label": label,
        "content_layer": layer,
        "in_picture": False,
        "level": None,
        "page": pages[0],
        "page_end": pages[-1],
        "pages": pages,
        "bbox": regions[0]["bbox"],
        "bbox_origin": "TOPLEFT",
        "regions": regions,
        "text": text,
    }


def _make_pdf(path: Path, pages: list[list[tuple[float, float, str]]]) -> None:
    document = fitz.open()
    for lines in pages:
        page = document.new_page(width=612, height=792)
        for x, y, text in lines:
            page.insert_text((x, y), text, fontsize=10)
    document.save(path)
    document.close()


def _table(table_id="table-0001", pages=(1,), rows=3, columns=3, grade=None, **checks):
    numbers = {
        "source_count": 4, "parsed_count": 4, "shared_count": 4,
        "recall": 1.0, "precision": 1.0, "missing": [], "added": [],
        "missing_count": 0, "added_count": 0,
    }
    numbers.update(checks.get("numbers", {}))
    text = {
        "source_count": 10, "parsed_count": 10, "shared_count": 10,
        "recall": 1.0, "precision": 1.0, "missing": [], "added": [],
        "missing_count": 0, "added_count": 0,
    }
    text.update(checks.get("text", {}))
    table = {
        "table_id": table_id,
        "pages": list(pages),
        "page": pages[0],
        "bbox": [0, 0, 10, 10],
        "rows": rows,
        "columns": columns,
        "empty_cell_share": checks.get("empty", 0.1),
        "cell_text_sha256": checks.get("cells", "abc"),
        "source_check": {"numbers": numbers, "text": text},
        "warnings": [],
        "headers": [],
        "preview": [],
        "crops": [],
        "csv": None,
    }
    if grade:
        table["grade"] = grade
        table["flags"] = []
    return table


class ExistingHelperTests(unittest.TestCase):
    def test_number_normalization_compares_magnitudes(self):
        self.assertEqual(normalize_number("$1,234.00"), "1234")
        # Signs and parentheses are presentation the text layer splits inconsistently.
        self.assertEqual(normalize_number("(2,500)"), "2500")
        self.assertEqual(normalize_number("12.5%"), "12.5%")

    def test_ranges_and_accounting_negatives_match_across_sources(self):
        self.assertEqual(extract_numbers("FY 2020\u201321"), extract_numbers("FY 2020-21"))
        self.assertEqual(extract_numbers("2020-21"), ["2020", "21"])
        self.assertEqual(extract_numbers("$ (122,423,038)"), extract_numbers("$\n(122,423,038"))
        self.assertEqual(extract_numbers("(3.4)%"), ["3.4%"])
        self.assertEqual(extract_numbers("Form W-2"), ["2"])

    def test_extract_numbers_handles_audit_values(self):
        self.assertEqual(
            extract_numbers("The audit found $1,250.50, or 12.5% of 10,000 claims."),
            ["1250.5", "12.5%", "10000"],
        )

    def test_counter_metrics_detects_missing_and_added_tokens(self):
        metrics = _counter_metrics(["a", "b", "b"], ["a", "b", "c"])
        self.assertAlmostEqual(metrics["recall"], 2 / 3)
        self.assertAlmostEqual(metrics["precision"], 2 / 3)
        self.assertEqual(metrics["missing"], ["b"])
        self.assertEqual(metrics["added"], ["c"])

    def test_token_normalization_is_case_insensitive(self):
        self.assertEqual(normalize_tokens("Medicaid MEDICAID"), ["medicaid", "medicaid"])

    def test_atomic_json_write(self):
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "nested/value.json"
            atomic_write_json(destination, {"ok": True})
            self.assertIn('"ok": true', destination.read_text("utf-8"))

    def test_count_label_pluralizes_review_counts(self):
        self.assertEqual(_count_label(1, "warning"), "1 warning")
        self.assertEqual(_count_label(0, "warning"), "0 warnings")

    def test_review_warnings_excludes_library_deprecations(self):
        result = {
            "converter_warnings": [
                "DeprecationWarning: internal API changed",
                "2 pdf cells were dropped from the table",
            ]
        }
        self.assertEqual(
            _review_warnings(result),
            ["2 pdf cells were dropped from the table"],
        )


class QualityTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.pdf = Path(self.temporary.name) / "source.pdf"
        _make_pdf(
            self.pdf,
            [
                [(72, 100, "Medicaid paid 1,250 claims"), (72, 760, "Report 2024-103 page 1")],
                [(72, 100, "Overpayments of $5,000"), (72, 760, "Report 2024-103 page 2")],
            ],
        )

    def tearDown(self):
        self.temporary.cleanup()

    def test_furniture_blocks_count_toward_recall(self):
        body = [
            _block("Medicaid paid 1,250 claims", [1]),
            _block("Overpayments of $5,000", [2]),
        ]
        furniture = [
            _block("Report 2024-103 page 1", [1], label="page_footer", layer="furniture"),
            _block("Report 2024-103 page 2", [2], label="page_footer", layer="furniture"),
        ]
        body_only = calculate_quality(self.pdf, body, 2)
        with_furniture = calculate_quality(self.pdf, body + furniture, 2)
        self.assertLess(body_only["numbers"]["recall"], 0.6)
        self.assertEqual(with_furniture["numbers"]["recall"], 1.0)
        self.assertEqual(with_furniture["text"]["recall"], 1.0)
        self.assertEqual(with_furniture["furniture_block_count"], 2)
        # Body-only recall stays available as a diagnostic.
        self.assertLess(with_furniture["numbers_body_only"]["recall"], 0.6)

    def test_spanning_block_counts_on_each_page_but_once_in_totals(self):
        blocks = [
            _block("Medicaid paid 1,250 claims Overpayments of $5,000", [1, 2], label="table"),
        ]
        quality = calculate_quality(self.pdf, blocks, 2)
        page_two = quality["pages"][1]
        self.assertEqual(page_two["numbers"]["missing"].count("5000"), 0)
        self.assertEqual(page_two["spanning_blocks"], 1)
        self.assertEqual(quality["numbers"]["added_count"], 0)

    def test_window_restricts_pages(self):
        quality = calculate_quality(
            self.pdf, [_block("Overpayments of $5,000", [2])], 1, page_numbers=[2]
        )
        self.assertTrue(quality["page_count"]["match"])
        self.assertEqual([page["page"] for page in quality["pages"]], [2])

    def test_grade_asset_uses_thresholds_and_table_failures(self):
        quality = calculate_quality(
            self.pdf,
            [
                _block("Medicaid paid 1,250 claims", [1]),
                _block("Overpayments of $5,000", [2]),
                _block("Report 2024-103 page 1", [1], layer="furniture"),
                _block("Report 2024-103 page 2", [2], layer="furniture"),
            ],
            2,
        )
        self.assertEqual(grade_asset(quality, []), ("pass", []))
        grade, reasons = grade_asset(quality, [{"table_id": "table-0001", "grade": "fail"}])
        self.assertEqual(grade, "review")
        self.assertIn("1 table(s) failed table checks", reasons)
        mismatch = dict(quality, page_count={"source": 2, "parsed": 1, "match": False})
        self.assertEqual(grade_asset(mismatch, [])[0], "fail")


class SupportAndRotationTests(unittest.TestCase):
    def test_support_ignores_repeats_but_catches_invented_values(self):
        metrics = _support_metrics(["100%", "2018"], ["100%", "100%", "100%", "2018", "999"])
        self.assertEqual(metrics["unsupported"], ["999"])
        self.assertAlmostEqual(metrics["support"], 4 / 5)

    def test_words_in_clip_handles_rotated_pages(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "rotated.pdf"
            document = fitz.open()
            page = document.new_page(width=612, height=792)
            page.insert_text((300, 400), "492,213,276", fontsize=10)
            page.set_rotation(90)
            document.save(path)
            document.close()
            with fitz.open(path) as source:
                page = source[0]
                word = fitz.Rect(page.get_text("words")[0][:4]) * page.rotation_matrix
                clip = fitz.Rect(word.x0 - 2, word.y0 - 2, word.x1 + 2, word.y1 + 2)
                self.assertEqual(_words_in_clip(page, clip), ["492,213,276"])
                unrotated = fitz.Rect(page.get_text("words")[0][:4])
                self.assertEqual(_words_in_clip(page, unrotated), [])

    def test_quality_fails_only_on_values_missing_from_the_page(self):
        with tempfile.TemporaryDirectory() as temporary:
            pdf = Path(temporary) / "s.pdf"
            _make_pdf(pdf, [[(72, 100, "Rate 100% in 2018")]])
            repeated = calculate_quality(
                pdf,
                [_block("Rate 100% in 2018", [1]), _block("100% 100% 2018", [1], label="table")],
                1,
            )
            self.assertEqual(repeated["number_support"]["support"], 1.0)
            self.assertLess(repeated["numbers"]["precision"], 1.0)
            # Repeated values are reported but do not trigger review.
            self.assertEqual(grade_asset(repeated, []), ("pass", []))
            invented = calculate_quality(pdf, [_block("Rate 100% in 2018 and 777 888 999", [1])], 1)
            self.assertEqual(grade_asset(invented, [])[0], "fail")


class QualityTextTests(unittest.TestCase):
    def test_table_quality_text_uses_each_cell_once(self):
        cells = [SimpleNamespace(text="Total"), SimpleNamespace(text="12")]
        item = SimpleNamespace(data=SimpleNamespace(table_cells=cells))
        markdown = "Table 1 caption\n| Total | 12 | 12 | 12 |"
        self.assertEqual(_quality_text_of(item, "table", markdown), "Total\n12")

    def test_list_item_quality_text_includes_marker(self):
        item = SimpleNamespace(marker="3.")
        self.assertEqual(_quality_text_of(item, "list_item", "Recover overpayments"), "3. Recover overpayments")
        self.assertEqual(_quality_text_of(item, "list_item", "3. Already marked"), "3. Already marked")


class TableTests(unittest.TestCase):
    def test_grade_table_flags_missing_and_unsupported_numbers(self):
        clean = _table()
        grade_table(clean)
        self.assertEqual(clean["grade"], "pass")

        missing = _table(numbers={"recall": 0.95, "missing": ["10"]})
        grade_table(missing)
        self.assertEqual(missing["grade"], "review")
        self.assertIn("source numbers missing from table", missing["flags"])

        invented = _table(numbers={"precision": 0.5})
        grade_table(invented)
        self.assertEqual(invented["grade"], "fail")

        many_missing = _table(numbers={"recall": 0.5, "missing": ["10", "20"], "missing_count": 2})
        grade_table(many_missing)
        self.assertEqual(many_missing["grade"], "fail")

    def test_one_stray_value_in_a_small_table_is_review_not_fail(self):
        stray = _table()
        stray["source_check"]["number_support"] = {
            "parsed_count": 4, "unsupported_count": 1, "support": 0.75, "unsupported": ["26"],
        }
        grade_table(stray)
        self.assertEqual(stray["grade"], "review")
        self.assertIn("some table numbers not found in source region", stray["flags"])

        one_missing = _table(numbers={"recall": 0.75, "missing": ["10"], "missing_count": 1})
        grade_table(one_missing)
        self.assertEqual(one_missing["grade"], "review")
        self.assertIn("source numbers missing from table", one_missing["flags"])

        degenerate = _table(rows=1, columns=1)
        grade_table(degenerate)
        self.assertIn("degenerate shape", degenerate["flags"])

    def test_match_table_warnings_by_page_and_grid(self):
        tables = [_table("table-0001", pages=(114,), rows=21, columns=3), _table("table-0002", pages=(5,), rows=8, columns=3)]
        unmatched = match_table_warnings(
            tables,
            [
                "Discarding the 21x3 structure predicted for table 3 on page 114 because x",
                "1 of 72 pdf cells matched neither a row nor a column band of the 8x3 grid and were dropped from the table",
                "2 of 92 pdf cells matched neither a row nor a column band of the 11x3 grid and were dropped",
                "an unrelated warning",
            ],
        )
        self.assertEqual(tables[0]["warnings"][0]["kind"], "decode_limit")
        self.assertTrue(tables[1]["warnings"][0]["exact_match"])
        self.assertEqual(len(unmatched), 1)
        grade_table(tables[0])
        self.assertEqual(tables[0]["grade"], "fail")

    def test_export_tables_checks_numbers_inside_the_table_region(self):
        with tempfile.TemporaryDirectory() as temporary:
            pdf = Path(temporary) / "t.pdf"
            _make_pdf(
                pdf,
                [[(100, 200, "Claims 120 340"), (100, 220, "Paid 560 780"), (100, 600, "Outside 999")]],
            )
            cells = [SimpleNamespace(text=value) for value in ["Claims", "120", "340", "Paid", "560"]]
            grid = [[cells[0], cells[1], cells[2]], [cells[3], cells[4], SimpleNamespace(text="")]]
            item = SimpleNamespace(
                data=SimpleNamespace(num_rows=2, num_cols=3, table_cells=cells, grid=grid),
                export_to_dataframe=lambda document: __import__("pandas").DataFrame(
                    [["120", "340"], ["560", ""]], columns=["a", "b"]
                ),
            )
            block = _block("table", [1], label="table", bbox=[90, 185, 300, 230], ref="#/tables/0")
            tables = export_tables(None, [(item, block)], pdf, Path(temporary) / "tables")
        table = tables[0]
        self.assertEqual(table["block_ref"], "#/tables/0")
        self.assertEqual(table["source_check"]["numbers"]["missing"], ["780"])
        self.assertNotIn("999", table["source_check"]["numbers"]["missing"])
        # 3 of 4 source numbers present: one missing value is a review flag, not a failure.
        self.assertEqual(table["grade"], "review")
        self.assertIn("source numbers missing from table", table["flags"])
        self.assertEqual(len(table["crops"]), 1)

    def test_review_sample_includes_flagged_and_spot_checks(self):
        tables = [
            _table("table-0001", grade="fail"),
            _table("table-0002", grade="pass", rows=10, columns=4),
            _table("table-0003", grade="pass", rows=2, columns=2),
            _table("table-0004", grade="pass", rows=5, columns=5),
        ]
        select_tables_for_review(tables, unflagged_per_report=2)
        required = {table["table_id"]: table["review_reason"] for table in tables if table["review_required"]}
        self.assertEqual(
            required,
            {"table-0001": "flagged", "table-0002": "spot check", "table-0004": "spot check"},
        )


class SelectionAndComparisonTests(unittest.TestCase):
    def _quality(self, count):
        pages = []
        for page in range(1, count + 1):
            recall = 0.5 if page in (7, 8, 9) else 1.0
            pages.append(
                {
                    "page": page,
                    "numbers": {"recall": recall, "precision": 1.0},
                    "text": {"recall": 1.0},
                }
            )
        return {"pages": pages}

    def test_review_pages_keep_worst_and_flagged_within_cap(self):
        pages = choose_review_pages(self._quality(40), set(range(1, 41)), {30, 31})
        self.assertLessEqual(len(pages), 12)
        for required in (7, 8, 9, 30, 31, 1, 40):
            self.assertIn(required, pages)

    def test_best_table_window(self):
        result = {"asset": {"page_count": 30}}
        tables = [{"page": page} for page in (3, 20, 21, 22, 22, 25)]
        self.assertEqual(best_table_window(result, tables, 6), (20, 25))
        self.assertEqual(best_table_window({"asset": {"page_count": 4}}, tables, 12), (1, 4))

    def _run(self, text="abc", cells="h1", recall=1.0):
        table = _table(cells=cells, grade="pass", numbers={"recall": recall})
        return {
            "tokens": ["a", "b"],
            "tables": [table],
            "fingerprints": {"text_sha256": text, "structure_sha256": text, "tables_sha256": cells},
            "quality": {
                "text": {"recall": 1.0},
                "numbers": {"recall": recall, "precision": 1.0},
            },
            "heading_levels": {},
            "duration_seconds": 2.0,
        }

    def test_diff_runs_identical_and_changed(self):
        same = diff_runs(self._run(), self._run())
        self.assertTrue(same["identical_text"])
        self.assertEqual(same["table_status_counts"], {"identical": 1})
        changed = diff_runs(self._run(recall=0.9), self._run(text="x", cells="h2", recall=1.0))
        self.assertFalse(changed["identical_tables"])
        self.assertEqual(changed["tables_better"], 1)
        self.assertEqual(changed["tables_worse"], 0)


class SiteTests(unittest.TestCase):
    def test_asset_page_renders_failed_comparison_runs(self):
        with tempfile.TemporaryDirectory() as temporary:
            pilot_dir = Path(temporary)
            asset_dir = pilot_dir / "reports/asset-1"
            asset_dir.mkdir(parents=True)
            (asset_dir / "blocks.jsonl").write_text(json.dumps(_block("Text 1", [1])) + "\n")
            atomic_write_json(asset_dir / "tables/index.json", [])
            quality = {
                "grade": "review",
                "grade_reasons": ["number recall below threshold"],
                "text": {"recall": 1.0},
                "numbers": {"recall": 0.9, "precision": 1.0},
                "pages": [
                    {
                        "page": 1, "size": [612, 792],
                        "text": {"recall": 1.0, "precision": 1.0},
                        "numbers": {"recall": 1.0, "precision": 1.0, "missing": [], "added": []},
                    }
                ],
            }
            result = {
                "asset": {
                    "asset_uid": "asset-1", "primary_title": "Report", "organizations": "Auditor",
                    "page_count": 1, "raw_sha256": "f" * 64, "selection_reasons": ["short-report"],
                    "reports": [],
                },
                "quality": quality,
                "duration_seconds": 1.0,
                "table_count": 0,
                "block_count": 1,
                "review_pages": [1],
                "converter_warnings": [],
            }
            comparison = {
                "window": [1, 1],
                "runs": {"fast-table-mode": {"status": "failed", "error": "boom"}},
            }
            render_asset_page(pilot_dir, result, comparison)
            html = (asset_dir / "index.html").read_text()
        self.assertIn("Failed: boom", html)
        self.assertIn("number recall below threshold", html)

    def test_decision_template_preserves_reviewer_input(self):
        with tempfile.TemporaryDirectory() as temporary:
            pilot_dir = Path(temporary)
            _write_decision_template(pilot_dir, {"decision": "pending", "table_reviews": []})
            path = pilot_dir / "decision-template.json"
            reviewed = json.loads(path.read_text())
            reviewed["table_reviews"] = [{"verdict": "correct"}]
            atomic_write_json(path, reviewed)
            _write_decision_template(pilot_dir, {"decision": "pending", "table_reviews": []})
            self.assertEqual(json.loads(path.read_text())["table_reviews"], [{"verdict": "correct"}])

    def test_thresholds_are_recorded(self):
        self.assertIn("review_number_recall_below", QUALITY_THRESHOLDS)


if __name__ == "__main__":
    unittest.main()
