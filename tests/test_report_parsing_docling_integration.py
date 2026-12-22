"""One real conversion through the locked environment. Slow, so opt in with
REPORT_PARSING_DOCLING_TESTS=1. It needs the pinned models and cached packages."""

import os
import unittest

import fitz

from services.report_parsing import resolve, service
from services.report_parsing.verification import verify_parses
from tests import test_report_parsing_jobs as support
from tests.report_parsing_support import LocalPostgres, add_report, postgres_bin


ENABLED = os.environ.get("REPORT_PARSING_DOCLING_TESTS") == "1" and postgres_bin()


def setUpModule():
    if ENABLED:
        support.DATABASE = LocalPostgres()
        unittest.addModuleCleanup(support.DATABASE.stop)


def _report() -> bytes:
    document = fitz.open()
    for number in (1, 2):
        page = document.new_page()
        page.insert_text((72, 90), f"Finding {number}", fontsize=20)
        body = "The agency did not document eligibility reviews for sampled members. " * 6
        page.insert_textbox(fitz.Rect(72, 120, 520, 400), body, fontsize=11)
    data = document.tobytes()
    document.close()
    return data


@unittest.skipUnless(ENABLED, "set REPORT_PARSING_DOCLING_TESTS=1 to run")
class DoclingIntegrationTests(support.DatabaseCase):
    def test_worker_converts_records_and_verifies(self):
        self.enqueue(asset_uid=add_report(self.database, self.root, 2, _report()))
        totals = service.drain(self.session, root=self.root, emit=print)
        self.assertEqual(totals["completed"], 1)
        page = resolve.show_report(self.session, 2, root=self.root, page=2)
        self.assertIn("eligibility reviews", " ".join(block["text"] or "" for block in page["blocks"]))
        # Blocks come from the saved document, whose coordinates have 4 decimals.
        for block in page["blocks"]:
            self.assertEqual(block["bbox"], [round(value, 4) for value in block["bbox"]])
        self.assertTrue(verify_parses(self.session, root=self.root)["passed"])


if __name__ == "__main__":
    unittest.main()
