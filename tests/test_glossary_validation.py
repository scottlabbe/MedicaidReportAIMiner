"""Tests for deterministic glossary validation (utils/glossary.py)."""
import unittest

from utils.glossary import find_acronyms, validate_glossary


class TestFindAcronyms(unittest.TestCase):
    def test_finds_plain_acronyms(self):
        found = find_acronyms(["The MCO submitted claims to CMS for review."])
        self.assertEqual(found, {"MCO", "CMS"})

    def test_strips_plural_suffix(self):
        found = find_acronyms(["Payments to MCOs were reviewed."])
        self.assertIn("MCO", found)

    def test_finds_hyphenated_acronyms(self):
        found = find_acronyms(["Data came from T-MSIS extracts."])
        self.assertIn("T-MSIS", found)

    def test_normalizes_periods(self):
        found = find_acronyms(["The O.I.G. issued findings."])
        self.assertIn("OIG", found)

    def test_ignores_stoplist_and_short_tokens(self):
        found = find_acronyms([
            "Section II covers the US program.",
            "A total of 15 cases.",
        ])
        self.assertEqual(found, set())

    def test_ignores_regular_words_and_title_case(self):
        found = find_acronyms(["Medicaid Audit Report for Kentucky"])
        self.assertEqual(found, set())

    def test_handles_empty_and_none(self):
        self.assertEqual(find_acronyms(["", None]), set())


class TestValidateGlossary(unittest.TestCase):
    FIELDS = [
        "The MCO failed to verify eligibility.",
        "CMS guidance requires annual reviews of T-MSIS data.",
    ]

    def test_keeps_entries_present_in_fields(self):
        result = validate_glossary(
            [
                {"acronym": "MCO", "definition": "Managed Care Organization", "from_document": True},
                {"acronym": "CMS", "definition": "Centers for Medicare & Medicaid Services", "from_document": False},
            ],
            self.FIELDS,
        )
        self.assertEqual(len(result.kept), 2)
        self.assertEqual(result.kept[0]["source"], "document")
        self.assertEqual(result.kept[1]["source"], "inferred")
        self.assertEqual(result.dropped, [])

    def test_drops_entries_not_in_fields(self):
        result = validate_glossary(
            [{"acronym": "HHS", "definition": "Health and Human Services", "from_document": True}],
            self.FIELDS,
        )
        self.assertEqual(result.kept, [])
        self.assertEqual(result.dropped, ["HHS"])

    def test_reports_missing_acronyms(self):
        result = validate_glossary(
            [{"acronym": "MCO", "definition": "Managed Care Organization", "from_document": True}],
            self.FIELDS,
        )
        self.assertEqual(result.missing, ["CMS", "T-MSIS"])

    def test_dedupes_repeated_acronyms(self):
        result = validate_glossary(
            [
                {"acronym": "MCO", "definition": "Managed Care Organization", "from_document": True},
                {"acronym": "M.C.O.", "definition": "Duplicate entry", "from_document": False},
            ],
            self.FIELDS,
        )
        self.assertEqual(len(result.kept), 1)
        self.assertEqual(result.kept[0]["definition"], "Managed Care Organization")

    def test_skips_blank_entries(self):
        result = validate_glossary(
            [
                {"acronym": "", "definition": "No acronym"},
                {"acronym": "MCO", "definition": ""},
            ],
            self.FIELDS,
        )
        self.assertEqual(result.kept, [])
        self.assertEqual(result.dropped, [])

    def test_matches_plural_occurrence(self):
        result = validate_glossary(
            [{"acronym": "MCO", "definition": "Managed Care Organization", "from_document": True}],
            ["Capitation payments to MCOs increased."],
        )
        self.assertEqual(len(result.kept), 1)


if __name__ == "__main__":
    unittest.main()
