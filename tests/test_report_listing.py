import unittest

from utils.report_listing import parse_report_list_params


class ReportListParamsTests(unittest.TestCase):
    def test_defaults_preserve_current_listing_behavior(self):
        params = parse_report_list_params({})

        self.assertEqual(params.page, 1)
        self.assertEqual(params.per_page, 25)
        self.assertEqual(params.visibility, "all")
        self.assertEqual(params.lifecycle, "not_excluded")
        self.assertEqual(params.featured, "all")
        self.assertEqual(params.sort_by, "created_at")
        self.assertEqual(params.sort_dir, "desc")

    def test_explicit_filters_and_sort_are_accepted(self):
        params = parse_report_list_params({
            "search": "  audit  ",
            "page": "3",
            "per_page": "50",
            "visibility": "hidden",
            "lifecycle": "quarantined",
            "featured": "not_featured",
            "sort_by": "hidden",
            "sort_dir": "asc",
        })

        self.assertEqual(params.search, "audit")
        self.assertEqual(params.page, 3)
        self.assertEqual(params.per_page, 50)
        self.assertEqual(params.visibility, "hidden")
        self.assertEqual(params.lifecycle, "quarantined")
        self.assertEqual(params.featured, "not_featured")
        self.assertEqual(params.sort_by, "hidden")
        self.assertEqual(params.sort_dir, "asc")

    def test_legacy_filters_remain_compatible(self):
        params = parse_report_list_params({
            "show_hidden": "true",
            "featured_only": "true",
        })

        self.assertEqual(params.lifecycle, "all")
        self.assertEqual(params.featured, "featured")

    def test_legacy_sort_token_and_aliases_are_normalized(self):
        token_params = parse_report_list_params({"sort": "publication_date_asc"})
        alias_params = parse_report_list_params({
            "sort_by": "organization",
            "sort_dir": "asc",
        })

        self.assertEqual(token_params.sort_by, "publication_date")
        self.assertEqual(token_params.sort_dir, "asc")
        self.assertEqual(alias_params.sort_by, "audit_organization")

    def test_invalid_values_fall_back_and_page_size_is_bounded(self):
        params = parse_report_list_params({
            "page": "0",
            "per_page": "10000",
            "visibility": "secret",
            "lifecycle": "deleted",
            "featured": "sometimes",
            "sort_by": "drop_table",
            "sort_dir": "sideways",
        })

        self.assertEqual(params.page, 1)
        self.assertEqual(params.per_page, 100)
        self.assertEqual(params.visibility, "all")
        self.assertEqual(params.lifecycle, "not_excluded")
        self.assertEqual(params.featured, "all")
        self.assertEqual(params.sort_by, "created_at")
        self.assertEqual(params.sort_dir, "desc")


if __name__ == "__main__":
    unittest.main()
