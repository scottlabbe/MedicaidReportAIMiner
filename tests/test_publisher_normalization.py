import unittest
import uuid

from services.publisher.backfill import (
    build_backfill_artifact,
    build_candidate,
    report_fingerprint,
)
from services.publisher.registry import (
    load_publisher_registry,
    normalize_publisher_name,
)
from services.publisher.service import (
    review_publisher_assignment,
    stage_publisher_resolution,
)


def report_row(**overrides):
    row = {
        "id": 12,
        "source_uid": uuid.UUID("a61d483f-823f-49d3-8775-b91ce16e2b58"),
        "report_title": "Medicaid Audit",
        "audit_organization": (
            "Office of Inspector General, U.S. Department of Health and Human Services"
        ),
        "publisher_name_raw": None,
        "publisher_key": None,
        "publisher_resolution_method": None,
        "original_report_source_url": "https://oig.hhs.gov/example.pdf",
        "content_sha256": "a" * 64,
        "hidden": False,
        "lifecycle_status": "active",
    }
    row.update(overrides)
    return row


class PublisherRegistryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = load_publisher_registry()

    def test_name_normalization_is_case_and_punctuation_insensitive(self):
        self.assertEqual(
            normalize_publisher_name(" U.S.  Department & Office "),
            "u s department office",
        )

    def test_hhs_oig_variants_share_one_identity(self):
        variants = (
            "Office of Inspector General, U.S. Department of Health and Human Services",
            "U.S. Department of Health and Human Services Office of Inspector General",
            "Department of Health and Human Services, Office of Inspector General, Office of Audit Services",
        )
        self.assertEqual(
            {self.registry.resolve(name).publisher_key for name in variants},
            {"hhs-oig"},
        )

    def test_federal_agencies_remain_distinct_publishers(self):
        self.assertEqual(
            self.registry.resolve("Centers for Medicare and Medicaid Services").publisher_key,
            "cms",
        )
        self.assertEqual(
            self.registry.resolve("U.S. Government Accountability Office").publisher_key,
            "gao",
        )

    def test_domain_is_only_a_candidate_without_an_alias(self):
        resolution = self.registry.resolve(
            "Unknown", "https://oig.hhs.gov/reports/audit.pdf"
        )
        self.assertFalse(resolution.resolved)
        self.assertEqual(resolution.method, "domain_candidate")
        self.assertEqual(resolution.domain_candidates, ("hhs-oig",))

    def test_texas_state_auditor_and_hhsc_oig_are_distinct(self):
        self.assertEqual(
            self.registry.resolve("Texas State Auditor's Office").publisher_key,
            "texas-state-auditor",
        )
        self.assertEqual(
            self.registry.resolve(
                "Texas Health and Human Services Office of Inspector General"
            ).publisher_key,
            "texas-hhsc-oig",
        )


class PublisherBackfillTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = load_publisher_registry()

    def test_exact_alias_is_bulk_candidate(self):
        candidate = build_candidate(report_row(), self.registry)
        self.assertEqual(candidate["disposition"], "exact_alias_candidate")
        self.assertEqual(candidate["proposedPublisherKey"], "hhs-oig")

    def test_unknown_domain_match_requires_review(self):
        candidate = build_candidate(
            report_row(audit_organization="Unknown"), self.registry
        )
        self.assertEqual(candidate["disposition"], "exception")
        self.assertEqual(candidate["domainCandidates"], ["hhs-oig"])
        self.assertIn(
            "domain_candidate_requires_review", candidate["exceptionReasons"]
        )

    def test_legacy_auditor_conflicting_with_domain_requires_review(self):
        candidate = build_candidate(
            report_row(
                audit_organization="Kentucky Auditor of Public Accounts",
                original_report_source_url="https://oig.hhs.gov/partnership.pdf",
            ),
            self.registry,
        )
        self.assertEqual(candidate["disposition"], "exception")
        self.assertEqual(
            candidate["proposedPublisherKey"],
            "kentucky-auditor-public-accounts",
        )
        self.assertIn(
            "legacy_auditor_conflicts_with_source_domain",
            candidate["exceptionReasons"],
        )

    def test_existing_conflict_is_not_overwritten(self):
        candidate = build_candidate(
            report_row(publisher_key="cms"), self.registry
        )
        self.assertEqual(candidate["disposition"], "conflict")

    def test_manual_decision_stays_reviewed_despite_alias_conflict(self):
        candidate = build_candidate(
            report_row(
                publisher_key="cms",
                publisher_resolution_method="manual_review",
            ),
            self.registry,
        )
        self.assertEqual(candidate["disposition"], "already_normalized")

    def test_incomplete_unknown_record_is_ignored(self):
        candidate = build_candidate(
            report_row(
                audit_organization="Unknown",
                original_report_source_url=None,
                hidden=True,
                lifecycle_status="quarantined",
            ),
            self.registry,
        )
        self.assertEqual(candidate["disposition"], "ignored_incomplete")

    def test_private_firms_are_canonical_without_state_jurisdiction(self):
        for name, key in (
            ("Accuity LLP", "accuity"),
            ("Myers and Stauffer LC", "myers-and-stauffer"),
        ):
            resolution = self.registry.resolve(name)
            self.assertEqual(resolution.publisher_key, key)
            self.assertIsNone(self.registry.by_key[key].jurisdiction_code)

    def test_artifact_reconciles_all_rows(self):
        artifact = build_backfill_artifact(
            [report_row(), report_row(id=13, audit_organization="Unknown")],
            self.registry,
        )
        self.assertEqual(artifact["summary"]["totalReports"], 2)
        self.assertEqual(artifact["summary"]["exact_alias_candidate"], 1)
        self.assertEqual(artifact["summary"]["exception"], 1)

    def test_fingerprint_changes_with_raw_publisher(self):
        first = report_row()
        second = report_row(publisher_name_raw="Changed publisher")
        self.assertNotEqual(report_fingerprint(first), report_fingerprint(second))


class PublisherStagingTests(unittest.TestCase):
    def test_exact_alias_populates_additive_fields(self):
        class FakeReport:
            publisher_name_raw = None
            publisher_key = None
            publisher_resolution_method = None
            publisher_rule_version = None
            publisher_reviewed_at = None
            publisher_reviewed_by = None
            original_report_source_url = "https://oig.hhs.gov/example.pdf"

        report = FakeReport()
        changed = stage_publisher_resolution(
            report,
            raw_name="Office of Inspector General, U.S. Department of Health and Human Services",
        )
        self.assertTrue(changed)
        self.assertEqual(report.publisher_key, "hhs-oig")
        self.assertEqual(report.publisher_resolution_method, "registry_alias")

    def test_conflicting_existing_assignment_is_preserved(self):
        class FakeReport:
            publisher_name_raw = None
            publisher_key = "cms"
            publisher_resolution_method = "manual"
            publisher_rule_version = "manual-v1"
            publisher_reviewed_at = None
            publisher_reviewed_by = "reviewer"
            original_report_source_url = None

        report = FakeReport()
        changed = stage_publisher_resolution(
            report,
            raw_name="U.S. Government Accountability Office",
        )
        self.assertFalse(changed)
        self.assertEqual(report.publisher_key, "cms")

    def test_manual_review_requires_only_publisher_and_automatic_reviewer(self):
        class FakeReport:
            publisher_key = None
            publisher_resolution_method = None
            publisher_rule_version = None
            publisher_reviewed_at = None
            publisher_reviewed_by = None

        report = FakeReport()
        review_publisher_assignment(
            report,
            publisher_key="illinois-auditor-general",
            reviewer_id="local-admin",
        )
        self.assertEqual(report.publisher_key, "illinois-auditor-general")
        self.assertEqual(report.publisher_resolution_method, "manual_review")
        self.assertEqual(report.publisher_reviewed_by, "local-admin")

    def test_manual_review_rejects_unknown_publisher(self):
        class FakeReport:
            pass

        with self.assertRaisesRegex(ValueError, "canonical publisher"):
            review_publisher_assignment(
                FakeReport(),
                publisher_key="not-a-publisher",
                reviewer_id="local-admin",
            )


if __name__ == "__main__":
    unittest.main()
