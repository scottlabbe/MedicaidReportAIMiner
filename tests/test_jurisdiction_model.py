import unittest
import uuid

from pydantic import ValidationError

from services.jurisdiction.authority import resolve_source_jurisdiction
from services.jurisdiction.backfill import (
    build_backfill_artifact,
    build_backfill_candidate,
    report_fingerprint,
)
from services.jurisdiction.constants import JURISDICTION_NAMES
from services.jurisdiction.repair import build_repair_artifact
from services.jurisdiction.schemas import (
    JurisdictionExtractionFields,
    SubjectJurisdictionData,
)
from services.jurisdiction.service import (
    review_report_jurisdictions,
    stable_assignment_uid,
)
from services.jurisdiction.validation import (
    AssignmentState,
    validate_public_jurisdiction_state,
)


def report_row(**overrides):
    row = {
        "id": 167,
        "source_uid": uuid.UUID("e45aee3f-871a-4c5e-b861-ebd890006d23"),
        "state": "MS",
        "report_title": "Mississippi Medicaid Overpayments",
        "audit_organization": (
            "Office of Inspector General, U.S. Department of Health and Human Services"
        ),
        "audit_scope": "We audited Mississippi Medicaid overpayments.",
        "objectives": "Determine whether Mississippi returned overpayments.",
        "original_report_source_url": "https://oig.hhs.gov/example.pdf",
        "content_sha256": "a" * 64,
        "hidden": False,
        "lifecycle_status": "active",
    }
    row.update(overrides)
    return row


class AuthorityResolutionTests(unittest.TestCase):
    def test_federal_alias_resolves_without_using_legacy_subject(self):
        result = resolve_source_jurisdiction(
            "Office of Inspector General, U.S. Department of Health and Human Services"
        )
        self.assertEqual(result.code, "US")
        self.assertTrue(result.reviewed)

    def test_texas_hhs_is_not_confused_with_federal_hhs(self):
        result = resolve_source_jurisdiction(
            "Texas Health and Human Services Office of Inspector General"
        )
        self.assertEqual(result.code, "TX")

    def test_unknown_model_source_stays_provisional(self):
        result = resolve_source_jurisdiction("Unmapped Auditor", proposed_code="GA")
        self.assertEqual(result.code, "GA")
        self.assertFalse(result.reviewed)

    def test_unknown_source_is_not_guessed(self):
        result = resolve_source_jurisdiction("Unmapped Auditor")
        self.assertIsNone(result.code)
        self.assertFalse(result.reviewed)

    def test_source_domain_is_trusted(self):
        result = resolve_source_jurisdiction(
            "Unmapped Name", "https://oig.hhs.gov/reports/audit.pdf"
        )
        self.assertEqual(result.code, "US")
        self.assertEqual(result.method, "source_domain")

    def test_exact_state_publisher_takes_precedence_over_federal_file_host(self):
        result = resolve_source_jurisdiction(
            "Massachusetts Office of the State Auditor",
            "https://medicaid.gov/example.pdf",
        )
        self.assertEqual(result.code, "MA")
        self.assertEqual(result.method, "authority_alias")

    def test_current_new_york_comptroller_domain_is_trusted(self):
        result = resolve_source_jurisdiction(
            "Unknown",
            "https://www.osc.ny.gov/files/state-agencies/audits/report.pdf",
        )
        self.assertEqual(result.code, "NY")
        self.assertEqual(result.method, "source_domain")

    def test_manual_review_cannot_override_trusted_publisher_source(self):
        class FakeReport:
            audit_organization = (
                "U.S. Department of Health and Human Services, "
                "Office of Inspector General"
            )
            original_report_source_url = "https://oig.hhs.gov/example.pdf"

        with self.assertRaisesRegex(ValueError, "must be US"):
            review_report_jurisdictions(
                None,
                FakeReport(),
                source_code="WI",
                scope_type="single_jurisdiction",
                subjects=[],
                reviewer_id="reviewer",
            )

    def test_manual_review_identifies_duplicate_subject_codes(self):
        class FakeReport:
            audit_organization = (
                "U.S. Department of Health and Human Services, "
                "Office of Inspector General"
            )
            original_report_source_url = "https://oig.hhs.gov/example.pdf"

        duplicate = {
            "code": "CA",
            "relationship": "included_in_scope",
            "evidence_source": "source_document",
            "evidence_snapshot": "California was one of 14 audited states.",
        }
        with self.assertRaisesRegex(ValueError, "Duplicate code.*CA"):
            review_report_jurisdictions(
                None,
                FakeReport(),
                source_code="US",
                scope_type="multi_jurisdiction",
                subjects=[duplicate, duplicate],
                reviewer_id="reviewer",
            )


class JurisdictionSchemaTests(unittest.TestCase):
    def test_unknown_subject_code_is_rejected(self):
        with self.assertRaises(ValidationError):
            SubjectJurisdictionData.model_validate(
                {
                    "code": "ZZ",
                    "relationship": "primary_subject",
                    "evidence_source": "report_title",
                    "evidence_snapshot": "A report about an unknown code",
                }
            )

    def test_multi_state_requires_two_explicit_subjects(self):
        with self.assertRaises(ValidationError):
            JurisdictionExtractionFields.model_validate(
                {
                    "source_jurisdiction_code": "US",
                    "jurisdiction_scope_type": "multi_jurisdiction",
                    "subject_jurisdictions": [
                        {
                            "code": "TX",
                            "relationship": "included_in_scope",
                            "evidence_source": "audit_scope",
                            "evidence_snapshot": "Texas was selected for review.",
                        }
                    ],
                }
            )

    def test_national_scope_rejects_blanket_state_assignments(self):
        with self.assertRaises(ValidationError):
            JurisdictionExtractionFields.model_validate(
                {
                    "source_jurisdiction_code": "US",
                    "jurisdiction_scope_type": "national",
                    "subject_jurisdictions": [
                        {
                            "code": "TX",
                            "relationship": "included_in_scope",
                            "evidence_source": "audit_scope",
                            "evidence_snapshot": "National policy applies to Texas.",
                        }
                    ],
                }
            )

    def test_assignment_identity_is_revision_sensitive_and_repeatable(self):
        payload = JurisdictionExtractionFields.model_validate(
            {
                "source_jurisdiction_code": "US",
                "jurisdiction_scope_type": "single_jurisdiction",
                "subject_jurisdictions": [
                    {
                        "code": "LA",
                        "relationship": "primary_subject",
                        "evidence_source": "report_title",
                        "evidence_snapshot": "Behavioral Health Services Denials in Louisiana",
                    }
                ],
            }
        )
        report_uid = uuid.uuid4()
        first = stable_assignment_uid(report_uid, payload.subject_jurisdictions[0])
        second = stable_assignment_uid(report_uid, payload.subject_jurisdictions[0])
        self.assertEqual(first, second)


class BackfillPolicyTests(unittest.TestCase):
    def test_canonical_seed_vocabulary_has_federal_states_dc_and_territories(self):
        self.assertEqual(len(JURISDICTION_NAMES), 57)
        for code in ("US", "TX", "DC", "AS", "GU", "MP", "PR", "VI"):
            self.assertIn(code, JURISDICTION_NAMES)

    def test_non_us_federal_report_bulk_transfers_subject_but_source_is_us(self):
        candidate = build_backfill_candidate(report_row())
        self.assertEqual(candidate["disposition"], "bulk_rule_candidate")
        self.assertEqual(candidate["sourceJurisdiction"]["code"], "US")
        self.assertEqual(candidate["subjects"][0]["code"], "MS")
        self.assertEqual(candidate["subjects"][0]["relationship"], "primary_subject")

    def test_state_authority_uses_same_source_and_subject(self):
        candidate = build_backfill_candidate(
            report_row(
                state="TX",
                audit_organization="Texas State Auditor's Office",
                original_report_source_url=None,
                report_title="Texas Medicaid Audit",
                audit_scope="Texas Medicaid claims were reviewed.",
            )
        )
        self.assertEqual(candidate["sourceJurisdiction"]["code"], "TX")
        self.assertEqual(candidate["subjects"][0]["code"], "TX")

    def test_non_us_multi_state_signal_is_routed_to_exception_review(self):
        candidate = build_backfill_candidate(
            report_row(
                state="TX",
                report_title="Multiple States Medicaid Review",
                audit_scope="Texas and Ohio were included in the sample.",
            )
        )
        self.assertEqual(candidate["disposition"], "exception")
        self.assertIn("multi_state_signal", candidate["exceptionReasons"])

    def test_state_authority_multi_state_language_still_uses_approved_transfer(self):
        candidate = build_backfill_candidate(
            report_row(
                state="OR",
                audit_organization="Oregon Secretary of State, Audits Division",
                original_report_source_url=None,
                report_title="Without Federal Action, States Will Continue to Pay",
                audit_scope="Oregon Medicaid payments were audited.",
            )
        )
        self.assertEqual(candidate["disposition"], "bulk_rule_candidate")
        self.assertEqual(candidate["sourceJurisdiction"]["code"], "OR")
        self.assertEqual(candidate["subjects"][0]["code"], "OR")

    def test_legacy_us_multi_state_report_is_never_bulk_published(self):
        candidate = build_backfill_candidate(
            report_row(
                id=44,
                state="US",
                report_title="Twelve Selected States Did Not Accurately Calculate the Federal Share",
                audit_scope="The review selected Texas and Ohio for detailed testing.",
            )
        )
        self.assertEqual(candidate["disposition"], "exception")
        self.assertEqual(candidate["scopeType"], "multi_jurisdiction")
        self.assertEqual(candidate["subjects"], [])
        self.assertIn(
            "multi_state_scope_requires_review", candidate["exceptionReasons"]
        )

    def test_us_title_match_remains_provisional_until_manual_review(self):
        candidate = build_backfill_candidate(
            report_row(
                state="US",
                report_title="Louisiana Medicaid Payment Review",
                audit_scope="Louisiana claims were reviewed.",
                objectives="Review Louisiana claims.",
            )
        )
        self.assertEqual(candidate["disposition"], "exception")
        self.assertEqual(candidate["reviewStatus"], "pending_manual_review")
        self.assertEqual(candidate["subjects"][0]["reviewStatus"], "provisional")

    def test_national_candidate_does_not_expand_to_state_assignments(self):
        candidate = build_backfill_candidate(
            report_row(
                state="US",
                report_title="National Medicaid Program Integrity Review",
                audit_scope="Nationwide program administration was reviewed.",
                objectives="Review nationwide federal oversight.",
            )
        )
        self.assertEqual(candidate["disposition"], "exception")
        self.assertEqual(candidate["subjects"], [])

    def test_artifact_reconciles_every_input_row(self):
        artifact = build_backfill_artifact(
            [report_row(), report_row(id=44, state="US")]
        )
        self.assertEqual(artifact["summary"]["totalReports"], 2)
        self.assertEqual(
            artifact["summary"]["bulkRuleCandidates"]
            + artifact["summary"]["exceptions"],
            2,
        )
        self.assertEqual(
            sum(row["total"] for row in artifact["reconciliation"]["byLegacyState"]),
            2,
        )

    def test_fingerprint_changes_when_scope_changes(self):
        first = report_row()
        second = report_row(audit_scope="Changed authoritative scope")
        self.assertNotEqual(report_fingerprint(first), report_fingerprint(second))


class PublicInvariantTests(unittest.TestCase):
    def test_unknown_scope_is_not_publication_ready(self):
        errors = validate_public_jurisdiction_state(
            source_code="US",
            source_review_status="reviewed",
            scope_type="unknown",
            assignments=[],
        )
        self.assertTrue(any("unknown" in error for error in errors))

    def test_multi_state_publication_requires_two_reviewed_subjects(self):
        errors = validate_public_jurisdiction_state(
            source_code="US",
            source_review_status="reviewed",
            scope_type="multi_jurisdiction",
            assignments=[
                AssignmentState("TX", "included_in_scope", "reviewed")
            ],
        )
        self.assertTrue(any("at least two" in error for error in errors))

    def test_valid_federal_multi_state_report_passes(self):
        errors = validate_public_jurisdiction_state(
            source_code="US",
            source_review_status="reviewed",
            scope_type="multi_jurisdiction",
            assignments=[
                AssignmentState("TX", "included_in_scope", "reviewed"),
                AssignmentState("OH", "included_in_scope", "reviewed"),
            ],
        )
        self.assertEqual(errors, [])


class RepairPlanningTests(unittest.TestCase):
    def test_repair_plan_separates_mechanical_and_semantic_changes(self):
        baseline = {
            "schemaVersion": "jurisdiction-backfill/1",
            "reports": [
                {
                    "reportId": 1,
                    "visible": True,
                    "legacyState": "US",
                    "scopeType": "multi_jurisdiction",
                    "sourceJurisdiction": {"code": "US"},
                }
            ],
        }
        current = [
            {
                "id": 1,
                "source_uid": uuid.uuid4(),
                "state": "WI",
                "report_title": "Selected States Review",
                "audit_organization": (
                    "U.S. Department of Health and Human Services, "
                    "Office of Inspector General"
                ),
                "audit_scope": "Selected states were reviewed.",
                "objectives": "Review selected states.",
                "original_report_source_url": "https://oig.hhs.gov/example.pdf",
                "content_sha256": "a" * 64,
                "hidden": True,
                "lifecycle_status": "quarantined",
                "status": "processing",
                "source_jurisdiction_code": "WI",
                "source_jurisdiction_method": "manual_review",
                "source_jurisdiction_review_status": "reviewed",
                "jurisdiction_scope_type": "national",
                "jurisdiction_review_status": "reviewed",
            }
        ]
        artifact = build_repair_artifact(baseline, current, {1: []})
        report = artifact["reports"][0]
        self.assertEqual(
            set(report["mechanicalChanges"]),
            {"legacyState", "publicationVisibility", "sourceJurisdiction"},
        )
        self.assertEqual(
            report["semanticReviewReasons"],
            ["bounded_multi_state_scope_recheck"],
        )
        self.assertEqual(artifact["summary"]["reportsWithMechanicalChanges"], 1)
        self.assertEqual(artifact["summary"]["semanticReReviewReports"], 1)
        self.assertEqual(artifact["summary"]["baselineVisibleReports"], 1)
        self.assertEqual(artifact["summary"]["currentVisibleReports"], 0)
        context = report["semanticReviewContext"]
        self.assertEqual(context["current"]["scopeType"], "national")
        self.assertEqual(
            context["baselineCandidate"]["scopeType"],
            "multi_jurisdiction",
        )
        self.assertEqual(context["current"]["subjects"], [])


if __name__ == "__main__":
    unittest.main()
