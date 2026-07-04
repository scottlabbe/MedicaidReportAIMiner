import copy
import unittest
import uuid
from types import SimpleNamespace

from services.topic_evidence.digest import (
    build_classifier_input,
    build_report_content_payload,
    canonical_json_bytes,
    sha256_canonical_json,
)
from services.topic_evidence.taxonomy import load_taxonomy, taxonomy_sha256


def entity(source_uid, attribute, text):
    return SimpleNamespace(source_uid=source_uid, **{attribute: text})


class TopicEvidenceDigestTests(unittest.TestCase):
    def setUp(self):
        self.report = SimpleNamespace(
            source_uid=uuid.UUID("b159654c-1eaa-45db-867a-a25a10501828"),
            report_title="Managed Care Oversight",
            audit_organization="State Auditor",
            publication_date=None,
            publication_year=2025,
            publication_month=4,
            publication_day=None,
            state="IL",
            audit_scope="Calendar year 2024",
            overall_conclusion="Monitoring was insufficient.",
            potential_objective_summary=None,
            objectives=[
                entity(
                    uuid.UUID("360f031a-fe7c-50c1-8709-298de4a7ce69"),
                    "objective_text",
                    "Review MCO oversight.",
                )
            ],
            findings=[
                entity(
                    uuid.UUID("18cabf1c-ded7-5934-ae90-043df6ef3807"),
                    "finding_text",
                    "The agency did not monitor encounter submissions.",
                )
            ],
            recommendations=[],
        )

    def test_canonical_json_ignores_mapping_order(self):
        self.assertEqual(
            canonical_json_bytes({"b": 2, "a": 1}),
            canonical_json_bytes({"a": 1, "b": 2}),
        )

    def test_entity_order_is_stabilized_by_source_uid(self):
        baseline = build_report_content_payload(self.report)
        self.report.findings = list(reversed(self.report.findings))
        self.assertEqual(baseline, build_report_content_payload(self.report))

    def test_material_content_change_changes_digest(self):
        baseline = sha256_canonical_json(build_report_content_payload(self.report))
        self.report.findings[0].finding_text += " Changed."
        changed = sha256_canonical_json(build_report_content_payload(self.report))
        self.assertNotEqual(baseline, changed)

    def test_classifier_revision_changes_input_not_content_digest(self):
        taxonomy = load_taxonomy()
        common = {
            "taxonomy": taxonomy,
            "taxonomy_sha256": taxonomy_sha256(taxonomy),
            "prompt_version": "topic-prompt/1",
            "prompt_sha256": "a" * 64,
            "output_schema_version": "topic-proposal/1",
            "provider": "openai",
        }
        _, content_one, input_one = build_classifier_input(
            self.report, model="model-a", **common
        )
        _, content_two, input_two = build_classifier_input(
            self.report, model="model-b", **common
        )
        self.assertEqual(content_one, content_two)
        self.assertNotEqual(input_one, input_two)

    def test_taxonomy_change_changes_classifier_digest(self):
        taxonomy = load_taxonomy()
        changed_taxonomy = copy.deepcopy(taxonomy)
        changed_taxonomy["topics"][0]["scope"] += " Additional scope."
        common = {
            "prompt_version": "topic-prompt/1",
            "prompt_sha256": "a" * 64,
            "output_schema_version": "topic-proposal/1",
            "provider": "openai",
            "model": "model-a",
        }
        _, _, baseline = build_classifier_input(
            self.report,
            taxonomy=taxonomy,
            taxonomy_sha256=taxonomy_sha256(taxonomy),
            **common,
        )
        _, _, changed = build_classifier_input(
            self.report,
            taxonomy=changed_taxonomy,
            taxonomy_sha256=taxonomy_sha256(changed_taxonomy),
            **common,
        )
        self.assertNotEqual(baseline, changed)


if __name__ == "__main__":
    unittest.main()
