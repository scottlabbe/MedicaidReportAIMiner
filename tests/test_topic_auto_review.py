import unittest
import uuid
from types import SimpleNamespace

from services.topic_evidence.adjudicator import AdjudicationResult
from services.topic_evidence.auto_review import (
    needs_adjudication,
    plan_proposal_decision,
)


def proposal_fixture(**overrides):
    values = {
        "topic_key": "managed_care_oversight",
        "proposed_state": "include",
        "model_rationale": "Findings describe managed care encounter gaps.",
        "model_confidence": 0.9,
        "validation_errors": [],
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class NeedsAdjudicationTests(unittest.TestCase):
    def test_uncertain_and_invalid_always_adjudicate(self):
        for state in ("uncertain", "invalid"):
            self.assertTrue(
                needs_adjudication(
                    proposal_fixture(proposed_state=state),
                    confidence_threshold=0.6,
                )
            )

    def test_confident_include_and_exclude_do_not_adjudicate(self):
        self.assertFalse(
            needs_adjudication(proposal_fixture(), confidence_threshold=0.6)
        )
        self.assertFalse(
            needs_adjudication(
                proposal_fixture(proposed_state="exclude", model_confidence=0.1),
                confidence_threshold=0.6,
            )
        )

    def test_low_or_missing_confidence_include_adjudicates(self):
        self.assertTrue(
            needs_adjudication(
                proposal_fixture(model_confidence=0.3), confidence_threshold=0.6
            )
        )
        self.assertTrue(
            needs_adjudication(
                proposal_fixture(model_confidence=None), confidence_threshold=0.6
            )
        )


class PlanProposalDecisionTests(unittest.TestCase):
    def test_clean_include_is_approved_with_model_evidence(self):
        token = f"finding:{uuid.uuid4()}"
        planned = plan_proposal_decision(proposal_fixture(), {token})
        self.assertEqual(planned.final_state, "include")
        self.assertEqual(planned.evidence_tokens, (token,))
        self.assertEqual(planned.flags, ())
        self.assertEqual(
            planned.rationale, "Findings describe managed care encounter gaps."
        )

    def test_clean_exclude_is_approved(self):
        planned = plan_proposal_decision(
            proposal_fixture(proposed_state="exclude", model_confidence=0.2),
            set(),
        )
        self.assertEqual(planned.final_state, "exclude")
        self.assertEqual(planned.flags, ())

    def test_include_without_persisted_evidence_defaults_to_exclude(self):
        planned = plan_proposal_decision(proposal_fixture(), set())
        self.assertEqual(planned.final_state, "exclude")
        self.assertEqual(planned.flags[0]["code"], "defaulted-exclude")

    def test_uncertain_without_adjudicator_defaults_to_exclude(self):
        planned = plan_proposal_decision(
            proposal_fixture(proposed_state="uncertain"), set()
        )
        self.assertEqual(planned.final_state, "exclude")
        self.assertEqual(planned.flags[0]["code"], "defaulted-exclude")
        self.assertIn("uncertain", planned.rationale)

    def test_failed_adjudication_defaults_to_exclude(self):
        planned = plan_proposal_decision(
            proposal_fixture(proposed_state="invalid"),
            set(),
            adjudicate=lambda: None,
        )
        self.assertEqual(planned.final_state, "exclude")
        self.assertEqual(planned.flags[0]["code"], "defaulted-exclude")

    def test_adjudicated_include_uses_adjudicator_evidence(self):
        token = f"recommendation:{uuid.uuid4()}"
        planned = plan_proposal_decision(
            proposal_fixture(proposed_state="uncertain"),
            set(),
            adjudicate=lambda: AdjudicationResult(
                decision="include",
                rationale="Recommendation directly addresses the topic.",
                evidence_tokens=(token,),
            ),
        )
        self.assertEqual(planned.final_state, "include")
        self.assertEqual(planned.evidence_tokens, (token,))
        self.assertEqual(planned.flags[0]["code"], "adjudicated")

    def test_adjudicated_include_without_evidence_defaults_to_exclude(self):
        planned = plan_proposal_decision(
            proposal_fixture(proposed_state="uncertain"),
            set(),
            adjudicate=lambda: AdjudicationResult(
                decision="include", rationale="No citation.", evidence_tokens=()
            ),
        )
        self.assertEqual(planned.final_state, "exclude")
        self.assertEqual(planned.flags[0]["code"], "defaulted-exclude")

    def test_adjudicated_exclude_is_flagged_but_not_defaulted(self):
        planned = plan_proposal_decision(
            proposal_fixture(model_confidence=0.2),
            {f"finding:{uuid.uuid4()}"},
            adjudicate=lambda: AdjudicationResult(
                decision="exclude",
                rationale="Evidence only broadly references Medicaid.",
                evidence_tokens=(),
            ),
        )
        self.assertEqual(planned.final_state, "exclude")
        self.assertEqual(planned.evidence_tokens, ())
        self.assertEqual([flag["code"] for flag in planned.flags], ["adjudicated"])


if __name__ == "__main__":
    unittest.main()
