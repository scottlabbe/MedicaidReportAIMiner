import unittest

from services.research_v6.agents.evaluator.agent import EvaluatorAgent
from services.research_v6.config import ResearchV6Config


class ResearchV6EvaluatorTests(unittest.TestCase):
    def test_fallback_floors_scores_when_no_data_and_unanswered(self):
        agent = EvaluatorAgent(
            config=ResearchV6Config(force_fallback_logic=True),
            system_prompt="evaluator",
        )
        output = agent.evaluate(
            question="Which states are highest severity?",
            final_report_markdown=(
                "No validated recurring oversight findings. "
                "The requested analysis is blocked by database session failures."
            ),
            findings_markdown="# Research Findings\n\n_No rows returned._\n",
        )

        self.assertIn("**Responsiveness:** 1", output)
        self.assertIn("**Data support:** 1", output)
        self.assertIn("**Completeness:** 1", output)

    def test_fallback_does_not_floor_when_results_are_present(self):
        agent = EvaluatorAgent(
            config=ResearchV6Config(force_fallback_logic=True),
            system_prompt="evaluator",
        )
        output = agent.evaluate(
            question="Which states are highest severity?",
            final_report_markdown="State rankings were computed from validated findings.",
            findings_markdown=(
                "# Research Findings\n\n"
                "**Results (2 rows):**\n"
                "| report_id | state |\n"
                "| --- | --- |\n"
                "| 100 | TX |\n"
            ),
        )

        self.assertNotIn("**Data support:** 1", output)


if __name__ == "__main__":
    unittest.main()
