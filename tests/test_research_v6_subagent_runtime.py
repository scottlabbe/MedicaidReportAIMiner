import unittest

from services.research_v6.agents.planner.agent import _generate_tasks, _parse_tasks, _render_plan


class ResearchV6PlannerSchemaTests(unittest.TestCase):
    def test_generated_tasks_have_valid_ids_and_bounded_count(self):
        tasks = _generate_tasks("managed care oversight trends")
        self.assertGreaterEqual(len(tasks), 2)
        self.assertLessEqual(len(tasks), 6)
        self.assertTrue(all(task.task_id.startswith("task_") for task in tasks))
        self.assertTrue(all(task.status == "pending" for task in tasks))

    def test_render_and_parse_plan_round_trip(self):
        tasks = _generate_tasks("financial impact in audits")
        plan_markdown = _render_plan(question="financial impact in audits", status="in_progress", tasks=tasks)
        parsed = _parse_tasks(plan_markdown)

        self.assertEqual(len(parsed), len(tasks))
        self.assertTrue(all(item.status in {"pending", "in_progress", "complete", "skipped"} for item in parsed))
        self.assertTrue(all(bool(item.description.strip()) for item in parsed))


if __name__ == "__main__":
    unittest.main()
