import unittest

from services.research_v6.agents.planner.agent import _parse_tasks


class ResearchV6PlannerParserTests(unittest.TestCase):
    def test_parse_structured_task_format(self):
        markdown = """
# Research Plan

## Tasks

### Task 1
- **ID:** task_001
- **Description:** Identify managed care reports.
- **Data need:** Report metadata and publication dates.
- **Status:** pending
- **Notes:** 
- **Depends on:** none

### Task 2
- **ID:** task_002
- **Description:** Aggregate findings by state.
- **Data need:** Finding severity and report state.
- **Status:** in_progress
- **Notes:** Waiting on corpus.
- **Depends on:** task_001
"""
        tasks = _parse_tasks(markdown)
        self.assertEqual(len(tasks), 2)
        self.assertEqual(tasks[0].task_id, "task_001")
        self.assertEqual(tasks[0].status, "pending")
        self.assertEqual(tasks[0].depends_on, [])
        self.assertEqual(tasks[1].task_id, "task_002")
        self.assertEqual(tasks[1].status, "in_progress")
        self.assertEqual(tasks[1].depends_on, ["task_001"])

    def test_parse_legacy_task_format_maps_retry_to_pending(self):
        markdown = """
# Research Plan

## Tasks

T1 - Identify managed-care report corpus
- Goal: Build report list.
- Data needed: report_id, title, publication_date.
- Status: needs_retry

T2 - State-level severity patterns
- Data needed: severity_score, state.
- Status: complete
"""
        tasks = _parse_tasks(markdown)
        self.assertEqual(len(tasks), 2)
        self.assertEqual(tasks[0].task_id, "task_001")
        self.assertEqual(tasks[0].status, "pending")
        self.assertEqual(tasks[1].task_id, "task_002")
        self.assertEqual(tasks[1].status, "complete")


if __name__ == "__main__":
    unittest.main()
