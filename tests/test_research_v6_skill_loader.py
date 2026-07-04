import unittest
from pathlib import Path

from services.research_v6.tools.skill_loader import (
    load_skill_queries,
    match_skill_query_from_catalog,
)


class ResearchV6SkillLoaderTests(unittest.TestCase):
    def test_loads_v6_skill_queries(self):
        root = Path("services/research_v6/agents/sql_agent/skills")
        skills = load_skill_queries(root)
        names = {item["name"] for item in skills}
        self.assertGreaterEqual(len(skills), 3)
        self.assertIn("keyword_report_discovery", names)
        self.assertIn("keyword_findings_direct", names)
        self.assertIn("keyword_recommendations_direct", names)
        for item in skills:
            self.assertTrue(item["description"])
            self.assertTrue(item["use_when"])
            self.assertIn(":topic_like", item["sql"])
            self.assertNotIn(":row_limit", item["sql"])

    def test_matches_skill_by_task_text(self):
        root = Path("services/research_v6/agents/sql_agent/skills")
        skill = match_skill_query_from_catalog(
            task="Identify findings related to managed care and rank by severity.",
            skills=load_skill_queries(root),
        )
        self.assertIsNotNone(skill)
        self.assertEqual(skill["name"], "keyword_findings_direct")

    def test_does_not_match_irrelevant_query(self):
        root = Path("services/research_v6/agents/sql_agent/skills")
        skill = match_skill_query_from_catalog(
            task="What is the weather in Texas today?",
            skills=load_skill_queries(root),
        )
        self.assertIsNone(skill)

    def test_skill_docs_files_present(self):
        root = Path("services/research_v6/agents/sql_agent/skills")
        schema = (root / "schema.md").read_text(encoding="utf-8")
        examples = (root / "examples.md").read_text(encoding="utf-8")
        guide = (root / "SKILL.md").read_text(encoding="utf-8")
        self.assertIn("reports", schema.lower())
        self.assertIn("keywords", schema.lower())
        self.assertIn("task", examples.lower())
        self.assertIn("sql skill library", guide.lower())


if __name__ == "__main__":
    unittest.main()
