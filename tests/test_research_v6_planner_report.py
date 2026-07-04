import tempfile
import unittest
from pathlib import Path

from services.research_v6.config import ResearchV6Config
from services.research_v6.main import assemble_system_prompt
from services.research_v6.tools.file_ops import WorkspaceFileOps


class ResearchV6PromptAndWorkspaceTests(unittest.TestCase):
    def test_prompt_assembly_uses_shared_context_and_agent_prompt(self):
        config = ResearchV6Config()
        planner_prompt_path = str(Path(config.agents_root) / "planner" / "prompt.md")
        assembled = assemble_system_prompt(config.shared_context_path, planner_prompt_path)

        self.assertIn("multi-agent Medicaid audit research team", assembled)
        self.assertIn("You are the Planner agent", assembled)
        self.assertIn("\n\n---\n\n", assembled)

    def test_workspace_file_ops_prevents_path_traversal(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            file_ops = WorkspaceFileOps(tmp_dir)
            with self.assertRaises(ValueError):
                file_ops.write_workspace_file("../escape.md", "nope")

    def test_workspace_append_uses_markdown_separator(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            file_ops = WorkspaceFileOps(tmp_dir)
            file_ops.append_workspace_file("findings.md", "first")
            file_ops.append_workspace_file("findings.md", "second")
            content = file_ops.read_workspace_file("findings.md")

            self.assertIn("first", content)
            self.assertIn("second", content)
            self.assertIn("\n---\n\n", content)


if __name__ == "__main__":
    unittest.main()
