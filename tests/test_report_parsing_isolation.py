"""Docling stays out of the project environment and parsing out of ingestion."""

import ast
from pathlib import Path
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
SOURCES = [ROOT / name for name in ("app.py", "main.py", "models.py")] + [
    path
    for folder in ("app", "services", "utils", "ingest", "scraper", "scripts")
    for path in sorted((ROOT / folder).rglob("*.py"))
]


def _imports(node) -> set[str]:
    if isinstance(node, ast.Import):
        return {alias.name for alias in node.names}
    if isinstance(node, ast.ImportFrom):
        return {("." * node.level) + (node.module or "")}
    return set()


class IsolationTests(unittest.TestCase):
    def test_docling_is_only_imported_inside_parsing_functions(self):
        for path in SOURCES:
            tree = ast.parse(path.read_text("utf-8"))
            inside = {id(n) for f in ast.walk(tree) if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))
                      for n in ast.walk(f)}
            for node in ast.walk(tree):
                if any(name.split(".")[0] in {"docling", "docling_core", "torch"} for name in _imports(node)):
                    self.assertIn("services/report_parsing/", path.as_posix(), path)
                    self.assertIn(id(node), inside, f"{path} imports Docling at module level")

    def test_only_the_parsing_cli_uses_the_parsing_service(self):
        # Ingestion is connected in Phase 5, not before.
        users = {
            path.relative_to(ROOT).as_posix()
            for path in SOURCES
            for node in ast.walk(ast.parse(path.read_text("utf-8")))
            if any("report_parsing" in name for name in _imports(node))
            and "services/report_parsing/" not in path.as_posix()
        }
        self.assertEqual(users, {"scripts/report_parsing.py"})

    def test_importing_the_service_does_not_load_docling_or_the_app(self):
        code = (
            "import sys\n"
            "from services.report_parsing import converter, jobs, resolve, service, verification\n"
            "print(sorted({'docling', 'docling_core', 'torch', 'app'} & set(sys.modules)))"
        )
        output = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
        self.assertEqual(output.stdout.strip(), "[]")


if __name__ == "__main__":
    unittest.main()
