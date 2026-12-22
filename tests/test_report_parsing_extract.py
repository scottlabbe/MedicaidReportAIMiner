"""Heading paths and derived files, using stand-ins for Docling objects."""

import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from services.report_parsing.extract import extract_blocks, plain_text


def _item(index, label, text, level=None, layer="body", page=1):
    box = SimpleNamespace(l=1, t=1, r=9, b=9, coord_origin=SimpleNamespace(value="TOPLEFT"))
    return SimpleNamespace(
        self_ref=f"#/texts/{index}", label=SimpleNamespace(value=label), text=text, level=level,
        content_layer=SimpleNamespace(value=layer), parent=None,
        prov=[SimpleNamespace(page_no=page, bbox=box)],
    )


class HeadingPathTests(unittest.TestCase):
    def _blocks(self, *items):
        document = SimpleNamespace(iterate_items=lambda **_kwargs: [(item, 1) for item in items])
        types = ModuleType("docling_core.types.doc")
        types.ContentLayer = SimpleNamespace(BODY="body", FURNITURE="furniture")
        modules = {"docling_core": ModuleType("docling_core"),
                   "docling_core.types": ModuleType("docling_core.types"), "docling_core.types.doc": types}
        with patch.dict(sys.modules, modules):
            return extract_blocks(document)[0]

    def test_siblings_stay_siblings_when_levels_are_skipped(self):
        blocks = self._blocks(
            _item(0, "section_header", "Report in Brief", 1),
            _item(1, "section_header", "Why OIG Did This Audit", 6),
            _item(2, "section_header", "How OIG Did This Audit", 6),
            _item(3, "section_header", "What OIG Found", 6),
            _item(4, "text", "California claimed $52.7 million."),
        )
        self.assertEqual(blocks[-1]["heading_path"], ["Report in Brief", "What OIG Found"])

    def test_shallower_heading_resets_deeper_ones(self):
        blocks = self._blocks(
            _item(0, "section_header", "Results", 1),
            _item(1, "section_header", "Observation 1", 2),
            _item(2, "section_header", "Recommendation 1", 4),
            _item(3, "section_header", "Observation 2", 2),
            _item(4, "text", "a"),
            _item(5, "section_header", "Appendix", 1),
            _item(6, "text", "b"),
        )
        self.assertEqual(blocks[4]["heading_path"], ["Results", "Observation 2"])
        self.assertEqual(blocks[6]["heading_path"], ["Appendix"])

    def test_furniture_never_changes_the_path(self):
        blocks = self._blocks(
            _item(0, "section_header", "Findings", 1),
            _item(1, "section_header", "Running header", 1, layer="furniture"),
            _item(2, "text", "a"),
        )
        self.assertEqual(blocks[-1]["heading_path"], ["Findings"])

    def test_plain_text_marks_pages_and_omits_furniture(self):
        blocks = self._blocks(
            _item(0, "text", "One", page=1),
            _item(1, "page_footer", "Page 1", layer="furniture", page=1),
            _item(2, "text", "Two", page=2),
        )
        self.assertEqual(plain_text(blocks), "[page 1]\n\nOne\n\n[page 2]\n\nTwo\n")


if __name__ == "__main__":
    unittest.main()
