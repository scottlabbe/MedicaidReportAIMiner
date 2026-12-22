from pathlib import Path
import tempfile
import unittest

import fitz

from services.report_parsing.text_layer import NoTextLayerError, inspect_text_layer, require_text_layer


def _image(level: int) -> bytes:
    pixmap = fitz.Pixmap(fitz.csGRAY, fitz.IRect(0, 0, 60, 80), False)
    pixmap.clear_with(level)
    return pixmap.tobytes("png")


class TextLayerTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "report.pdf"

    def _inspect(self, *kinds):
        document = fitz.open()
        for kind in kinds:
            page = document.new_page()
            if kind in {"scan", "photo"}:
                page.insert_image(page.rect, stream=_image(250 if kind == "scan" else 90), keep_proportion=False)
            if kind == "logo":
                page.insert_image(fitz.Rect(10, 10, 60, 60), stream=_image(250))
            if kind == "scan":
                page.insert_text((72, 40), "Appendix E")
            if kind == "text":
                page.insert_textbox(page.rect + (50, 50, -50, -50), "Medicaid audit finding text " * 20)
        document.save(self.path)
        document.close()
        return inspect_text_layer(self.path)

    def test_only_scanned_pages_are_recorded(self):
        report = self._inspect("text", "scan", "blank", "photo", "logo", "text")
        self.assertEqual([page["page"] for page in report.image_only_pages], [2])
        self.assertEqual(report.image_only_pages[0]["words"], 2)
        require_text_layer(report)

    def test_half_scanned_is_kept_and_mostly_scanned_fails(self):
        require_text_layer(self._inspect("text", "scan"))
        with self.assertRaisesRegex(NoTextLayerError, "2 of 3 pages are scanned images: 2, 3"):
            require_text_layer(self._inspect("text", "scan", "scan"))

    def test_document_without_any_words_fails(self):
        with self.assertRaisesRegex(NoTextLayerError, "no page"):
            require_text_layer(self._inspect("blank", "photo"))


if __name__ == "__main__":
    unittest.main()
