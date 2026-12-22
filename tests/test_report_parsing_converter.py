"""Converter protocol, using small stand-in scripts instead of Docling."""

import io
import json
from pathlib import Path
import sys
import tempfile
import textwrap
import unittest
from hashlib import sha256
from unittest.mock import patch

from services.report_parsing import converter_child
from services.report_parsing.converter import ConverterError, ConverterProcess
from services.report_parsing.recipe import APPROVED_CONFIGURATION_SHA256
from tests.report_parsing_support import make_pdf


READY = json.dumps({
    "status": "ready", "protocol": converter_child.PROTOCOL,
    "configuration_sha256": APPROVED_CONFIGURATION_SHA256,
})


class ConverterProcessTests(unittest.TestCase):
    def _process(self, body: str, greeting: str = READY) -> ConverterProcess:
        script = f"import json, os, sys, time\nprint({greeting!r}, flush=True)\n" + textwrap.dedent(body)
        process = ConverterProcess((sys.executable, "-c", script), startup_timeout=20)
        self.addCleanup(process.close)
        return process

    def _convert(self, process, job="job-1", timeout=20):
        return process.convert(
            job=job, pdf_path=Path("a.pdf"), raw_sha256="0" * 64, staging_dir=Path("s"), timeout=timeout
        )

    def test_one_process_serves_several_jobs(self):
        process = self._process("""
            for line in sys.stdin:
                print(json.dumps({"job": json.loads(line)["job"], "status": "converted", "pid": os.getpid()}), flush=True)
        """)
        first, second = self._convert(process, "a"), self._convert(process, "b")
        self.assertEqual(first["pid"], second["pid"])

    def test_restarts_after_a_crash(self):
        process = self._process("sys.stdin.readline(); sys.exit(3)")
        for _ in range(2):
            with self.assertRaises(ConverterError) as caught:
                self._convert(process)
            self.assertEqual(caught.exception.error_class, "converter_crash")

    def test_timeout_stops_the_process(self):
        process = self._process("sys.stdin.readline(); time.sleep(60)")
        process.ensure_started()
        child = process._process
        with self.assertRaises(ConverterError) as caught:
            self._convert(process, timeout=0.2)
        self.assertEqual(caught.exception.error_class, "timeout")
        self.assertIsNotNone(child.poll())

    def test_wrong_replies_and_reported_errors(self):
        cases = {
            "child_protocol": 'print("not json", flush=True)',
            "no_text_layer": 'print(json.dumps({"job": "job-1", "status": "error", "error_class": "no_text_layer"}), flush=True)',
        }
        for expected, reply in cases.items():
            with self.subTest(expected), self.assertRaises(ConverterError) as caught:
                self._convert(self._process(f"sys.stdin.readline(); {reply}; time.sleep(5)"))
            self.assertEqual(caught.exception.error_class, expected)
        with self.assertRaises(ConverterError) as caught:
            self._convert(self._process(
                'sys.stdin.readline(); print(json.dumps({"job": "other", "status": "converted"}), flush=True)'))
        self.assertEqual(caught.exception.error_class, "child_protocol")

    def test_refused_or_different_recipe_does_not_start(self):
        refused = json.dumps({"status": "refused", "message": "torch differs"})
        other = READY.replace(APPROVED_CONFIGURATION_SHA256, "0" * 64)
        for greeting, expected in ((refused, "version_pin_mismatch"), (other, "child_protocol")):
            with self.subTest(expected), self.assertRaises(ConverterError) as caught:
                self._process("sys.stdin.readline()", greeting).ensure_started()
            self.assertEqual(caught.exception.error_class, expected)

    def test_converter_receives_no_credentials(self):
        process = self._process("""
            for line in sys.stdin:
                print(json.dumps({"job": "job-1", "status": "converted", "names": sorted(os.environ)}), flush=True)
        """)
        with patch.dict("os.environ", {"DATABASE_URL": "secret", "OPENAI_API_KEY": "secret"}):
            names = self._convert(process)["names"]
        self.assertFalse({"DATABASE_URL", "OPENAI_API_KEY"} & set(names))


class ChildTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.pdf = self.root / "a.pdf"
        self.pdf.write_bytes(make_pdf(""))
        (self.root / "staging").mkdir()
        self.job = {"job": "j", "pdf_path": str(self.pdf), "staging_dir": str(self.root / "staging"),
                    "raw_sha256": sha256(self.pdf.read_bytes()).hexdigest()}

    def test_source_hash_and_text_layer_are_checked_before_conversion(self):
        # A converter of None would raise if conversion were reached.
        reply = converter_child.handle_job({**self.job, "raw_sha256": "0" * 64}, None)
        self.assertEqual(reply["error_class"], "source_hash_mismatch")
        self.assertEqual(converter_child.handle_job(self.job, None)["error_class"], "no_text_layer")
        self.assertEqual(list((self.root / "staging").iterdir()), [])

    def test_unexpected_error_is_reported_and_staging_must_be_empty(self):
        self.pdf.write_bytes(make_pdf("words"))
        self.job["raw_sha256"] = sha256(self.pdf.read_bytes()).hexdigest()
        with patch("services.report_parsing.extract.convert_to_bundle", side_effect=RuntimeError("model")):
            reply = converter_child.handle_job(self.job, None)
        self.assertEqual((reply["error_class"], reply["message"]), ("converter_error", "RuntimeError: model"))
        (self.root / "staging/old").write_text("x")
        self.assertIn("empty", converter_child.handle_job(self.job, None)["message"])

    def test_serve_answers_one_line_per_job(self):
        replies = io.StringIO()
        converter_child.serve(io.StringIO('{"job": 1}\n\n{"job": 2}\n'), replies, None, lambda job, _c: job)
        self.assertEqual(replies.getvalue(), '{"job": 1}\n{"job": 2}\n')


if __name__ == "__main__":
    unittest.main()
