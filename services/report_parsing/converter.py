"""Parent side of the converter process. Never imports Docling."""

from __future__ import annotations

import json
import os
from pathlib import Path
import queue
import subprocess
import threading
from typing import Any

from .converter_child import PROTOCOL
from .recipe import APPROVED_CONFIGURATION_SHA256, LOCKFILE, PROJECT_ROOT


STARTUP_TIMEOUT_SECONDS = 180
BASE_TIMEOUT_SECONDS = 180
SECONDS_PER_PAGE = 10
# The converter needs no credentials, so it gets none.
PASSED_VARIABLES = ("PATH", "HOME", "TMPDIR", "LANG", "LC_ALL", "REPORT_PARSING_MODELS_DIR", "UV_CACHE_DIR")

COMMAND = (
    "uv", "run", "--offline", "--isolated", "--no-project", "--python", "3.12",
    "--with-requirements", LOCKFILE,
    "python", "-m", "services.report_parsing.converter_child",
)


class ConverterError(RuntimeError):
    def __init__(self, error_class: str, message: str) -> None:
        super().__init__(message)
        self.error_class = error_class


def job_timeout(page_count: int | None) -> int:
    return BASE_TIMEOUT_SECONDS + SECONDS_PER_PAGE * max(1, page_count or 1)


class ConverterProcess:
    """One long-lived converter. A crash or timeout ends it; the next job restarts it."""

    def __init__(self, command: tuple[str, ...] = COMMAND, startup_timeout: float = STARTUP_TIMEOUT_SECONDS):
        self.command = command
        self.startup_timeout = startup_timeout
        self._process: subprocess.Popen | None = None
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._reader: threading.Thread | None = None

    def __enter__(self) -> "ConverterProcess":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def _start(self) -> None:
        self._lines = lines = queue.Queue()
        environment = {name: os.environ[name] for name in PASSED_VARIABLES if name in os.environ}
        try:
            self._process = process = subprocess.Popen(
                self.command,
                cwd=PROJECT_ROOT,
                env=environment,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                start_new_session=True,
            )
        except OSError as error:
            raise ConverterError("converter_crash", f"could not start the converter: {error}") from error

        def pump() -> None:
            try:
                for line in process.stdout:
                    lines.put(line)
            finally:
                lines.put(None)

        self._reader = threading.Thread(target=pump, daemon=True)
        self._reader.start()
        ready = self._read(self.startup_timeout)
        if ready.get("status") == "refused":
            self.close()
            raise ConverterError("version_pin_mismatch", ready.get("message", "converter refused to start"))
        if (
            ready.get("status") != "ready"
            or ready.get("protocol") != PROTOCOL
            or ready.get("configuration_sha256") != APPROVED_CONFIGURATION_SHA256
        ):
            self.close()
            raise ConverterError("child_protocol", "unexpected converter greeting")

    def _read(self, timeout: float) -> dict[str, Any]:
        try:
            line = self._lines.get(timeout=timeout)
        except queue.Empty:
            self.close()
            raise ConverterError("timeout", f"converter gave no reply within {timeout:.0f} seconds") from None
        if line is None:
            self.close()
            raise ConverterError("converter_crash", "converter process ended unexpectedly")
        try:
            value = json.loads(line)
        except ValueError:
            value = None
        if not isinstance(value, dict):
            self.close()
            raise ConverterError("child_protocol", "converter reply was not a JSON object")
        return value

    def ensure_started(self) -> None:
        if self._process is None or self._process.poll() is not None:
            self.close()
            self._start()

    def convert(
        self, *, job: str, pdf_path: Path, raw_sha256: str, staging_dir: Path, timeout: float
    ) -> dict[str, Any]:
        self.ensure_started()
        request = {
            "job": job,
            "pdf_path": str(pdf_path),
            "raw_sha256": raw_sha256,
            "staging_dir": str(staging_dir),
        }
        try:
            self._process.stdin.write(json.dumps(request) + "\n")
            self._process.stdin.flush()
        except OSError as error:
            self.close()
            raise ConverterError("converter_crash", f"converter stopped accepting jobs: {error}") from error
        reply = self._read(timeout)
        if reply.get("job") != job or reply.get("status") not in {"converted", "error"}:
            self.close()
            raise ConverterError("child_protocol", "converter answered a different job")
        if reply["status"] == "error":
            raise ConverterError(reply.get("error_class", "converter_error"), reply.get("message", ""))
        return reply

    def close(self) -> None:
        process, self._process = self._process, None
        if process is None:
            return
        try:
            process.stdin.close()
        except OSError:
            pass
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            # start_new_session gives the converter its own group, so this
            # stops uv and the Python process it started, and nothing else.
            try:
                os.killpg(process.pid, 9)
            except ProcessLookupError:
                pass
            process.wait()
        self._reader.join(timeout=2)
        if not self._reader.is_alive():
            process.stdout.close()
