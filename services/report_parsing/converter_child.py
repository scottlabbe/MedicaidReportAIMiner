"""Converter process: verified PDF in, staged bundle members out.

Started by ``converter.ConverterProcess`` inside the locked Docling environment.
It has no database, ledger, or network access. Jobs and replies are one JSON
object per line on stdin and stdout; everything else goes to stderr.
"""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import sys
from typing import Any, TextIO


PROTOCOL = "report-parse-converter-v1"


def handle_job(job: dict[str, Any], converter: Any) -> dict[str, Any]:
    from .extract import convert_to_bundle
    from .files import _sha256_path
    from .text_layer import NoTextLayerError

    pdf_path = Path(job["pdf_path"])
    staging = Path(job["staging_dir"])
    if not staging.is_dir() or any(staging.iterdir()):
        return _error(job, "converter_error", "staging directory must exist and be empty")
    if _sha256_path(pdf_path) != job["raw_sha256"]:
        return _error(job, "source_hash_mismatch", "source PDF does not match its raw SHA-256")
    try:
        result = convert_to_bundle(converter, pdf_path, staging)
    except NoTextLayerError as error:
        return _error(job, "no_text_layer", str(error))
    except Exception as error:
        return _error(job, "converter_error", f"{type(error).__name__}: {error}")
    finally:
        gc.collect()
    return {"job": job["job"], "status": "converted", **result}


def _error(job: dict[str, Any], error_class: str, message: str) -> dict[str, Any]:
    return {
        "job": job.get("job"),
        "status": "error",
        "error_class": error_class,
        "message": message[:2000],
    }


def serve(jobs: TextIO, replies: TextIO, converter: Any, handler=handle_job) -> None:
    for line in jobs:
        if line.strip():
            print(json.dumps(handler(json.loads(line), converter), ensure_ascii=False), file=replies, flush=True)


def main() -> int:
    # Libraries may print. Keep the protocol on a private copy of stdout.
    replies = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    from .extract import _build_converter
    from .recipe import (
        PRODUCTION_RECIPE,
        RecipePinError,
        check_environment,
        check_models,
        configuration_sha256,
    )

    try:
        check_environment()
        configuration = configuration_sha256()
        converter = _build_converter(PRODUCTION_RECIPE, check_models())
    except RecipePinError as error:
        ready = {"status": "refused", "error_class": "version_pin_mismatch", "message": str(error)}
        print(json.dumps(ready), file=replies, flush=True)
        return 1
    print(
        json.dumps({"status": "ready", "protocol": PROTOCOL, "configuration_sha256": configuration}),
        file=replies,
        flush=True,
    )
    serve(sys.stdin, replies, converter)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
