from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path

import fitz


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CANDIDATE_DIR = Path(__file__).resolve().parent
INVENTORY_PATH = PROJECT_ROOT / "exports" / "non_hidden_pdf_inventory_2026-09-08.csv"
TOP_LEVEL_NAMES = {
    "21-025.pdf",
    "22-021.pdf",
    "22-036.pdf",
    "25-Medicaid-LTC-Eligibility-Perf-Full.pdf",
    "ohio-medicaid-managed-care-medical-loss-ratio-audit-report-final.pdf",
}


def normalize(value: str) -> str:
    value = value.casefold().removesuffix(".pdf")
    return re.sub(r"[^a-z0-9]+", "", value)


def extract_content_hash(raw_bytes: bytes) -> tuple[str | None, int | None, str]:
    try:
        document = fitz.open(stream=io.BytesIO(raw_bytes), filetype="pdf")
        text = "".join(page.get_text() for page in document)
        page_count = len(document)
        document.close()
        return hashlib.sha256(text.encode("utf-8")).hexdigest(), page_count, text[:4000]
    except Exception as exc:
        return None, None, f"PDF_READ_ERROR: {exc}"


with INVENTORY_PATH.open(encoding="utf-8", newline="") as stream:
    inventory = list(csv.DictReader(stream))

missing = [row for row in inventory if row["pdf_status"] == "missing"]
by_raw_hash = {row["database_file_hash_sha256"]: row for row in inventory if row["database_file_hash_sha256"]}
by_content_hash = {row["database_content_sha256"]: row for row in inventory if row["database_content_sha256"]}
by_normalized_original = {}
for row in inventory:
    by_normalized_original.setdefault(normalize(row["original_filename"]), []).append(row)

results = []
for candidate_path in sorted(CANDIDATE_DIR.glob("*.pdf"), key=lambda item: item.name.casefold()):
    raw_bytes = candidate_path.read_bytes()
    raw_hash = hashlib.sha256(raw_bytes).hexdigest()
    content_hash, page_count, text_preview = extract_content_hash(raw_bytes)
    raw_match = by_raw_hash.get(raw_hash)
    content_match = by_content_hash.get(content_hash or "")
    filename_matches = by_normalized_original.get(normalize(candidate_path.name), [])

    fuzzy_candidates = []
    for row in missing:
        filename_score = SequenceMatcher(
            None,
            normalize(candidate_path.name),
            normalize(row["original_filename"]),
        ).ratio()
        title_score = SequenceMatcher(
            None,
            normalize(candidate_path.name),
            normalize(row["report_title"]),
        ).ratio()
        fuzzy_candidates.append((max(filename_score, title_score), row))
    fuzzy_candidates.sort(key=lambda item: item[0], reverse=True)
    best_score, best_row = fuzzy_candidates[0]

    source_folder = (
        "/Users/scottlabbe/Documents/medicaid reports"
        if candidate_path.name in TOP_LEVEL_NAMES
        else "/Users/scottlabbe/Documents/medicaid reports/7-19-26"
    )
    results.append(
        {
            "filename": candidate_path.name,
            "source_path": str(Path(source_folder) / candidate_path.name),
            "size_bytes": len(raw_bytes),
            "pages": page_count,
            "raw_hash_match": {
                "report_id": raw_match["report_id"],
                "status": raw_match["pdf_status"],
                "title": raw_match["report_title"],
            } if raw_match else None,
            "content_hash_match": {
                "report_id": content_match["report_id"],
                "status": content_match["pdf_status"],
                "title": content_match["report_title"],
            } if content_match else None,
            "exact_filename_matches": [
                {
                    "report_id": row["report_id"],
                    "status": row["pdf_status"],
                    "title": row["report_title"],
                }
                for row in filename_matches
            ],
            "best_missing_name_score": round(best_score, 4),
            "best_missing_name_match": {
                "report_id": best_row["report_id"],
                "original_filename": best_row["original_filename"],
                "title": best_row["report_title"],
            },
            "text_preview": text_preview.replace("\x00", " ")[:500],
        }
    )

summary = {
    "candidate_count": len(results),
    "raw_hash_matches_missing": sum(
        bool(item["raw_hash_match"] and item["raw_hash_match"]["status"] == "missing")
        for item in results
    ),
    "content_hash_matches_missing": sum(
        bool(item["content_hash_match"] and item["content_hash_match"]["status"] == "missing")
        for item in results
    ),
    "exact_filename_matches_missing": sum(
        any(match["status"] == "missing" for match in item["exact_filename_matches"])
        for item in results
    ),
    "results": results,
}
if "--compact" in sys.argv:
    compact = {
        "candidate_count": len(results),
        "verified_missing_matches": [
            item for item in results
            if (
                item["raw_hash_match"]
                and item["raw_hash_match"]["status"] == "missing"
            ) or (
                item["content_hash_match"]
                and item["content_hash_match"]["status"] == "missing"
            )
        ],
        "filename_only_candidates": [
            item for item in results
            if not item["raw_hash_match"]
            and not item["content_hash_match"]
            and item["best_missing_name_score"] >= 0.8
        ],
        "matched_present_count": sum(
            bool(
                (item["raw_hash_match"] and item["raw_hash_match"]["status"] == "present")
                or (item["content_hash_match"] and item["content_hash_match"]["status"] == "present")
            )
            for item in results
        ),
        "unmatched_count": sum(
            not item["raw_hash_match"] and not item["content_hash_match"]
            for item in results
        ),
    }
    for item in compact["verified_missing_matches"] + compact["filename_only_candidates"]:
        item.pop("text_preview", None)
    print(json.dumps(compact, ensure_ascii=False, indent=2))
else:
    print(json.dumps(summary, ensure_ascii=False, indent=2))
