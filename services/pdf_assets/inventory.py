"""Read-only inventory and deterministic report-to-file proposal generation."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Iterable
import uuid

from .storage import PROJECT_ROOT, canonical_storage_key
from .validation import PDFValidation, VALIDATOR_VERSION, validate_pdf_path


CACHE_VERSION = 1


def _value(row: Any, name: str, default: Any = None) -> Any:
    if isinstance(row, dict):
        return row.get(name, default)
    return getattr(row, name, default)


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True, default=str)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True, default=str))
                stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _load_cache(cache_path: Path) -> dict:
    try:
        payload = json.loads(cache_path.read_text("utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {}
    if payload.get("cache_version") != CACHE_VERSION:
        return {}
    return payload.get("files", {})


def scan_pdf_candidates(
    *,
    project_root: str | Path = PROJECT_ROOT,
    storage_root: str | Path = "storage",
    cache_path: str | Path | None = None,
) -> list[dict]:
    root = Path(project_root).resolve()
    scan_root = Path(storage_root)
    scan_root = scan_root if scan_root.is_absolute() else root / scan_root
    cache_file = (
        Path(cache_path)
        if cache_path is not None
        else root / "storage/reconciliation/cache/file-fingerprints.json"
    )
    cache = _load_cache(cache_file)
    refreshed: dict[str, dict] = {}
    records: list[dict] = []

    if not scan_root.exists():
        return []
    paths = sorted(
        (path for path in scan_root.rglob("*") if path.is_file() and path.suffix.lower() == ".pdf"),
        key=lambda item: str(item).casefold(),
    )
    for path in paths:
        stat = path.stat()
        try:
            relative_path = path.resolve().relative_to(root).as_posix()
        except ValueError:
            relative_path = str(path.resolve())
        cached = cache.get(relative_path)
        if (
            cached
            and cached.get("size") == stat.st_size
            and cached.get("mtime_ns") == stat.st_mtime_ns
            and cached.get("validator_version") == VALIDATOR_VERSION
        ):
            validation = PDFValidation.from_dict(cached["validation"])
        else:
            validation = validate_pdf_path(path)
        refreshed[relative_path] = {
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "validator_version": VALIDATOR_VERSION,
            "validation": validation.to_dict(),
        }
        records.append({
            "path": relative_path,
            "absolute_path": str(path.resolve()),
            "folder": str(Path(relative_path).parent),
            **validation.to_dict(),
        })

    _atomic_json(cache_file, {
        "cache_version": CACHE_VERSION,
        "validator_version": VALIDATOR_VERSION,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "files": refreshed,
    })
    return records


def build_inventory(
    reports: Iterable[Any],
    files: list[dict],
    *,
    project_root: str | Path = PROJECT_ROOT,
) -> dict:
    root = Path(project_root).resolve()
    path_index = {str(Path(item["absolute_path"]).resolve()): item for item in files}
    raw_index: dict[str, list[dict]] = defaultdict(list)
    text_index: dict[str, list[dict]] = defaultdict(list)
    for item in files:
        if item["validation_status"] == "verified_pdf":
            raw_index[item["raw_sha256"]].append(item)
            if item.get("text_sha256"):
                text_index[item["text_sha256"]].append(item)

    report_rows: list[dict] = []
    file_report_matches: dict[str, set[int]] = defaultdict(set)
    for report in reports:
        report_id = int(_value(report, "id"))
        raw_sha256 = _value(report, "file_hash")
        text_sha256 = _value(report, "content_sha256")
        stored_path = (_value(report, "pdf_storage_path") or "").strip()
        active_asset_link = next(
            (
                link for link in (_value(report, "asset_links", []) or [])
                if bool(_value(link, "is_primary", False))
                and _value(link, "review_status") == "verified"
                and _value(link, "superseded_at") is None
            ),
            None,
        )
        linked_asset = _value(active_asset_link, "asset") if active_asset_link else None
        asset_storage_key = (_value(linked_asset, "storage_key", "") or "").strip()
        asset_path = root / asset_storage_key if asset_storage_key else None
        asset_file = (
            path_index.get(str(asset_path.resolve())) if asset_path is not None else None
        )
        asset_is_verified = bool(
            active_asset_link
            and linked_asset
            and _value(linked_asset, "validation_status") == "verified_pdf"
            and asset_file
            and asset_file["validation_status"] == "verified_pdf"
            and asset_file["raw_sha256"] == _value(linked_asset, "raw_sha256")
        )
        candidate_paths: list[Path] = []
        if stored_path:
            path = Path(stored_path)
            candidate_paths.append(path if path.is_absolute() else root / path)
        if text_sha256:
            candidate_paths.append(root / "storage/pdfs" / f"{text_sha256}.pdf")
        linked_file = next(
            (path_index.get(str(path.resolve())) for path in candidate_paths if str(path.resolve()) in path_index),
            None,
        )

        linked_status = "missing"
        if linked_file is not None:
            if linked_file["validation_status"] != "verified_pdf":
                linked_status = "invalid"
            elif raw_sha256 and linked_file["raw_sha256"] != raw_sha256:
                linked_status = "hash_mismatch"
            else:
                linked_status = "verified"

        raw_matches = raw_index.get(raw_sha256, []) if raw_sha256 else []
        text_matches = text_index.get(text_sha256, []) if text_sha256 else []
        for item in raw_matches + text_matches:
            file_report_matches[item["path"]].add(report_id)
        if asset_file is not None:
            file_report_matches[asset_file["path"]].add(report_id)

        match_basis = None
        match_candidates: list[dict] = []
        if raw_matches:
            match_basis = "raw_sha256"
            match_candidates = raw_matches
        elif len(text_matches) == 1:
            match_basis = "text_sha256"
            match_candidates = text_matches

        if asset_is_verified:
            status = "verified_asset"
            proposed_action = "none"
            selected = asset_file
            link_basis = _value(active_asset_link, "link_basis")
        elif active_asset_link is not None:
            status = "invalid_asset_link"
            proposed_action = "unresolved"
            selected = asset_file
            link_basis = _value(active_asset_link, "link_basis")
        elif linked_status == "verified":
            status = "verified_legacy"
            proposed_action = "register_and_link"
            selected = linked_file
            link_basis = "legacy_path"
        elif match_basis == "raw_sha256":
            status = "recoverable_raw"
            proposed_action = "copy_and_link"
            selected = match_candidates[0]
            link_basis = "raw_sha256"
        elif match_basis == "text_sha256":
            status = "review_text_match"
            proposed_action = "manual_review"
            selected = match_candidates[0]
            link_basis = "text_sha256"
        else:
            status = {
                "invalid": "invalid_linked",
                "hash_mismatch": "hash_mismatch",
                "missing": "missing",
            }[linked_status]
            proposed_action = "unresolved"
            selected = None
            link_basis = None

        report_rows.append({
            "report_id": report_id,
            "report_source_uid": str(_value(report, "source_uid", "")),
            "report_title": _value(report, "report_title", ""),
            "hidden": bool(_value(report, "hidden", False)),
            "lifecycle_status": _value(report, "lifecycle_status"),
            "source_url": _value(report, "original_report_source_url"),
            "legacy_pdf_storage_path": stored_path or None,
            "database_raw_sha256": raw_sha256,
            "database_text_sha256": text_sha256,
            "database_file_size": _value(report, "file_size_bytes"),
            "asset_uid": str(_value(linked_asset, "id", "")) if linked_asset else None,
            "asset_storage_key": asset_storage_key or None,
            "asset_raw_sha256": _value(linked_asset, "raw_sha256"),
            "status": status,
            "proposed_action": proposed_action,
            "link_basis": link_basis,
            "selected_path": selected["path"] if selected else None,
            "selected_raw_sha256": selected["raw_sha256"] if selected else None,
            "selected_text_sha256": selected.get("text_sha256") if selected else None,
            "selected_byte_size": selected["byte_size"] if selected else None,
            "selected_page_count": selected.get("page_count") if selected else None,
            "candidate_paths": sorted({item["path"] for item in match_candidates}),
            "canonical_storage_key": (
                canonical_storage_key(selected["raw_sha256"]) if selected else None
            ),
        })

    raw_counts = Counter(item["raw_sha256"] for item in files)
    file_rows: list[dict] = []
    for item in files:
        matches = sorted(file_report_matches.get(item["path"], set()))
        if item["validation_status"] != "verified_pdf":
            status = "invalid"
        elif not matches:
            status = "unlinked_valid"
        elif raw_counts[item["raw_sha256"]] > 1:
            status = "matched_duplicate_copy"
        else:
            status = "matched"
        file_rows.append({
            **{key: value for key, value in item.items() if key != "absolute_path"},
            "matched_report_ids": matches,
            "inventory_status": status,
        })

    report_counts = Counter(row["status"] for row in report_rows)
    file_counts = Counter(row["inventory_status"] for row in file_rows)
    summary = {
        "report_count": len(report_rows),
        "file_count": len(file_rows),
        "report_status_counts": dict(sorted(report_counts.items())),
        "file_status_counts": dict(sorted(file_counts.items())),
        "unique_raw_files": len(raw_counts),
        "duplicate_file_copies": sum(count - 1 for count in raw_counts.values()),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "validator_version": VALIDATOR_VERSION,
    }
    return {"summary": summary, "reports": report_rows, "files": file_rows}


def create_inventory_run(
    reports: Iterable[Any],
    *,
    mode: str,
    project_root: str | Path = PROJECT_ROOT,
    storage_root: str | Path = "storage",
    run_uid: str | None = None,
) -> dict:
    root = Path(project_root).resolve()
    run_uid = run_uid or str(uuid.uuid4())
    run_dir = root / "storage/reconciliation/runs" / run_uid
    if run_dir.exists():
        raise FileExistsError(f"reconciliation run already exists and is immutable: {run_dir}")
    files = scan_pdf_candidates(
        project_root=root,
        storage_root=storage_root,
    )
    inventory = build_inventory(reports, files, project_root=root)
    inventory["summary"].update({"run_uid": run_uid, "mode": mode})

    inventory_path = run_dir / "inventory.jsonl"
    proposals_path = run_dir / "proposals.jsonl"
    files_path = run_dir / "files.jsonl"
    summary_path = run_dir / "summary.json"
    _write_jsonl(inventory_path, inventory["reports"])
    _write_jsonl(files_path, inventory["files"])
    proposals = [
        row for row in inventory["reports"]
        if row["proposed_action"] in {"register_and_link", "copy_and_link", "manual_review"}
    ]
    _write_jsonl(proposals_path, proposals)
    proposal_digest = hashlib.sha256(proposals_path.read_bytes()).hexdigest()
    inventory["summary"].update({
        "run_directory": str(run_dir.relative_to(root)),
        "inventory_path": str(inventory_path.relative_to(root)),
        "files_path": str(files_path.relative_to(root)),
        "proposals_path": str(proposals_path.relative_to(root)),
        "proposals_sha256": proposal_digest,
        "proposal_count": len(proposals),
        "auto_apply_proposal_count": sum(
            row["proposed_action"] in {"register_and_link", "copy_and_link"}
            for row in proposals
        ),
        "manual_review_proposal_count": sum(
            row["proposed_action"] == "manual_review" for row in proposals
        ),
    })
    _atomic_json(summary_path, inventory["summary"])
    return inventory


def load_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]
