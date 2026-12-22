"""Propose, apply, and check source anchors. Entity text is never changed."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from typing import Any
import uuid

from sqlalchemy import text

from .anchors import ANCHOR_RECIPE, ReportMatcher
from .bundle import verify_bundle
from .files import _write_jsonl, atomic_write_json
from .jobs import RUNS_ROOT, ProposalError


PROPOSAL_NAME = "source-anchors.jsonl"
MANIFEST_NAME = "source-anchors-manifest.json"
EXCERPT_LENGTH = 300
ENTITIES = {
    "finding": ("findings", "finding_text"),
    "recommendation": ("recommendations", "recommendation_text"),
    "objective": ("objectives", "objective_text"),
}
ENTITY_SQL = " UNION ALL ".join(
    f"SELECT '{kind}' AS entity_type, source_uid::text AS entity_id, report_id, {column} AS entity_text FROM {table}"
    for kind, (table, column) in ENTITIES.items()
)


def _text_hash(value: str) -> str:
    return sha256(value.encode("utf-8")).hexdigest()


def _entities(session: Any, report_id: int | None = None) -> list[dict[str, Any]]:
    """Stored entities with the current completed parse of their report, if any."""

    where = "WHERE e.report_id = :report_id" if report_id is not None else ""
    rows = session.execute(
        text(
            f"""
            SELECT e.*, v.asset_id::text AS asset_uid, v.parse_id::text AS parse_uid,
                   v.raw_sha256, v.bundle_storage_key, v.manifest_sha256, v.parse_status
            FROM ({ENTITY_SQL}) e
            JOIN report_parse_inventory_v v ON v.report_id = e.report_id
            {where}
            ORDER BY e.report_id, e.entity_type, e.entity_id
            """
        ),
        {"report_id": report_id} if report_id is not None else {},
    ).mappings()
    values = [dict(row) for row in rows]
    session.rollback()
    return values


def _reference(passage: dict[str, Any]) -> dict[str, Any]:
    """Location only. Source text stays in the local bundle."""

    return {name: passage[name] for name in ("block_ref", "page", "page_end", "table_id", "score")}


def propose_anchors(session: Any, *, root: Path, report_id: int | None = None) -> dict[str, Any]:
    """Match entities and write a reviewable proposal. Makes no database change."""

    entities = _entities(session, report_id)
    parsed: dict[str, list[dict[str, Any]]] = defaultdict(list)
    without_parse = 0
    for entity in entities:
        if entity["parse_status"] == "completed":
            parsed[entity["parse_uid"]].append(entity)
        else:
            without_parse += 1
    if not parsed:
        raise ProposalError("no stored entity has a completed parse")

    rows = []
    for parse_uid, group in parsed.items():
        path = root / group[0]["bundle_storage_key"]
        problems = verify_bundle(
            path,
            manifest_sha256=group[0]["manifest_sha256"],
            identity={"parse_uid": parse_uid, "asset_uid": group[0]["asset_uid"]},
        )
        if problems:
            raise ProposalError(f"parse {parse_uid} failed verification: {problems[0]}")
        lines = (path / "blocks.jsonl").read_text("utf-8").split("\n")
        matcher = ReportMatcher(json.loads(line) for line in lines if line)
        for entity in group:
            match = matcher.match(entity["entity_text"], entity["entity_type"])
            anchored = match["status"] != "unanchored"
            passages = match["passages"]
            best = passages[0] if anchored else {}
            quantities = match["quantities"]
            rows.append(
                {
                    "entity_type": entity["entity_type"],
                    "entity_id": entity["entity_id"],
                    "report_id": entity["report_id"],
                    "entity_text": entity["entity_text"],
                    "entity_text_sha256": _text_hash(entity["entity_text"]),
                    "asset_uid": entity["asset_uid"],
                    "parse_uid": parse_uid,
                    "source_raw_sha256": entity["raw_sha256"],
                    "status": match["status"],
                    "score": match["score"],
                    "block_ref": best.get("block_ref"),
                    "page": best.get("page"),
                    "page_end": best.get("page_end"),
                    "bbox": best.get("bbox"),
                    "excerpt": " ".join(best["text"].split())[:EXCERPT_LENGTH] if anchored else None,
                    "supporting": [_reference(p) for p in passages[1:]] if anchored else [],
                    # What an unanchored entity came closest to is still worth keeping.
                    "candidates": [
                        _reference(p) for p in (match["candidates"] if anchored else passages[:3])
                    ],
                    "quantities": quantities,
                    "numbers_supported": all(q["found"] == "cited" for q in quantities) if quantities else None,
                }
            )

    run_uid = str(uuid.uuid4())
    run_dir = root / RUNS_ROOT / run_uid
    run_dir.mkdir(parents=True)
    _write_jsonl(run_dir / PROPOSAL_NAME, rows)
    summary = summarize(rows, without_parse)
    atomic_write_json(
        run_dir / MANIFEST_NAME,
        {
            "run_uid": run_uid,
            "anchor_recipe": ANCHOR_RECIPE,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "proposal_sha256": sha256((run_dir / PROPOSAL_NAME).read_bytes()).hexdigest(),
            "summary": summary,
        },
    )
    return {"run_uid": run_uid, "proposal": f"{RUNS_ROOT}/{run_uid}/{PROPOSAL_NAME}", **summary}


def summarize(rows: list[dict[str, Any]], without_parse: int) -> dict[str, Any]:
    by_report: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_report[row["report_id"]].append(row)
    weak = {
        report: round(sum(row["status"] == "strong" for row in group) / len(group), 2)
        for report, group in by_report.items()
    }
    return {
        "entities": len(rows),
        "without_parse": without_parse,
        "status": dict(Counter(row["status"] for row in rows)),
        "by_type": {
            kind: dict(Counter(row["status"] for row in rows if row["entity_type"] == kind)) for kind in ENTITIES
        },
        "numbers": dict(Counter(q["found"] for row in rows for q in row["quantities"])),
        "numbers_not_in_source": [
            {
                "report_id": row["report_id"], "entity_type": row["entity_type"], "entity_id": row["entity_id"],
                "numbers": [q["text"] for q in row["quantities"] if q["found"] == "not_found"],
            }
            for row in rows
            if any(q["found"] == "not_found" for q in row["quantities"])
        ],
        "weakest_reports": [
            {"report_id": report, "strong_share": share, "entities": len(by_report[report])}
            for report, share in sorted(weak.items(), key=lambda item: (item[1], item[0]))
            if share < 0.6
        ],
    }


COLUMNS = (
    "report_pk", "page", "anchor_text", "match_confidence", "match_method", "asset_id", "parse_id", "block_ref",
    "page_end", "bbox", "anchor_status", "supporting", "candidates", "quantities", "numbers_supported",
    "entity_text_sha256", "anchor_recipe", "anchor_run_uid",
)


def _parameters(row: dict[str, Any], run_uid: str) -> dict[str, Any]:
    return {
        "entity_type": row["entity_type"],
        "entity_id": row["entity_id"],
        "report_pk": row["report_id"],
        "page": row["page"],
        "anchor_text": row["excerpt"],
        "match_confidence": row["score"],
        "match_method": "lexical",
        "asset_id": row["asset_uid"],
        "parse_id": row["parse_uid"],
        "block_ref": row["block_ref"],
        "page_end": row["page_end"],
        "bbox": row["bbox"],
        "anchor_status": row["status"],
        "supporting": row["supporting"],
        "candidates": row["candidates"],
        "quantities": row["quantities"],
        "numbers_supported": row["numbers_supported"],
        "entity_text_sha256": row["entity_text_sha256"],
        "anchor_recipe": ANCHOR_RECIPE,
        "anchor_run_uid": run_uid,
    }


def apply_anchors(session: Any, run_uid: str, *, root: Path) -> dict[str, Any]:
    """Write a reviewed proposal in one transaction. Rerunning changes nothing."""

    run_uid = str(uuid.UUID(str(run_uid)))
    run_dir = root / RUNS_ROOT / run_uid
    try:
        raw = (run_dir / PROPOSAL_NAME).read_bytes()
        manifest = json.loads((run_dir / MANIFEST_NAME).read_text("utf-8"))
    except OSError as error:
        raise ProposalError(f"no anchor proposal for run {run_uid}") from error
    if manifest.get("proposal_sha256") != sha256(raw).hexdigest() or manifest.get("run_uid") != run_uid:
        raise ProposalError("the proposal changed after it was written")
    if manifest.get("anchor_recipe") != ANCHOR_RECIPE:
        raise ProposalError("the proposal was made with a different matching recipe")
    rows = [json.loads(line) for line in raw.decode("utf-8").split("\n") if line]
    current = {
        (e["entity_type"], e["entity_id"]): (e["parse_uid"], _text_hash(e["entity_text"]), e["report_id"])
        for e in _entities(session)
    }
    stale = [
        row for row in rows
        if current.get((row["entity_type"], row["entity_id"]))
        != (row["parse_uid"], row["entity_text_sha256"], row["report_id"])
    ]
    if stale:
        raise ProposalError(f"{len(stale)} entities or parses changed after the dry run; run it again")

    # One statement for all rows: a round trip per row takes minutes on a remote database.
    names = ("entity_type", "entity_id", *COLUMNS)
    statement = text(
        f"""
        INSERT INTO entity_anchors ({', '.join(names)}, anchored_at)
        SELECT {', '.join(names)}, NOW()
        FROM jsonb_populate_recordset(NULL::entity_anchors, CAST(:rows AS JSONB))
        ON CONFLICT (entity_type, entity_id) DO UPDATE
        SET {', '.join(f'{name} = EXCLUDED.{name}' for name in COLUMNS)}, anchored_at = NOW()
        WHERE entity_anchors.anchor_run_uid IS DISTINCT FROM EXCLUDED.anchor_run_uid
        """
    )
    try:
        before = session.execute(
            text("SELECT COUNT(*) FROM entity_anchors WHERE anchor_run_uid = :run"), {"run": uuid.UUID(run_uid)}
        ).scalar_one()
        session.execute(statement, {"rows": json.dumps([_parameters(row, run_uid) for row in rows])})
        after = session.execute(
            text("SELECT COUNT(*) FROM entity_anchors WHERE anchor_run_uid = :run"), {"run": uuid.UUID(run_uid)}
        ).scalar_one()
        if after != len(rows):
            raise ProposalError(f"expected {len(rows)} anchors, found {after}")
        session.commit()
    except Exception:
        session.rollback()
        raise
    return {"run_uid": run_uid, "written": after - before, "unchanged": before}


def anchor_problems(session: Any, root: Path) -> dict[str, list[str]]:
    """Anchors whose entity, text, parse, or block no longer matches."""

    current = {(e["entity_type"], e["entity_id"]): e for e in _entities(session)}
    rows = [
        dict(row)
        for row in session.execute(
            text(
                "SELECT entity_type, entity_id, parse_id::text AS parse_uid, block_ref, supporting, "
                "entity_text_sha256 FROM entity_anchors WHERE anchor_status IS NOT NULL"
            )
        ).mappings()
    ]
    session.rollback()
    problems: dict[str, list[str]] = defaultdict(list)
    blocks: dict[str, set[str]] = {}
    for row in rows:
        name = f"{row['entity_type']}:{row['entity_id']}"
        entity = current.get((row["entity_type"], row["entity_id"]))
        if entity is None:
            problems["entity_missing"].append(name)
            continue
        if _text_hash(entity["entity_text"]) != row["entity_text_sha256"]:
            problems["entity_text_changed"].append(name)
        if entity["parse_uid"] != row["parse_uid"]:
            problems["parse_not_current"].append(name)
            continue
        if row["parse_uid"] not in blocks:
            path = root / entity["bundle_storage_key"] / "blocks.jsonl"
            blocks[row["parse_uid"]] = (
                {json.loads(line)["block_ref"] for line in path.read_text("utf-8").split("\n") if line}
                if path.is_file() else set()
            )
        references = [row["block_ref"], *(item["block_ref"] for item in row["supporting"] or [])]
        if any(ref is not None and ref not in blocks[row["parse_uid"]] for ref in references):
            problems["block_missing"].append(name)
    return dict(problems)
