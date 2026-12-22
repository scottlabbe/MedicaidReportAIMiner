"""Parse work items: reviewed enqueue, single-worker claims, and leases.

Every function takes a SQLAlchemy session and ends its own short transaction.
Nothing here depends on session-level state, so it works through a pooled
connection, and no transaction stays open while a PDF is converted.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import getpass
from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Iterable
import uuid

from sqlalchemy import bindparam, text

from .converter import job_timeout
from .files import atomic_write_json
from .recipe import PRODUCTION_RECIPE, RECIPE_VERSION, configuration_sha256


RUNS_ROOT = "storage/reconciliation/runs"
PROPOSAL_NAME = "parse-proposal.json"
MANIFEST_NAME = "parse-manifest.json"
PROPOSAL_SCHEMA = "report-parse-proposal-v1"
MAX_ATTEMPTS = 3
CLAIM_LOCK_KEY = 0x5250_4152_5345  # "RPARSE"
LEASE_MARGIN_SECONDS = 600
PERMANENT_ERRORS = frozenset(
    {
        "no_text_layer",
        "source_hash_mismatch",
        "asset_not_verified",
        "orphan_bundle",
        "version_pin_mismatch",
    }
)


class ProposalError(ValueError):
    """The reviewed proposal is missing, altered, or out of date."""


class WorkerBusy(RuntimeError):
    """Another worker holds an unexpired lease."""


class LeaseLost(RuntimeError):
    """This worker no longer owns the parse it was working on."""


@dataclass(frozen=True)
class Claim:
    parse_uid: str
    asset_uid: str
    source_raw_sha256: str
    page_count: int
    attempt: int
    worker: str


TARGET_SQL = """
    SELECT a.id::text AS asset_uid, a.raw_sha256, a.page_count, a.byte_size,
           a.validation_status, p.id::text AS parse_uid, p.status AS parse_status,
           array_agg(DISTINCT r.id) AS report_ids
    FROM document_assets a
    JOIN report_asset_links l
      ON l.asset_id = a.id AND l.is_primary AND l.superseded_at IS NULL
     AND l.review_status = 'verified'
    JOIN reports r ON r.id = l.report_id
    LEFT JOIN asset_parses p
      ON p.asset_id = a.id AND p.recipe_version = :recipe_version
    WHERE a.validation_status = 'verified_pdf' {filter}
    GROUP BY a.id, p.id
    ORDER BY a.id
"""


def _targets(
    session: Any, *, asset_uids: Iterable[str] | None = None, report_id: int | None = None
) -> list[dict[str, Any]]:
    params: dict[str, Any] = {"recipe_version": RECIPE_VERSION}
    if report_id is not None:
        # The filter picks the asset; every report sharing it is still listed.
        statement = text(
            TARGET_SQL.format(
                filter="""AND a.id IN (
                    SELECT asset_id FROM report_asset_links
                    WHERE report_id = :report_id AND is_primary AND superseded_at IS NULL
                      AND review_status = 'verified')"""
            )
        )
        params["report_id"] = report_id
    elif asset_uids is not None:
        statement = text(TARGET_SQL.format(filter="AND a.id IN :asset_uids")).bindparams(
            bindparam("asset_uids", expanding=True)
        )
        params["asset_uids"] = [uuid.UUID(str(value)) for value in asset_uids]
    else:
        statement = text(TARGET_SQL.format(filter=""))
    return [dict(row) for row in session.execute(statement, params).mappings()]


def _action(target: dict[str, Any]) -> str:
    if target["parse_status"] is None:
        return "enqueue"
    return "retry" if target["parse_status"] == "failed" else "skip"


def propose(
    session: Any,
    *,
    root: Path,
    asset_uid: str | None = None,
    report_id: int | None = None,
    all_assets: bool = False,
    actor: str | None = None,
) -> dict[str, Any]:
    """Write a reviewable enqueue proposal. Makes no database change."""

    if sum((asset_uid is not None, report_id is not None, all_assets)) != 1:
        raise ProposalError("choose exactly one of asset UID, report ID, or all assets")
    targets = _targets(
        session, asset_uids=[asset_uid] if asset_uid is not None else None, report_id=report_id
    )
    session.rollback()
    if not targets:
        raise ProposalError("no verified asset with an active verified primary link matches")
    run_uid = str(uuid.uuid4())
    items = [
        {
            "asset_uid": target["asset_uid"],
            "raw_sha256": target["raw_sha256"],
            "page_count": target["page_count"],
            "report_ids": sorted(target["report_ids"]),
            "current_status": target["parse_status"],
            "action": _action(target),
        }
        for target in targets
    ]
    proposal = {
        "schema_version": PROPOSAL_SCHEMA,
        "run_uid": run_uid,
        "recipe_name": PRODUCTION_RECIPE.name,
        "recipe_version": RECIPE_VERSION,
        "configuration_sha256": configuration_sha256(),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "created_by": actor or getpass.getuser(),
        "items": items,
    }
    run_dir = root / RUNS_ROOT / run_uid
    atomic_write_json(run_dir / PROPOSAL_NAME, proposal)
    digest = sha256((run_dir / PROPOSAL_NAME).read_bytes()).hexdigest()
    atomic_write_json(
        run_dir / MANIFEST_NAME, {"run_uid": run_uid, "proposal_sha256": digest}
    )
    return {
        "run_uid": run_uid,
        "proposal": f"{RUNS_ROOT}/{run_uid}/{PROPOSAL_NAME}",
        "proposal_sha256": digest,
        "actions": {
            name: sum(item["action"] == name for item in items)
            for name in ("enqueue", "retry", "skip")
        },
        "pages": sum(item["page_count"] or 0 for item in items if item["action"] != "skip"),
        "items": items if len(items) <= 10 else items[:10],
        "items_listed": min(len(items), 10),
        "items_total": len(items),
    }


def _load_proposal(root: Path, run_uid: str) -> dict[str, Any]:
    run_uid = str(uuid.UUID(str(run_uid)))
    run_dir = root / RUNS_ROOT / run_uid
    try:
        raw = (run_dir / PROPOSAL_NAME).read_bytes()
        manifest = json.loads((run_dir / MANIFEST_NAME).read_text("utf-8"))
    except OSError as error:
        raise ProposalError(f"no parse proposal for run {run_uid}") from error
    if manifest.get("proposal_sha256") != sha256(raw).hexdigest():
        raise ProposalError("the proposal changed after it was written")
    proposal = json.loads(raw)
    expected = {
        "schema_version": PROPOSAL_SCHEMA,
        "run_uid": run_uid,
        "recipe_name": PRODUCTION_RECIPE.name,
        "recipe_version": RECIPE_VERSION,
        "configuration_sha256": configuration_sha256(),
    }
    for key, value in expected.items():
        if proposal.get(key) != value:
            raise ProposalError(f"proposal {key} does not match the current recipe or run")
    return proposal


def apply_proposal(
    session: Any, run_uid: str, *, root: Path, actor: str | None = None
) -> dict[str, Any]:
    """Create the reviewed work items. All succeed or none do; reruns are no-ops."""

    proposal = _load_proposal(root, run_uid)
    actor = actor or getpass.getuser()
    counts = {"enqueued": 0, "retried": 0, "unchanged": 0}
    try:
        current = {
            row["asset_uid"]: row
            for row in _targets(session, asset_uids=[item["asset_uid"] for item in proposal["items"]])
        }
        for item in proposal["items"]:
            target = current.get(item["asset_uid"])
            if (
                target is None
                or target["raw_sha256"] != item["raw_sha256"]
                or sorted(target["report_ids"]) != item["report_ids"]
            ):
                raise ProposalError(
                    f"asset {item['asset_uid']} or its links changed after the dry run; run it again"
                )
            if item["action"] == "enqueue":
                changed = session.execute(
                    text(
                        """
                        INSERT INTO asset_parses
                            (id, asset_id, source_raw_sha256, recipe_name, recipe_version,
                             configuration_sha256, request_run_uid, requested_by, max_attempts)
                        VALUES (:id, :asset_id, :raw, :recipe_name, :recipe_version,
                                :configuration, :run_uid, :actor, :max_attempts)
                        ON CONFLICT DO NOTHING
                        """
                    ),
                    {
                        "id": uuid.uuid4(),
                        "asset_id": uuid.UUID(item["asset_uid"]),
                        "raw": item["raw_sha256"],
                        "recipe_name": proposal["recipe_name"],
                        "recipe_version": proposal["recipe_version"],
                        "configuration": proposal["configuration_sha256"],
                        "run_uid": uuid.UUID(proposal["run_uid"]),
                        "actor": actor,
                        "max_attempts": MAX_ATTEMPTS,
                    },
                ).rowcount
                counts["enqueued" if changed else "unchanged"] += 1
            elif item["action"] == "retry":
                # A run can reset a failed parse once; reapplying it cannot.
                changed = session.execute(
                    text(
                        """
                        UPDATE asset_parses
                        SET status = 'pending', attempt_count = 0, error_class = NULL,
                            error_message = NULL, request_run_uid = :run_uid,
                            requested_by = :actor, requested_at = NOW()
                        WHERE asset_id = :asset_id AND recipe_version = :recipe_version
                          AND status = 'failed' AND request_run_uid IS DISTINCT FROM :run_uid
                        """
                    ),
                    {
                        "run_uid": uuid.UUID(proposal["run_uid"]),
                        "actor": actor,
                        "asset_id": uuid.UUID(item["asset_uid"]),
                        "recipe_version": proposal["recipe_version"],
                    },
                ).rowcount
                counts["retried" if changed else "unchanged"] += 1
            else:
                counts["unchanged"] += 1
        session.commit()
    except Exception:
        session.rollback()
        raise
    return {"run_uid": proposal["run_uid"], **counts}


def _lock_queue(session: Any) -> None:
    session.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": CLAIM_LOCK_KEY})


def recover_expired(session: Any) -> int:
    """Release parses whose worker stopped. The lost attempt still counts."""

    _lock_queue(session)
    count = session.execute(
        text(
            """
            UPDATE asset_parses
            SET status = CASE WHEN attempt_count >= max_attempts THEN 'failed' ELSE 'pending' END,
                locked_by = NULL, lease_expires_at = NULL,
                error_class = 'lease_expired',
                error_message = 'the worker stopped before finishing this attempt'
            WHERE status = 'running' AND lease_expires_at <= NOW()
            """
        )
    ).rowcount
    session.commit()
    return count


def running_parse_uids(session: Any) -> set[str]:
    rows = session.execute(text("SELECT id::text FROM asset_parses WHERE status = 'running'"))
    values = {row[0] for row in rows}
    session.rollback()
    return values


def has_pending(session: Any) -> bool:
    found = session.execute(
        text("SELECT 1 FROM asset_parses WHERE status = 'pending' AND recipe_version = :v LIMIT 1"),
        {"v": RECIPE_VERSION},
    ).first()
    session.rollback()
    return found is not None


def claim_next(session: Any, worker: str) -> Claim | None:
    """Claim the oldest pending parse, or return ``None`` when the queue is empty."""

    recover_expired(session)
    try:
        _lock_queue(session)
        if session.execute(
            text("SELECT 1 FROM asset_parses WHERE status = 'running' LIMIT 1")
        ).first():
            raise WorkerBusy("another worker is parsing; only one may run at a time")
        row = session.execute(
            text(
                """
                SELECT p.id, p.asset_id::text AS asset_uid, p.source_raw_sha256,
                       COALESCE(a.page_count, 1) AS page_count
                FROM asset_parses p JOIN document_assets a ON a.id = p.asset_id
                WHERE p.status = 'pending' AND p.recipe_version = :recipe_version
                ORDER BY p.requested_at, p.id
                LIMIT 1
                FOR UPDATE OF p SKIP LOCKED
                """
            ),
            {"recipe_version": RECIPE_VERSION},
        ).mappings().first()
        if row is None:
            session.rollback()
            return None
        attempt = session.execute(
            text(
                """
                UPDATE asset_parses
                SET status = 'running', locked_by = :worker, attempt_count = attempt_count + 1,
                    lease_expires_at = NOW() + make_interval(secs => :lease),
                    started_at = NOW(), error_class = NULL, error_message = NULL
                WHERE id = :id
                RETURNING attempt_count
                """
            ),
            {
                "worker": worker,
                "lease": job_timeout(row["page_count"]) + LEASE_MARGIN_SECONDS,
                "id": row["id"],
            },
        ).scalar_one()
        session.commit()
    except Exception:
        session.rollback()
        raise
    return Claim(
        parse_uid=str(row["id"]),
        asset_uid=row["asset_uid"],
        source_raw_sha256=row["source_raw_sha256"],
        page_count=row["page_count"],
        attempt=attempt,
        worker=worker,
    )


OWNED = "id = :id AND status = 'running' AND locked_by = :worker AND attempt_count = :attempt"


def _owner(claim: Claim) -> dict[str, Any]:
    return {"id": uuid.UUID(claim.parse_uid), "worker": claim.worker, "attempt": claim.attempt}


def confirm_lease(session: Any, claim: Claim) -> None:
    """Extend the lease before the bundle is moved into place."""

    changed = session.execute(
        text(
            f"""
            UPDATE asset_parses
            SET lease_expires_at = NOW() + make_interval(secs => :lease)
            WHERE {OWNED} AND lease_expires_at > NOW()
            """
        ),
        {**_owner(claim), "lease": LEASE_MARGIN_SECONDS},
    ).rowcount
    session.commit()
    if not changed:
        raise LeaseLost(f"lease on parse {claim.parse_uid} was lost")


COMPLETED_COLUMNS = (
    "grade", "quality_recipe", "block_schema_version", "document_sha256", "converter_version",
    "converter_core_version", "environment_lock_sha256", "model_manifest_sha256", "device",
    "code_revision", "bundle_storage_key", "manifest_sha256", "page_count", "block_count",
    "table_count", "figure_count", "char_count", "duration_seconds",
)
COMPLETED_JSON_COLUMNS = (
    "grade_reasons", "quality_summary", "table_grade_counts", "image_only_pages",
)


def complete(
    session: Any, claim: Claim, record: dict[str, Any], derivatives: list[dict[str, Any]]
) -> None:
    """Mark the parse completed and add its derivative rows in one transaction."""

    assignments = [f"{name} = :{name}" for name in COMPLETED_COLUMNS]
    assignments += [f"{name} = CAST(:{name} AS JSONB)" for name in COMPLETED_JSON_COLUMNS]
    params = {name: record[name] for name in COMPLETED_COLUMNS}
    params.update({name: json.dumps(record[name]) for name in COMPLETED_JSON_COLUMNS})
    try:
        changed = session.execute(
            text(
                f"""
                UPDATE asset_parses
                SET status = 'completed', completed_at = NOW(), locked_by = NULL,
                    lease_expires_at = NULL, {', '.join(assignments)}
                WHERE {OWNED}
                """
            ),
            {**params, **_owner(claim)},
        ).rowcount
        if not changed:
            raise LeaseLost(f"lease on parse {claim.parse_uid} was lost")
        for row in derivatives:
            session.execute(
                text(
                    """
                    INSERT INTO asset_derivatives
                        (id, source_asset_id, parse_id, kind, format, storage_key, raw_sha256,
                         byte_size, file_count, recipe_name, recipe_version,
                         configuration_sha256, schema_version, status)
                    VALUES (:id, :asset_id, :parse_id, :kind, :format, :storage_key, :raw_sha256,
                            :byte_size, :file_count, :recipe_name, :recipe_version,
                            :configuration_sha256, :schema_version, 'completed')
                    """
                ),
                {
                    **row,
                    "id": uuid.uuid4(),
                    "asset_id": uuid.UUID(claim.asset_uid),
                    "parse_id": uuid.UUID(claim.parse_uid),
                    "recipe_name": PRODUCTION_RECIPE.name,
                    "recipe_version": RECIPE_VERSION,
                    "configuration_sha256": configuration_sha256(),
                },
            )
        session.commit()
    except Exception:
        session.rollback()
        raise


def fail(session: Any, claim: Claim, error_class: str, message: str) -> str:
    """Record an error. Transient errors return to the queue until attempts run out."""

    status = session.execute(
        text(
            f"""
            UPDATE asset_parses
            SET status = CASE WHEN :permanent OR attempt_count >= max_attempts
                              THEN 'failed' ELSE 'pending' END,
                locked_by = NULL, lease_expires_at = NULL,
                error_class = :error_class, error_message = :message
            WHERE {OWNED}
            RETURNING status
            """
        ),
        {
            **_owner(claim),
            "permanent": error_class in PERMANENT_ERRORS,
            "error_class": error_class,
            "message": message[:4000],
        },
    ).scalar()
    session.commit()
    if status is None:
        raise LeaseLost(f"lease on parse {claim.parse_uid} was lost")
    return status
