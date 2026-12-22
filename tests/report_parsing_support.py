"""Throwaway PostgreSQL and a fake converter for the report-parsing tests.

The database tests never read DATABASE_URL. They start a private local cluster
in a temporary directory and are skipped where PostgreSQL is not installed.
"""

from __future__ import annotations

import ast
import glob
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import uuid

import fitz

from services.pdf_assets.storage import canonical_storage_key


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def postgres_bin() -> Path | None:
    found = shutil.which("initdb")
    candidates = [found] if found else []
    for pattern in ("/opt/homebrew/opt/postgresql*/bin/initdb", "/usr/local/opt/postgresql*/bin/initdb",
                    "/usr/lib/postgresql/*/bin/initdb"):
        candidates += sorted(glob.glob(pattern), reverse=True)
    return Path(candidates[0]).parent if candidates else None


def migration_statements(name: str) -> list[str]:
    """Read a migration's SQL without importing it (older ones connect on import)."""

    tree = ast.parse((PROJECT_ROOT / "migrations" / f"{name}.py").read_text("utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and node.targets[0].id == "STATEMENTS":
            return ast.literal_eval(node.value)
    raise LookupError(name)


BASE_TABLES = """
CREATE TABLE reports (
    id INTEGER PRIMARY KEY, source_uid UUID NOT NULL, report_title TEXT NOT NULL,
    hidden BOOLEAN NOT NULL DEFAULT FALSE, lifecycle_status TEXT NOT NULL DEFAULT 'active',
    status TEXT DEFAULT 'ready', has_embeddings BOOLEAN DEFAULT TRUE,
    file_hash TEXT, content_sha256 TEXT, pdf_storage_path TEXT);
CREATE TABLE sections (section_id TEXT PRIMARY KEY, report_pk INTEGER, heading_text TEXT);
CREATE TABLE blocks (block_id TEXT PRIMARY KEY, report_pk INTEGER, text TEXT);
CREATE TABLE chunks (chunk_id TEXT PRIMARY KEY, report_pk INTEGER, text TEXT, embedding REAL[]);
CREATE TABLE findings (id SERIAL PRIMARY KEY, source_uid UUID DEFAULT gen_random_uuid(), report_id INTEGER, finding_text TEXT);
CREATE TABLE recommendations (id SERIAL PRIMARY KEY, source_uid UUID DEFAULT gen_random_uuid(), report_id INTEGER, recommendation_text TEXT);
CREATE TABLE objectives (id SERIAL PRIMARY KEY, source_uid UUID DEFAULT gen_random_uuid(), report_id INTEGER, objective_text TEXT);
CREATE TABLE entity_anchors (
    entity_type VARCHAR(20), entity_id VARCHAR(100), report_pk BIGINT NOT NULL,
    block_id VARCHAR(100), chunk_id VARCHAR(100), page INTEGER, anchor_text TEXT,
    match_confidence DOUBLE PRECISION, match_method VARCHAR(20), PRIMARY KEY (entity_type, entity_id));
"""
PROTECTED_TABLES = ("reports", "document_assets", "report_asset_links", "sections", "blocks", "chunks", "findings", "recommendations", "objectives")


class LocalPostgres:
    def __init__(self) -> None:
        from sqlalchemy import create_engine
        from sqlalchemy.orm import sessionmaker

        self.bin = postgres_bin()
        self.directory = Path(tempfile.mkdtemp(prefix="rp-pg-"))
        data = self.directory / "data"
        environment = {**os.environ, "LC_ALL": "C"}
        subprocess.run(
            [self.bin / "initdb", "-D", data, "-U", "test", "-A", "trust", "--no-sync", "-E", "UTF8", "--locale=C"],
            check=True, capture_output=True, env=environment,
        )
        started = subprocess.run(
            [self.bin / "pg_ctl", "-D", data, "-w", "-l", self.directory / "log", "-o",
             f"-c listen_addresses='' -k {self.directory} -c fsync=off", "start"],
            check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=environment,
        )
        if started.returncode:
            message = (self.directory / "log").read_text("utf-8")
            shutil.rmtree(self.directory, ignore_errors=True)
            raise RuntimeError(f"test PostgreSQL did not start: {message}")
        self.engine = create_engine(f"postgresql+psycopg2://test@/postgres?host={self.directory}")
        self.sessions = sessionmaker(bind=self.engine)

    def execute(self, sql: str, params: dict | None = None):
        from sqlalchemy import text

        with self.engine.begin() as connection:
            result = connection.execute(text(sql), params or {})
            return [dict(row) for row in result.mappings()] if result.returns_rows else None

    def reset(self) -> None:
        self.execute("DROP SCHEMA public CASCADE")
        self.execute("CREATE SCHEMA public")
        self.execute(BASE_TABLES)
        for name in ("add_pdf_asset_model", "add_report_parsing", "add_source_anchors"):
            for statement in migration_statements(name):
                self.execute(statement)

    def snapshot(self) -> dict[str, list[dict]]:
        return {
            table: self.execute(f"SELECT * FROM {table} t ORDER BY t::text") for table in PROTECTED_TABLES
        }

    def stop(self) -> None:
        self.engine.dispose()
        subprocess.run(
            [self.bin / "pg_ctl", "-D", self.directory / "data", "-m", "immediate", "stop"],
            check=False, capture_output=True,
        )
        shutil.rmtree(self.directory, ignore_errors=True)


def make_pdf(*pages: str) -> bytes:
    document = fitz.open()
    for content in pages:
        document.new_page().insert_text((72, 72), content)
    data = document.tobytes()
    document.close()
    return data


def add_report(database: LocalPostgres, root: Path, report_id: int, data: bytes, *, hidden: bool = False) -> str:
    """Register one report and its verified asset; reuses the asset for equal bytes."""

    digest = sha256(data).hexdigest()
    key = canonical_storage_key(digest)
    path = root / key
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    found = database.execute("SELECT id FROM document_assets WHERE raw_sha256 = :d", {"d": digest})
    asset_id = found[0]["id"] if found else uuid.uuid4()
    if not found:
        with fitz.open(stream=data, filetype="pdf") as document:
            pages = len(document)
        database.execute(
            "INSERT INTO document_assets (id, raw_sha256, byte_size, media_type, extension, storage_key,"
            " validation_status, page_count) VALUES (:id, :d, :n, 'application/pdf', '.pdf', :k, 'verified_pdf', :p)",
            {"id": asset_id, "d": digest, "n": len(data), "k": key, "p": pages},
        )
    database.execute(
        "INSERT INTO reports (id, source_uid, report_title, hidden) VALUES (:id, :uid, :title, :hidden)",
        {"id": report_id, "uid": uuid.uuid4(), "title": f"Report {report_id}", "hidden": hidden},
    )
    database.execute(
        "INSERT INTO report_asset_links (id, report_id, asset_id, link_basis, linked_by)"
        " VALUES (:id, :r, :a, 'raw_sha256', 'test')",
        {"id": uuid.uuid4(), "r": report_id, "a": asset_id},
    )
    database.execute(
        "INSERT INTO chunks VALUES (:c, :r, 'existing chunk', '{0.1,0.2}')", {"c": f"c{report_id}", "r": report_id}
    )
    return str(asset_id)


def write_members(directory: Path, page_count: int) -> dict:
    """Write a small valid set of bundle members and return the converter reply."""

    def put(name: str, content: str) -> None:
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    block = {
        "block_ref": "#/tables/0", "index": 0, "label": "table", "content_layer": "body",
        "page": 1, "page_end": 1, "pages": [1], "bbox": [1.0, 2.0, 3.0, 4.0],
        "text": "Total $5", "heading_path": ["Findings"], "table_id": "t0001", "figure_id": None,
    }
    table = {
        "table_id": "t0001", "block_ref": "#/tables/0", "grade": "review", "flags": ["mostly empty grid"],
        "csv": "t0001.csv", "html": None, "crops": [{"page": 1, "file": "t0001-p0001.png"}],
    }
    put("document.json", '{"fake": true}\n')
    put("conversion.json", '{"converter_warnings": []}\n')
    put("document.md", "# Report\n")
    put("document.txt", "[page 1]\n\nTotal $5\n")
    put("quality.json", '{"grade": "pass"}\n')
    put("blocks.jsonl", json.dumps(block) + "\n")
    put("tables/index.jsonl", json.dumps(table) + "\n")
    put("tables/t0001.csv", "a,b\n")
    put("tables/t0001-p0001.png", "png")
    put("figures/index.jsonl", "")
    for number in range(1, page_count + 1):
        put(f"pages/{number:04d}.md", "text\n")
    return {
        "status": "converted",
        "document_sha256": sha256((directory / "document.json").read_bytes()).hexdigest(),
        "grade": "pass",
        "grade_reasons": [],
        "table_grade_counts": {"pass": 0, "review": 1, "fail": 0},
        "quality_summary": {"text_recall": 1.0},
        "image_only_pages": [{"page": 2, "words": 0, "image_share": 1.0, "white_share": 0.9}],
        "counts": {
            "page_count": page_count, "block_count": 1, "table_count": 1, "figure_count": 0, "char_count": 19,
        },
        "duration_seconds": 0.1,
    }


class FakeConverter:
    """Stands in for ConverterProcess. ``errors`` are raised in order, then jobs succeed."""

    def __init__(self, *errors: BaseException) -> None:
        self.errors = list(errors)
        self.jobs: list[str] = []
        self.before_reply = None

    def ensure_started(self) -> None:
        pass

    def convert(self, *, job, pdf_path, raw_sha256, staging_dir, timeout):
        self.jobs.append(job)
        if self.errors:
            raise self.errors.pop(0)
        assert sha256(Path(pdf_path).read_bytes()).hexdigest() == raw_sha256
        with fitz.open(pdf_path) as document:
            reply = write_members(staging_dir, len(document))
        if self.before_reply:
            self.before_reply(staging_dir)
        return {"job": job, **reply}
