from __future__ import annotations

import json
from pathlib import Path

from dotenv import dotenv_values
from sqlalchemy import create_engine, text


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_PATH = Path(__file__).with_name("db_rows.json")


def main() -> None:
    database_url = dotenv_values(PROJECT_ROOT / ".env").get("DATABASE_URL")
    if not database_url:
        raise RuntimeError("DATABASE_URL is not configured")
    if database_url.startswith("postgres://"):
        database_url = database_url.replace("postgres://", "postgresql://", 1)

    engine = create_engine(
        database_url,
        connect_args={"sslmode": "require", "connect_timeout": 10},
    )
    query = text(
        """
        SELECT
            id AS report_id,
            report_title,
            state,
            audit_organization,
            publication_date,
            original_filename,
            original_report_source_url AS source_url,
            file_hash AS database_file_hash_sha256,
            content_sha256 AS database_content_sha256,
            pdf_storage_path AS database_pdf_storage_path,
            file_size_bytes AS database_file_size_bytes,
            lifecycle_status
        FROM reports
        WHERE hidden = false
        ORDER BY id
        """
    )

    with engine.connect() as connection:
        transaction = connection.begin()
        try:
            connection.execute(text("SET TRANSACTION READ ONLY"))
            rows = [dict(row) for row in connection.execute(query).mappings()]
        finally:
            transaction.rollback()
    engine.dispose()

    for row in rows:
        if row["publication_date"] is not None:
            row["publication_date"] = row["publication_date"].isoformat()

    OUTPUT_PATH.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"rows": len(rows), "output": str(OUTPUT_PATH)}))


if __name__ == "__main__":
    main()
