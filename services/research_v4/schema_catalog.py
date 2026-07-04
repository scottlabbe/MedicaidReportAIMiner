"""Schema introspection and catalog for v4 SQL grounding."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sqlalchemy import text


@dataclass
class SchemaCatalog:
    tables: dict[str, set[str]]
    column_types: dict[str, dict[str, str]] | None = None

    def has_table(self, table_name: str) -> bool:
        return table_name.lower() in self.tables

    def has_column(self, table_name: str, column_name: str) -> bool:
        cols = self.tables.get(table_name.lower())
        if not cols:
            return False
        return column_name.lower() in cols

    def column_type(self, table_name: str, column_name: str) -> str | None:
        if not self.column_types:
            return None
        cols = self.column_types.get(table_name.lower(), {})
        return cols.get(column_name.lower())

    def as_prompt_payload(self) -> dict[str, Any]:
        payload = {
            "tables": {
                table: sorted(list(columns))
                for table, columns in sorted(self.tables.items())
            },
            "capabilities": self.capability_profile(),
        }
        if self.column_types:
            payload["column_types"] = {
                table: dict(sorted(columns.items()))
                for table, columns in sorted(self.column_types.items())
            }

        join_hints = self.join_hints()
        if join_hints:
            payload["join_hints"] = join_hints
        return payload

    def join_hints(self) -> list[dict[str, Any]]:
        hints: list[dict[str, Any]] = []
        entity_anchor_type = self.column_type("entity_anchors", "entity_id")
        findings_id_type = self.column_type("findings", "id")
        if entity_anchor_type and findings_id_type and entity_anchor_type != findings_id_type:
            hints.append(
                {
                    "tables": ["entity_anchors", "findings"],
                    "hint": (
                        "entity_anchors.entity_id and findings.id use different PostgreSQL types; "
                        "cast explicitly before joining. Example: CAST(entity_anchors.entity_id AS integer) = findings.id "
                        "when the source values are numeric."
                    ),
                }
            )
        return hints

    def capability_profile(self) -> dict[str, Any]:
        table_names = set(self.tables.keys())

        def has_table_like(*patterns: str) -> bool:
            return any(any(pattern in table for pattern in patterns) for table in table_names)

        def has_columns(table: str, required: set[str]) -> bool:
            cols = self.tables.get(table, set())
            return required.issubset(cols)

        has_reports = "reports" in table_names
        has_findings = "findings" in table_names
        has_recommendations = "recommendations" in table_names

        has_claims_or_auth = has_table_like(
            "claim",
            "encounter",
            "authorization",
            "prior_auth",
            "appeal",
            "denial",
            "payment",
        )
        has_member_enrollment = has_table_like("enrollment", "member_month", "membership")

        reports_has_pub_date = has_columns("reports", {"publication_date"}) or has_columns(
            "reports",
            {"publication_year"},
        )
        findings_has_severity = has_columns("findings", {"severity_score"})
        findings_has_dollars = has_columns("findings", {"extracted_amount_cents"})

        return {
            "has_reports": has_reports,
            "has_findings": has_findings,
            "has_recommendations": has_recommendations,
            "reports_have_publication_date_fields": reports_has_pub_date,
            "findings_have_severity": findings_has_severity,
            "findings_have_dollars": findings_has_dollars,
            "has_claims_or_authorization_tables": has_claims_or_auth,
            "has_member_enrollment_tables": has_member_enrollment,
            "supports_transactional_access_metrics": has_claims_or_auth and has_member_enrollment,
        }


def load_schema_catalog(db_session) -> SchemaCatalog:
    result = db_session.execute(
        text(
            """
            SELECT table_name, column_name, data_type
            FROM information_schema.columns
            WHERE table_schema = 'public'
            ORDER BY table_name, ordinal_position
            """
        )
    )

    table_map: dict[str, set[str]] = {}
    type_map: dict[str, dict[str, str]] = {}
    for row in result:
        table_name = str(row.table_name).lower()
        column_name = str(row.column_name).lower()
        table_map.setdefault(table_name, set()).add(column_name)
        type_map.setdefault(table_name, {})[column_name] = str(row.data_type).lower()

    return SchemaCatalog(tables=table_map, column_types=type_map)
