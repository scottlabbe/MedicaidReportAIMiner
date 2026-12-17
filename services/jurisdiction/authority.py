"""Deterministic source-authority resolution; model suggestions stay provisional."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from urllib.parse import urlparse

from .constants import CANONICAL_JURISDICTION_CODES


def normalize_authority_name(value: str | None) -> str:
    normalized = unicodedata.normalize("NFKC", value or "").casefold()
    return " ".join(re.sub(r"[^a-z0-9]+", " ", normalized).split())


FEDERAL_ALIASES = {
    "Centers for Medicare & Medicaid Services",
    "Centers for Medicare and Medicaid Services",
    "Department of Health and Human Services Office of Inspector General Office of Audit Services",
    "Department of Health and Human Services, Office of Inspector General, Office of Audit Services",
    "Office of Inspector General, Department of Health and Human Services",
    "Office of Inspector General, U.S. Department of Health and Human Services",
    "U.S. Department of Health and Human Services Office of Inspector General",
    "U.S. Department of Health and Human Services, Office of Inspector General",
    "U.S. Department of Health and Human Services, Office of Inspector General, Office of Audit Services",
    "United States Department of Health and Human Services Office of Inspector General Office of Audit Services",
    "U.S. Government Accountability Office",
    "HHS OIG",
    "CMS",
    "GAO",
}

STATE_AUTHORITY_ALIASES = {
    "Arizona Auditor General": "AZ",
    "California State Auditor": "CA",
    "Colorado Office of the State Auditor": "CO",
    "Florida Auditor General": "FL",
    "Illinois Office of the Auditor General": "IL",
    "Office of the Auditor General, Illinois": "IL",
    "Kansas Office of the Medicaid Inspector General": "KS",
    "Kentucky Auditor of Public Accounts": "KY",
    "Louisiana Legislative Auditor": "LA",
    "Maryland Office of Legislative Audits": "MD",
    "Massachusetts Office of the State Auditor": "MA",
    "Michigan Office of the Auditor General": "MI",
    "State of Michigan Auditor General": "MI",
    "Missouri State Auditor": "MO",
    "Nebraska Auditor of Public Accounts": "NE",
    "Nevada Legislative Auditor": "NV",
    "New Jersey Office of the State Auditor": "NJ",
    "North Carolina Office of the State Auditor": "NC",
    "Office of the Legislative Auditor, Minnesota": "MN",
    "Office of the New York State Comptroller": "NY",
    "Office of the New York State Comptroller Division of State Government Accountability": "NY",
    "Office of the New York State Comptroller, Division of State Government Accountability": "NY",
    "Office of the Washington State Auditor": "WA",
    "Ohio Auditor of State": "OH",
    "Auditor of State of Ohio": "OH",
    "Medicaid Contract Audit, Ohio Auditor of State": "OH",
    "Oregon Secretary of State Audits Division": "OR",
    "Oregon Secretary of State, Audits Division": "OR",
    "Pennsylvania Department of the Auditor General": "PA",
    "Rhode Island Office of the Auditor General": "RI",
    "Tennessee Comptroller of the Treasury, Division of State Audit": "TN",
    "Comptroller of the Treasury, Division of State Audit (State of Tennessee)": "TN",
    "Texas Health and Human Services Commission Office of Inspector General": "TX",
    "Texas Health and Human Services Office of Inspector General": "TX",
    "Texas Health and Human Services Office of Inspector General Audit and Inspections Division": "TX",
    "Texas State Auditor's Office": "TX",
    "Utah Office of the Legislative Auditor General": "UT",
    "Virginia Auditor of Public Accounts": "VA",
}

AUTHORITY_CODE_BY_NORMALIZED_NAME = {
    **{normalize_authority_name(name): "US" for name in FEDERAL_ALIASES},
    **{
        normalize_authority_name(name): code
        for name, code in STATE_AUTHORITY_ALIASES.items()
    },
}

DOMAIN_JURISDICTIONS = {
    "oig.hhs.gov": "US", "gao.gov": "US", "cms.gov": "US", "medicaid.gov": "US",
    "auditor.illinois.gov": "IL", "auditor.ca.gov": "CA", "sao.texas.gov": "TX",
    "auditor.mo.gov": "MO", "sao.wa.gov": "WA", "auditor.nebraska.gov": "NE",
    "osa.state.ms.us": "MS", "ohioauditor.gov": "OH", "osc.state.ny.us": "NY",
    "osc.ny.gov": "NY",
    "lla.la.gov": "LA", "arklegaudit.gov": "AR", "auditor.iowa.gov": "IA",
    "auditor.utah.gov": "UT", "sai.ok.gov": "OK", "kslpa.ks.gov": "KS",
    "auditor.sd.gov": "SD", "ndauditor.gov": "ND", "leg.mt.gov": "MT",
    "sao.wyo.gov": "WY", "leg.colorado.gov": "CO", "saonm.org": "NM",
    "azauditor.gov": "AZ", "leg.state.nv.us": "NV", "legislature.idaho.gov": "ID",
    "sos.oregon.gov": "OR", "akleg.gov": "AK", "auditor.hawaii.gov": "HI",
}


@dataclass(frozen=True)
class SourceJurisdictionResolution:
    code: str | None
    method: str
    evidence: str
    reviewed: bool
    rule_id: str


def _domain_from_url(source_url: str | None) -> str:
    if not source_url or not source_url.lower().startswith(("http://", "https://")):
        return ""
    return (urlparse(source_url).hostname or "").casefold().removeprefix("www.")


def resolve_source_jurisdiction(
    audit_organization: str | None,
    source_url: str | None = None,
    proposed_code: str | None = None,
) -> SourceJurisdictionResolution:
    normalized = normalize_authority_name(audit_organization)
    if normalized in AUTHORITY_CODE_BY_NORMALIZED_NAME:
        code = AUTHORITY_CODE_BY_NORMALIZED_NAME[normalized]
        return SourceJurisdictionResolution(
            code=code,
            method="authority_alias",
            evidence=f"Publisher: {audit_organization}",
            reviewed=True,
            rule_id="authority-alias-map-v1",
        )

    # An exact publisher mapping is more authoritative than the file host. A
    # state auditor may publish a report through a federal or shared domain.
    domain = _domain_from_url(source_url)
    for configured_domain, code in DOMAIN_JURISDICTIONS.items():
        if domain == configured_domain or domain.endswith(f".{configured_domain}"):
            return SourceJurisdictionResolution(
                code=code,
                method="source_domain",
                evidence=f"Source domain {domain}",
                reviewed=True,
                rule_id="source-domain-map-v1",
            )

    candidate = (proposed_code or "").strip().upper()
    if candidate in CANONICAL_JURISDICTION_CODES:
        return SourceJurisdictionResolution(
            code=candidate,
            method="model_proposal",
            evidence=f"Model proposed {candidate} for publisher {audit_organization or 'Unknown'}",
            reviewed=False,
            rule_id="model-source-proposal-v1",
        )

    return SourceJurisdictionResolution(
        code=None,
        method="unresolved",
        evidence=f"No trusted source mapping for publisher {audit_organization or 'Unknown'}",
        reviewed=False,
        rule_id="unresolved-source-v1",
    )
