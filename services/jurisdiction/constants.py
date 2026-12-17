"""Controlled jurisdiction vocabulary shared by ingestion and backfill."""

JURISDICTION_NAMES = {
    "US": "Federal",
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas",
    "CA": "California", "CO": "Colorado", "CT": "Connecticut", "DE": "Delaware",
    "FL": "Florida", "GA": "Georgia", "HI": "Hawaii", "ID": "Idaho",
    "IL": "Illinois", "IN": "Indiana", "IA": "Iowa", "KS": "Kansas",
    "KY": "Kentucky", "LA": "Louisiana", "ME": "Maine", "MD": "Maryland",
    "MA": "Massachusetts", "MI": "Michigan", "MN": "Minnesota", "MS": "Mississippi",
    "MO": "Missouri", "MT": "Montana", "NE": "Nebraska", "NV": "Nevada",
    "NH": "New Hampshire", "NJ": "New Jersey", "NM": "New Mexico", "NY": "New York",
    "NC": "North Carolina", "ND": "North Dakota", "OH": "Ohio", "OK": "Oklahoma",
    "OR": "Oregon", "PA": "Pennsylvania", "RI": "Rhode Island",
    "SC": "South Carolina", "SD": "South Dakota", "TN": "Tennessee", "TX": "Texas",
    "UT": "Utah", "VT": "Vermont", "VA": "Virginia", "WA": "Washington",
    "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming",
    "DC": "District of Columbia", "AS": "American Samoa", "GU": "Guam",
    "MP": "Northern Mariana Islands", "PR": "Puerto Rico", "VI": "U.S. Virgin Islands",
}

CANONICAL_JURISDICTION_CODES = frozenset(JURISDICTION_NAMES)
SUBJECT_RELATIONSHIPS = frozenset(
    {"primary_subject", "included_in_scope", "case_study"}
)
PUBLIC_SUBJECT_RELATIONSHIPS = frozenset(
    {"primary_subject", "included_in_scope"}
)
EVIDENCE_SOURCES = frozenset(
    {
        "report_title",
        "audit_objective",
        "audit_scope",
        "source_metadata",
        "source_document",
    }
)
SCOPE_TYPES = frozenset(
    {"single_jurisdiction", "multi_jurisdiction", "national", "unknown"}
)

MULTI_STATE_SIGNALS = (
    "selected states",
    "multiple states",
    "several states",
    "across states",
    "states reviewed",
    "state sample",
    "states in our sample",
    "states did not",
    "states were",
    "states'",
)

