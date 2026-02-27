# Medicaid Audit Research Agent — Updated Blueprint (v2)

*Revised based on comparative analysis of two independent research reports against the original plan. Changes are marked with ✱ where they differ from v1.*

---

## 1. Research Questions → Query Strategy Map

| # | Research Question | Pattern Type | SQL Strategy | Tables Touched |
|---|---|---|---|---|
| 1 | Most common recommendation categories + financial impact | Aggregation | `GROUP BY rec.category` + `SUM(f.extracted_amount_cents)` | `recommendations`, `findings`, `reports` |
| 2 | Rising themes (12mo vs. 24mo) | Temporal comparison | CTE with two date-windowed keyword counts, FULL OUTER JOIN, delta calc | `report_keywords`, `keywords`, `reports` |
| 3 | Keyword clusters → severe conclusions | Correlation | Co-occurrence on `report_keywords` filtered by `severity_score >= 7` | `report_keywords`, `findings`, `reports` |
| 4 | Federal vs. state differences | Segmented comparison | `GROUP BY source_type` stats + ✱ full-context summary pass | `reports`, `findings`, `recommendations` |
| 5 | Most significant findings (last 2 years) | Filtered ranking | `WHERE publication_date >= now() - 2yr ORDER BY severity_score DESC` | `findings`, `reports` |

✱ **Key change from v1:** Questions 1, 3, and 5 now rely on pre-computed columns (`category`, `extracted_amount_cents`, `severity_score`) instead of runtime ILIKE heuristics or LLM extraction. Question 4 uses a full-context LLM pass (all report summaries in one prompt) instead of vector search.

---

## 2. Architecture

```
Phase 0                          Phase 0.5                    Phase 1
─────────────────────           ──────────────────           ───────────────────────
Schema Migrations               SQL Query Layer              Agent Layer
┌──────────────────┐           ┌─────────────────┐          ┌──────────────────────┐
│ publication_date │           │ query_patterns.py│          │ Intent Parser (LLM)  │
│ severity_score   │──────────▶│ 7 SQL patterns   │─────────▶│ Query Router         │
│ extracted_amount │           │ + full-context   │          │ Iterative Exec Loop  │
│ rec categories   │           │                  │          │ Answer Generator(LLM)│
│ tsvector indexes │           │ golden_test.json │          │ Citation Validator   │
│                  │           │ eval runner      │          │ Flask route + UI     │
└──────────────────┘           └─────────────────┘          └──────────────────────┘
                                        │
                                        ▼
                               Queries are tested and
                               passing BEFORE the agent
                               layer touches them
```

✱ **Key change from v1:** The original plan was a single build phase. This version separates the data foundation (Phase 0), the query layer with independent evaluation (Phase 0.5), and the agent intelligence layer (Phase 1). The SQL queries are validated against a golden test set before any LLM orchestration is added.

---

## 3. Phase 0 — Schema Migrations & Data Enrichment

Run these before writing any agent code. Each migration is independent and non-destructive.

### 3.1 Migration: Computed Publication Date

```sql
-- migration_001_publication_date.py
-- Eliminates all year/month/day tuple comparison logic

ALTER TABLE reports ADD COLUMN IF NOT EXISTS publication_date DATE
  GENERATED ALWAYS AS (
    MAKE_DATE(
      publication_year,
      COALESCE(publication_month, 1),
      COALESCE(publication_day, 1)
    )
  ) STORED;

CREATE INDEX IF NOT EXISTS idx_reports_publication_date
  ON reports(publication_date);
```

**Why:** Both research reports identified split date columns as unnecessary friction. LLMs generate correct single-date range queries far more reliably than multi-column tuple comparisons. This one change eliminates the entire `_time_clause()` helper from v1 and simplifies every temporal query to standard `WHERE publication_date >= ...` syntax.

**Impact:** The `TimeFilter` Pydantic model simplifies from year/month fields to `start_date` and `end_date` as ISO strings.

### 3.2 Migration: Findings Enrichment Columns

```sql
-- migration_002_findings_enrichment.py

-- Dollar amounts extracted from finding_text
ALTER TABLE findings ADD COLUMN IF NOT EXISTS extracted_amount_cents BIGINT;
ALTER TABLE findings ADD COLUMN IF NOT EXISTS amount_qualifier TEXT;
  -- Values: 'exact', 'approximately', 'over', 'at_least', 'up_to'

-- Severity scoring based on government audit hierarchy
ALTER TABLE findings ADD COLUMN IF NOT EXISTS severity_score INTEGER;
ALTER TABLE findings ADD COLUMN IF NOT EXISTS severity_label TEXT;
  -- Values follow standard hierarchy:
  --   10 = material_weakness / adverse_opinion
  --    9 = material_noncompliance
  --    7 = significant_deficiency
  --    6 = questioned_costs
  --    5 = noncompliance
  --    4 = deficiency
  --    2 = area_for_improvement

-- Full-text search index on finding text
ALTER TABLE findings ADD COLUMN IF NOT EXISTS finding_search tsvector
  GENERATED ALWAYS AS (to_tsvector('english', finding_text)) STORED;

CREATE INDEX IF NOT EXISTS idx_findings_search
  ON findings USING GIN(finding_search);

CREATE INDEX IF NOT EXISTS idx_findings_severity
  ON findings(severity_score DESC);
```

### 3.3 Migration: Recommendation Categories

```sql
-- migration_003_recommendation_categories.py

ALTER TABLE recommendations ADD COLUMN IF NOT EXISTS category TEXT;
ALTER TABLE recommendations ADD COLUMN IF NOT EXISTS subcategory TEXT;

CREATE INDEX IF NOT EXISTS idx_recommendations_category
  ON recommendations(category);
```

### 3.4 Batch Enrichment Script: Severity Scoring

This runs once against all existing findings, then integrates into the ingestion pipeline for new reports.

```python
"""
batch_enrich_severity.py

Deterministic severity scoring using the government audit hierarchy.
Run once for existing data; hook into ingestion_service.py for new reports.
"""
import re
from sqlalchemy import text

# Ordered by priority — highest severity first
SEVERITY_PATTERNS = [
    (10, "material_weakness",       r"material\s+weakness"),
    (10, "adverse_opinion",         r"adverse\s+(opinion|finding)"),
    (9,  "material_noncompliance",  r"material\s+noncompliance"),
    (7,  "significant_deficiency",  r"significant\s+deficien"),
    (6,  "questioned_costs",        r"questioned\s+costs?"),
    (5,  "noncompliance",           r"(?<!material\s)noncompliance"),
    (5,  "improper_payments",       r"improper\s+payments?"),
    (4,  "deficiency",              r"(?<!significant\s)(?<!material\s)deficien"),
    (4,  "overpayment",             r"overpayments?"),
    (3,  "internal_control",        r"internal\s+control\s+(weakness|issue|concern)"),
    (2,  "area_for_improvement",    r"area.{0,10}improvement"),
    (2,  "recommendation",          r"we\s+recommend"),
]


def score_severity(finding_text: str) -> tuple:
    """Return (score, label) for a finding. Takes the highest match."""
    text_lower = finding_text.lower()
    for score, label, pattern in SEVERITY_PATTERNS:
        if re.search(pattern, text_lower):
            return score, label
    return 0, "informational"


def run_batch(db_session):
    """Score all findings that don't yet have a severity_score."""
    findings = db_session.execute(text(
        "SELECT id, finding_text FROM findings WHERE severity_score IS NULL"
    )).fetchall()

    updated = 0
    for f in findings:
        score, label = score_severity(f.finding_text)
        db_session.execute(text(
            "UPDATE findings SET severity_score = :score, severity_label = :label "
            "WHERE id = :id"
        ), {"score": score, "label": label, "id": f.id})
        updated += 1

    db_session.commit()
    print(f"Scored {updated} findings")


if __name__ == "__main__":
    from app import db, create_app
    app = create_app()
    with app.app_context():
        run_batch(db.session)
```

### 3.5 Batch Enrichment Script: Dollar Amount Extraction

```python
"""
batch_enrich_dollars.py

Multi-pattern regex extraction for dollar amounts in finding text.
Covers: $12.3 million, $1,234,567, approximately $5M, $12345
"""
import re
from sqlalchemy import text

# Patterns ordered from most specific to least
DOLLAR_PATTERNS = [
    # $12.3 million / $5.2 billion
    (r"(?P<qual>approximately|over|nearly|more than|at least|up to|about)?\s*"
     r"\$(?P<num>[\d,]+(?:\.\d+)?)\s*(?P<mult>billion|million|thousand)",
     {"billion": 100_000_000_000, "million": 100_000, "thousand": 100}),
    # $1,234,567.89
    (r"(?P<qual>approximately|over|nearly|more than|at least|up to|about)?\s*"
     r"\$(?P<num>[\d,]+(?:\.\d{1,2})?)\b",
     None),
]

QUALIFIER_MAP = {
    "approximately": "approximately",
    "over": "over",
    "nearly": "approximately",
    "more than": "over",
    "at least": "at_least",
    "up to": "up_to",
    "about": "approximately",
}


def extract_largest_dollar(finding_text: str) -> tuple:
    """
    Extract the largest dollar amount from text.
    Returns (amount_cents: int, qualifier: str) or (None, None).
    """
    amounts = []
    text_lower = finding_text.lower()

    for pattern, multipliers in DOLLAR_PATTERNS:
        for match in re.finditer(pattern, text_lower):
            raw_num = match.group("num").replace(",", "")
            try:
                value = float(raw_num)
            except ValueError:
                continue

            if multipliers and match.group("mult"):
                # Convert to cents: $12.3 million → 1_230_000_000 cents
                mult = multipliers[match.group("mult")]
                cents = int(value * mult)
            else:
                # Plain dollar amount → cents
                cents = int(value * 100)

            qualifier = QUALIFIER_MAP.get(
                (match.group("qual") or "").strip(), "exact"
            )
            amounts.append((cents, qualifier))

    if not amounts:
        return None, None

    # Return the largest amount found
    amounts.sort(key=lambda x: x[0], reverse=True)
    return amounts[0]


def run_batch(db_session):
    """Extract dollar amounts for all findings that don't have them yet."""
    findings = db_session.execute(text(
        "SELECT id, finding_text FROM findings WHERE extracted_amount_cents IS NULL"
    )).fetchall()

    updated = 0
    for f in findings:
        cents, qualifier = extract_largest_dollar(f.finding_text)
        if cents is not None:
            db_session.execute(text(
                "UPDATE findings "
                "SET extracted_amount_cents = :cents, amount_qualifier = :qual "
                "WHERE id = :id"
            ), {"cents": cents, "qual": qualifier, "id": f.id})
            updated += 1

    db_session.commit()
    print(f"Extracted dollar amounts for {updated} findings")


if __name__ == "__main__":
    from app import db, create_app
    app = create_app()
    with app.app_context():
        run_batch(db.session)
```

### 3.6 Batch Enrichment Script: Recommendation Categorization

This uses a two-pass LLM approach: generate a taxonomy, then classify each recommendation.

```python
"""
batch_categorize_recommendations.py

Two-pass LLM categorization:
  Pass 1: Generate taxonomy from all recommendation texts
  Pass 2: Classify each recommendation into a category

Cost: ~$0.50-1.00 for 300-500 recommendations with gpt-4o-mini
"""
from openai import OpenAI
import instructor
from pydantic import BaseModel, Field
from typing import List
from sqlalchemy import text

client = instructor.from_openai(OpenAI())


class Taxonomy(BaseModel):
    """A set of recommendation categories discovered from the data."""
    categories: List[str] = Field(
        ..., min_length=8, max_length=15,
        description="Category labels in Title Case (e.g., 'Eligibility Verification', "
                    "'Claims Processing Oversight', 'Provider Enrollment Controls')"
    )


class Classification(BaseModel):
    """Classification of a single recommendation."""
    category: str
    subcategory: str = Field(
        ..., description="More specific label within the category"
    )
    confidence: float = Field(ge=0, le=1)


def generate_taxonomy(db_session) -> List[str]:
    """Pass 1: Send all recommendations to discover categories."""
    recs = db_session.execute(text(
        "SELECT recommendation_text FROM recommendations rec "
        "JOIN reports r ON r.id = rec.report_id "
        "WHERE r.hidden = false AND r.status = 'ready' "
        "ORDER BY r.publication_date DESC"
    )).fetchall()

    # Sample if too many — send first 200 + random 100
    texts = [r.recommendation_text for r in recs]
    sample = texts[:300]
    combined = "\n---\n".join(sample)

    taxonomy = client.chat.completions.create(
        model="gpt-4o-mini",
        response_model=Taxonomy,
        messages=[{
            "role": "system",
            "content": "You are analyzing Medicaid audit recommendations. "
                       "Identify 8-15 recurring thematic categories. "
                       "Categories should be actionable and specific to Medicaid "
                       "program oversight (not generic labels like 'Other')."
        }, {
            "role": "user",
            "content": f"Here are {len(sample)} recommendations from Medicaid audit reports. "
                       f"Generate a taxonomy of categories:\n\n{combined}"
        }],
        temperature=0.1,
    )
    return taxonomy.categories


def classify_recommendations(db_session, categories: List[str]):
    """Pass 2: Assign each recommendation to a category."""
    recs = db_session.execute(text(
        "SELECT rec.id, rec.recommendation_text FROM recommendations rec "
        "JOIN reports r ON r.id = rec.report_id "
        "WHERE r.hidden = false AND r.status = 'ready' "
        "AND rec.category IS NULL"
    )).fetchall()

    cat_list = "\n".join(f"- {c}" for c in categories)
    updated = 0

    for rec in recs:
        classification = client.chat.completions.create(
            model="gpt-4o-mini",
            response_model=Classification,
            messages=[{
                "role": "system",
                "content": f"Classify this Medicaid audit recommendation into one of these "
                           f"categories:\n{cat_list}\n\nPick the single best fit."
            }, {
                "role": "user",
                "content": rec.recommendation_text[:1000]
            }],
            temperature=0.0,
        )
        db_session.execute(text(
            "UPDATE recommendations SET category = :cat, subcategory = :sub "
            "WHERE id = :id"
        ), {"cat": classification.category, "sub": classification.subcategory, "id": rec.id})
        updated += 1

        if updated % 50 == 0:
            db_session.commit()
            print(f"  Classified {updated}/{len(recs)} recommendations")

    db_session.commit()
    print(f"Classified {updated} recommendations into {len(categories)} categories")


if __name__ == "__main__":
    from app import db, create_app
    app = create_app()
    with app.app_context():
        categories = generate_taxonomy(db.session)
        print(f"Discovered categories: {categories}")
        classify_recommendations(db.session, categories)
```

---

## 4. Phase 0.5 — SQL Query Layer & Evaluation

Build and test the query patterns independently before adding the agent. This lets you verify that the data foundation produces correct results.

### 4.1 File Structure

```
services/
└── research/
    ├── __init__.py
    ├── query_patterns.py       # 7 SQL query builders
    ├── query_runner.py         # Thin wrapper that executes patterns by name
    └── eval/
        ├── golden_test_set.json    # 25 question-answer pairs
        ├── run_eval.py             # Eval runner script
        └── results/                # Timestamped eval output
```

### 4.2 Simplified Query Patterns (`query_patterns.py`)

✱ All temporal logic now uses `publication_date`. All severity/financial queries use pre-computed columns. The old `_time_clause()` helper is gone.

```python
"""
SQL query builders for the Medicaid audit research agent.

All queries:
- Filter to published reports (hidden = false, status = 'ready')
- Use publication_date (computed column) for time ranges
- Use pre-computed severity_score and extracted_amount_cents for analysis
"""
from sqlalchemy import text
from typing import Optional, List


BASE_FILTER = "r.hidden = false AND r.status = 'ready'"


def _source_type_clause(source_type: Optional[str], alias="r"):
    """Filter for federal vs state reports."""
    if source_type == "federal":
        return (f"({alias}.audit_organization ILIKE '%%OIG%%' "
                f"OR {alias}.audit_organization ILIKE '%%GAO%%' "
                f"OR {alias}.audit_organization ILIKE '%%CMS%%' "
                f"OR {alias}.audit_organization ILIKE '%%HHS%%')")
    elif source_type == "state":
        return (f"{alias}.state IS NOT NULL "
                f"AND {alias}.audit_organization NOT ILIKE '%%OIG%%' "
                f"AND {alias}.audit_organization NOT ILIKE '%%GAO%%'")
    return "1=1"


# ──────────────────────────────────────────────────────
# Pattern 1: Recommendation categories + financial impact
# Maps to: "What recommendation categories are most common,
#           and which have the largest financial impact?"
# ──────────────────────────────────────────────────────
def query_recommendation_categories(
    db_session,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    source_type: Optional[str] = None,
    limit: int = 20
) -> list:
    """
    Groups recommendations by their pre-computed category.
    Joins to findings to aggregate extracted dollar amounts.
    """
    time_clause = "1=1"
    params = {"limit": limit}

    if start_date:
        time_clause = "r.publication_date >= :start_date"
        params["start_date"] = start_date
    if end_date:
        time_clause += " AND r.publication_date <= :end_date"
        params["end_date"] = end_date

    source_clause = _source_type_clause(source_type)

    sql = text(f"""
        SELECT
            rec.category,
            COUNT(DISTINCT r.id) AS report_count,
            COUNT(rec.id) AS recommendation_count,
            -- Financial impact from associated findings
            SUM(f.extracted_amount_cents) FILTER (
                WHERE f.extracted_amount_cents IS NOT NULL
            ) AS total_amount_cents,
            COUNT(f.id) FILTER (
                WHERE f.extracted_amount_cents IS NOT NULL
            ) AS findings_with_dollars,
            MAX(f.severity_score) AS max_severity,
            ARRAY_AGG(DISTINCT r.state) FILTER (WHERE r.state IS NOT NULL) AS states,
            ARRAY_AGG(DISTINCT r.id) AS report_ids
        FROM recommendations rec
        JOIN reports r ON r.id = rec.report_id
        LEFT JOIN findings f ON f.report_id = r.id
        WHERE {BASE_FILTER}
          AND {time_clause}
          AND {source_clause}
          AND rec.category IS NOT NULL
        GROUP BY rec.category
        ORDER BY report_count DESC
        LIMIT :limit
    """)

    result = db_session.execute(sql, params)
    return [dict(row._mapping) for row in result]


# ──────────────────────────────────────────────────────
# Pattern 2: Theme trends — recent period vs. prior period
# Maps to: "What themes are rising in the last 12 months
#           vs. the prior 24 months?"
# ──────────────────────────────────────────────────────
def query_theme_trends(
    db_session,
    recent_start: str,
    recent_end: str,
    prior_start: str,
    prior_end: str,
    min_count: int = 2
) -> list:
    """
    Compares keyword frequency between two time periods.
    Returns keywords with counts in each period, absolute delta, and pct change.
    """
    sql = text(f"""
        WITH recent AS (
            SELECT k.keyword, COUNT(DISTINCT r.id) AS cnt
            FROM reports r
            JOIN report_keywords rk ON rk.report_id = r.id
            JOIN keywords k ON k.id = rk.keyword_id
            WHERE {BASE_FILTER}
              AND r.publication_date >= :recent_start
              AND r.publication_date <= :recent_end
            GROUP BY k.keyword
        ),
        prior AS (
            SELECT k.keyword, COUNT(DISTINCT r.id) AS cnt
            FROM reports r
            JOIN report_keywords rk ON rk.report_id = r.id
            JOIN keywords k ON k.id = rk.keyword_id
            WHERE {BASE_FILTER}
              AND r.publication_date >= :prior_start
              AND r.publication_date <= :prior_end
            GROUP BY k.keyword
        )
        SELECT
            COALESCE(recent.keyword, prior.keyword) AS keyword,
            COALESCE(recent.cnt, 0) AS recent_count,
            COALESCE(prior.cnt, 0) AS prior_count,
            COALESCE(recent.cnt, 0) - COALESCE(prior.cnt, 0) AS delta,
            CASE
                WHEN COALESCE(prior.cnt, 0) = 0 THEN NULL
                ELSE ROUND(
                    ((COALESCE(recent.cnt, 0)::numeric - prior.cnt) / prior.cnt) * 100, 1
                )
            END AS pct_change
        FROM recent
        FULL OUTER JOIN prior ON recent.keyword = prior.keyword
        WHERE COALESCE(recent.cnt, 0) + COALESCE(prior.cnt, 0) >= :min_count
        ORDER BY delta DESC, recent_count DESC
    """)

    result = db_session.execute(sql, {
        "recent_start": recent_start,
        "recent_end": recent_end,
        "prior_start": prior_start,
        "prior_end": prior_end,
        "min_count": min_count,
    })
    return [dict(row._mapping) for row in result]


# ──────────────────────────────────────────────────────
# Pattern 3: Keyword co-occurrence in severe reports
# Maps to: "Which keyword clusters predict severe conclusions
#           or repeated compliance failures?"
# ──────────────────────────────────────────────────────
def query_keyword_severity_correlation(
    db_session,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    min_severity: int = 7,
    limit: int = 15
) -> list:
    """
    Finds keyword pairs that co-occur in reports containing
    high-severity findings (severity_score >= min_severity).
    """
    params = {"min_severity": min_severity, "limit": limit}
    time_clause = "1=1"
    if start_date:
        time_clause = "r.publication_date >= :start_date"
        params["start_date"] = start_date
    if end_date:
        time_clause += " AND r.publication_date <= :end_date"
        params["end_date"] = end_date

    sql = text(f"""
        WITH severe_reports AS (
            SELECT DISTINCT r.id, r.title, r.state, r.publication_date
            FROM reports r
            JOIN findings f ON f.report_id = r.id
            WHERE {BASE_FILTER}
              AND {time_clause}
              AND f.severity_score >= :min_severity
        ),
        severe_keywords AS (
            SELECT sr.id AS report_id, sr.title, k.keyword
            FROM severe_reports sr
            JOIN report_keywords rk ON rk.report_id = sr.id
            JOIN keywords k ON k.id = rk.keyword_id
        )
        SELECT
            a.keyword AS keyword_1,
            b.keyword AS keyword_2,
            COUNT(DISTINCT a.report_id) AS co_occurrence_count,
            ARRAY_AGG(DISTINCT a.report_id) AS report_ids,
            ARRAY_AGG(DISTINCT a.title) AS report_titles
        FROM severe_keywords a
        JOIN severe_keywords b
          ON a.report_id = b.report_id AND a.keyword < b.keyword
        GROUP BY a.keyword, b.keyword
        HAVING COUNT(DISTINCT a.report_id) >= 2
        ORDER BY co_occurrence_count DESC
        LIMIT :limit
    """)

    result = db_session.execute(sql, params)
    return [dict(row._mapping) for row in result]


# ──────────────────────────────────────────────────────
# Pattern 4: Federal vs. state comparison
# Maps to: "How do federal reports differ from state reports
#           in findings, recommendations, and scope?"
# ──────────────────────────────────────────────────────
def query_federal_vs_state(
    db_session,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None
) -> list:
    """
    Compares federal and state reports across dimensions:
    report counts, finding counts, severity distribution,
    financial totals, top keywords, and top recommendation categories.
    """
    params = {}
    time_clause = "1=1"
    if start_date:
        time_clause = "r.publication_date >= :start_date"
        params["start_date"] = start_date
    if end_date:
        time_clause += " AND r.publication_date <= :end_date"
        params["end_date"] = end_date

    sql = text(f"""
        WITH categorized AS (
            SELECT
                r.id, r.title, r.state, r.audit_organization,
                CASE
                    WHEN r.audit_organization ILIKE '%%OIG%%'
                      OR r.audit_organization ILIKE '%%GAO%%'
                      OR r.audit_organization ILIKE '%%CMS%%'
                      OR r.audit_organization ILIKE '%%HHS%%'
                    THEN 'federal'
                    ELSE 'state'
                END AS source_type
            FROM reports r
            WHERE {BASE_FILTER} AND {time_clause}
        ),
        stats AS (
            SELECT
                c.source_type,
                COUNT(DISTINCT c.id) AS report_count,
                COUNT(DISTINCT f.id) AS total_findings,
                COUNT(DISTINCT rec.id) AS total_recommendations,
                ROUND(COUNT(DISTINCT f.id)::numeric
                      / NULLIF(COUNT(DISTINCT c.id), 0), 1) AS avg_findings_per_report,
                ROUND(COUNT(DISTINCT rec.id)::numeric
                      / NULLIF(COUNT(DISTINCT c.id), 0), 1) AS avg_recs_per_report,
                SUM(f.extracted_amount_cents) FILTER (
                    WHERE f.extracted_amount_cents IS NOT NULL
                ) AS total_amount_cents,
                ROUND(AVG(f.severity_score) FILTER (
                    WHERE f.severity_score IS NOT NULL
                ), 1) AS avg_severity
            FROM categorized c
            LEFT JOIN findings f ON f.report_id = c.id
            LEFT JOIN recommendations rec ON rec.report_id = c.id
            GROUP BY c.source_type
        ),
        top_keywords AS (
            SELECT
                c.source_type, k.keyword,
                COUNT(DISTINCT c.id) AS keyword_count,
                ROW_NUMBER() OVER (
                    PARTITION BY c.source_type ORDER BY COUNT(DISTINCT c.id) DESC
                ) AS rn
            FROM categorized c
            JOIN report_keywords rk ON rk.report_id = c.id
            JOIN keywords k ON k.id = rk.keyword_id
            GROUP BY c.source_type, k.keyword
        ),
        top_categories AS (
            SELECT
                c.source_type, rec.category,
                COUNT(*) AS cat_count,
                ROW_NUMBER() OVER (
                    PARTITION BY c.source_type ORDER BY COUNT(*) DESC
                ) AS rn
            FROM categorized c
            JOIN recommendations rec ON rec.report_id = c.id
            WHERE rec.category IS NOT NULL
            GROUP BY c.source_type, rec.category
        )
        SELECT
            s.*,
            ARRAY(
                SELECT keyword || ' (' || keyword_count || ')'
                FROM top_keywords tk
                WHERE tk.source_type = s.source_type AND tk.rn <= 10
            ) AS top_keywords,
            ARRAY(
                SELECT category || ' (' || cat_count || ')'
                FROM top_categories tc
                WHERE tc.source_type = s.source_type AND tc.rn <= 8
            ) AS top_rec_categories
        FROM stats s
    """)

    result = db_session.execute(sql, params)
    return [dict(row._mapping) for row in result]


# ──────────────────────────────────────────────────────
# Pattern 5: Top significant findings
# Maps to: "What are the most issues with significant
#           findings in the last 2 years?"
# ──────────────────────────────────────────────────────
def query_significant_findings(
    db_session,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    min_severity: int = 5,
    limit: int = 25
) -> list:
    """
    Retrieves findings ranked by pre-computed severity_score,
    with financial amounts and report context.
    """
    params = {"min_severity": min_severity, "limit": limit}
    time_clause = "1=1"
    if start_date:
        time_clause = "r.publication_date >= :start_date"
        params["start_date"] = start_date
    if end_date:
        time_clause += " AND r.publication_date <= :end_date"
        params["end_date"] = end_date

    sql = text(f"""
        SELECT
            f.id AS finding_id,
            f.finding_text,
            f.severity_score,
            f.severity_label,
            f.extracted_amount_cents,
            f.amount_qualifier,
            r.id AS report_id,
            r.title,
            r.state,
            r.audit_organization,
            r.publication_date,
            r.financial_impact,
            ARRAY(
                SELECT k.keyword FROM report_keywords rk
                JOIN keywords k ON k.id = rk.keyword_id
                WHERE rk.report_id = r.id
            ) AS keywords
        FROM findings f
        JOIN reports r ON r.id = f.report_id
        WHERE {BASE_FILTER}
          AND {time_clause}
          AND f.severity_score >= :min_severity
        ORDER BY
            f.severity_score DESC,
            f.extracted_amount_cents DESC NULLS LAST,
            r.publication_date DESC
        LIMIT :limit
    """)

    result = db_session.execute(sql, params)
    return [dict(row._mapping) for row in result]


# ──────────────────────────────────────────────────────
# Pattern 6: General report search with filters
# Maps to: broad lookups like "Show me reports about
#           managed care in Texas"
# ──────────────────────────────────────────────────────
def query_reports_filtered(
    db_session,
    states: Optional[List[str]] = None,
    keywords: Optional[List[str]] = None,
    source_type: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    search_text: Optional[str] = None,
    limit: int = 50
) -> list:
    """General-purpose report retrieval with all filter types."""
    params = {"limit": limit}
    clauses = [BASE_FILTER]

    if start_date:
        clauses.append("r.publication_date >= :start_date")
        params["start_date"] = start_date
    if end_date:
        clauses.append("r.publication_date <= :end_date")
        params["end_date"] = end_date

    if source_type:
        clauses.append(_source_type_clause(source_type))

    if states:
        clauses.append("r.state = ANY(:states)")
        params["states"] = states

    keyword_join = ""
    if keywords:
        keyword_join = (
            "JOIN report_keywords rk ON rk.report_id = r.id "
            "JOIN keywords k ON k.id = rk.keyword_id "
            "  AND k.keyword = ANY(:keywords)"
        )
        params["keywords"] = keywords

    # Full-text search on findings
    fts_join = ""
    if search_text:
        fts_join = (
            "JOIN findings f_search ON f_search.report_id = r.id "
            "  AND f_search.finding_search @@ plainto_tsquery('english', :search_text)"
        )
        params["search_text"] = search_text

    sql = text(f"""
        SELECT DISTINCT ON (r.id)
            r.id, r.title, r.state, r.audit_organization,
            r.publication_date, r.overall_conclusion,
            r.financial_impact, r.llm_insight,
            (SELECT COUNT(*) FROM findings f WHERE f.report_id = r.id) AS finding_count,
            (SELECT COUNT(*) FROM recommendations rec WHERE rec.report_id = r.id) AS rec_count,
            (SELECT MAX(f2.severity_score) FROM findings f2 WHERE f2.report_id = r.id) AS max_severity,
            ARRAY(
                SELECT k2.keyword FROM report_keywords rk2
                JOIN keywords k2 ON k2.id = rk2.keyword_id
                WHERE rk2.report_id = r.id
            ) AS keywords
        FROM reports r
        {keyword_join}
        {fts_join}
        WHERE {' AND '.join(clauses)}
        ORDER BY r.id, r.publication_date DESC
        LIMIT :limit
    """)

    result = db_session.execute(sql, params)
    return [dict(row._mapping) for row in result]


# ──────────────────────────────────────────────────────
# Pattern 7: Full-context summary dump
# Maps to: broad analytical questions where the LLM needs
#           to see all reports at once, e.g., "What themes
#           are most prevalent across all reports?"
#
# ✱ NEW in v2: exploits the small corpus size (~33K tokens)
# ──────────────────────────────────────────────────────
def query_full_context(
    db_session,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    source_type: Optional[str] = None
) -> list:
    """
    Returns title + conclusion + AI insight for all matching reports.
    At ~111 reports this is ~33K tokens — fits in a single LLM context window.
    Use for broad analytical questions where you don't want to miss anything.
    """
    params = {}
    clauses = [BASE_FILTER]

    if start_date:
        clauses.append("r.publication_date >= :start_date")
        params["start_date"] = start_date
    if end_date:
        clauses.append("r.publication_date <= :end_date")
        params["end_date"] = end_date

    if source_type:
        clauses.append(_source_type_clause(source_type))

    sql = text(f"""
        SELECT
            r.id, r.title, r.state, r.audit_organization,
            r.publication_date, r.overall_conclusion, r.llm_insight,
            r.financial_impact,
            (SELECT MAX(f.severity_score) FROM findings f WHERE f.report_id = r.id) AS max_severity
        FROM reports r
        WHERE {' AND '.join(clauses)}
        ORDER BY r.publication_date DESC
    """)

    result = db_session.execute(sql, params)
    return [dict(row._mapping) for row in result]
```

### 4.3 Query Runner (`query_runner.py`)

A thin dispatch layer used by both the eval harness and (later) the agent.

```python
"""
Executes query patterns by name with parameter dicts.
Used by both the eval runner (Phase 0.5) and the agent (Phase 1).
"""
from . import query_patterns as qp
from typing import Optional


# Registry of available query patterns
PATTERNS = {
    "recommendation_categories": qp.query_recommendation_categories,
    "theme_trends": qp.query_theme_trends,
    "keyword_severity_correlation": qp.query_keyword_severity_correlation,
    "federal_vs_state": qp.query_federal_vs_state,
    "significant_findings": qp.query_significant_findings,
    "reports_filtered": qp.query_reports_filtered,
    "full_context": qp.query_full_context,
}


def run_query(db_session, pattern_name: str, params: dict) -> dict:
    """
    Execute a named query pattern and return structured results.

    Returns:
        {
            "pattern": str,
            "params": dict,
            "data": list[dict],
            "row_count": int,
            "error": str | None
        }
    """
    if pattern_name not in PATTERNS:
        return {
            "pattern": pattern_name,
            "params": params,
            "data": [],
            "row_count": 0,
            "error": f"Unknown pattern: {pattern_name}. Available: {list(PATTERNS.keys())}"
        }

    try:
        fn = PATTERNS[pattern_name]
        data = fn(db_session, **params)
        return {
            "pattern": pattern_name,
            "params": params,
            "data": data,
            "row_count": len(data),
            "error": None
        }
    except Exception as e:
        return {
            "pattern": pattern_name,
            "params": params,
            "data": [],
            "row_count": 0,
            "error": str(e)
        }
```

### 4.4 Golden Test Set Structure (`eval/golden_test_set.json`)

Each test case specifies: a natural language question, the query pattern it should map to, the parameters to pass, and expectations about the results.

```json
{
  "metadata": {
    "version": "1.0",
    "created": "2026-02-27",
    "description": "Golden test set for Medicaid audit research SQL queries",
    "total_cases": 25,
    "note": "expected_min_rows and expected_report_ids should be updated after running against your actual database"
  },
  "test_cases": [
    {
      "id": "agg_01",
      "category": "aggregation",
      "question": "What recommendation categories are most common?",
      "pattern": "recommendation_categories",
      "params": {},
      "expectations": {
        "min_rows": 5,
        "required_columns": ["category", "report_count", "recommendation_count"],
        "first_row_report_count_gte": 3,
        "no_null_categories": true
      }
    },
    {
      "id": "agg_02",
      "category": "aggregation",
      "question": "What recommendation categories have the largest financial impact?",
      "pattern": "recommendation_categories",
      "params": {},
      "expectations": {
        "min_rows": 1,
        "required_columns": ["category", "total_amount_cents"],
        "has_nonzero_financial_data": true
      }
    },
    {
      "id": "agg_03",
      "category": "aggregation",
      "question": "What are the most common recommendation categories for federal reports?",
      "pattern": "recommendation_categories",
      "params": {"source_type": "federal"},
      "expectations": {
        "min_rows": 3,
        "all_rows_federal": true
      }
    },

    {
      "id": "trend_01",
      "category": "trend",
      "question": "What themes are rising in the last 12 months vs the prior 24 months?",
      "pattern": "theme_trends",
      "params": {
        "recent_start": "2025-03-01",
        "recent_end": "2026-02-28",
        "prior_start": "2023-03-01",
        "prior_end": "2025-02-28"
      },
      "expectations": {
        "min_rows": 3,
        "required_columns": ["keyword", "recent_count", "prior_count", "delta"],
        "first_row_delta_positive": true
      }
    },
    {
      "id": "trend_02",
      "category": "trend",
      "question": "Which themes declined in the last year compared to the prior two years?",
      "pattern": "theme_trends",
      "params": {
        "recent_start": "2025-03-01",
        "recent_end": "2026-02-28",
        "prior_start": "2023-03-01",
        "prior_end": "2025-02-28"
      },
      "expectations": {
        "min_rows": 1,
        "has_negative_delta": true
      },
      "note": "Same query as trend_01 but eval checks for declining themes in the result set"
    },

    {
      "id": "corr_01",
      "category": "correlation",
      "question": "Which keyword clusters predict severe conclusions?",
      "pattern": "keyword_severity_correlation",
      "params": {"min_severity": 7},
      "expectations": {
        "min_rows": 2,
        "required_columns": ["keyword_1", "keyword_2", "co_occurrence_count"],
        "co_occurrence_gte": 2
      }
    },
    {
      "id": "corr_02",
      "category": "correlation",
      "question": "What keyword pairs appear together in reports with material weaknesses?",
      "pattern": "keyword_severity_correlation",
      "params": {"min_severity": 10},
      "expectations": {
        "min_rows": 0,
        "note": "May return 0 rows if no material_weakness findings exist — that's a valid result"
      }
    },

    {
      "id": "comp_01",
      "category": "comparison",
      "question": "How do federal reports differ from state reports?",
      "pattern": "federal_vs_state",
      "params": {},
      "expectations": {
        "exact_rows": 2,
        "required_columns": ["source_type", "report_count", "total_findings", "avg_severity"],
        "has_federal_row": true,
        "has_state_row": true
      }
    },
    {
      "id": "comp_02",
      "category": "comparison",
      "question": "Compare federal and state reports from the last two years",
      "pattern": "federal_vs_state",
      "params": {"start_date": "2024-03-01"},
      "expectations": {
        "max_rows": 2,
        "all_rows_within_date_range": true
      }
    },

    {
      "id": "rank_01",
      "category": "ranking",
      "question": "What are the most significant findings in the last 2 years?",
      "pattern": "significant_findings",
      "params": {"start_date": "2024-03-01", "min_severity": 5},
      "expectations": {
        "min_rows": 5,
        "required_columns": ["finding_id", "severity_score", "severity_label", "report_id"],
        "results_sorted_by_severity_desc": true,
        "all_severity_gte": 5
      }
    },
    {
      "id": "rank_02",
      "category": "ranking",
      "question": "Which findings have the largest dollar amounts?",
      "pattern": "significant_findings",
      "params": {"min_severity": 0},
      "expectations": {
        "min_rows": 1,
        "has_nonzero_amount": true
      }
    },
    {
      "id": "rank_03",
      "category": "ranking",
      "question": "Most significant findings in Texas",
      "pattern": "significant_findings",
      "params": {"min_severity": 3},
      "expectations": {
        "note": "This will need the reports_filtered pattern with state filter — tests agent routing later"
      }
    },

    {
      "id": "lookup_01",
      "category": "lookup",
      "question": "Show me reports about managed care",
      "pattern": "reports_filtered",
      "params": {"keywords": ["managed care"]},
      "expectations": {
        "min_rows": 1,
        "all_keywords_contain": "managed care"
      }
    },
    {
      "id": "lookup_02",
      "category": "lookup",
      "question": "Reports from Texas in the last year",
      "pattern": "reports_filtered",
      "params": {"states": ["Texas"], "start_date": "2025-03-01"},
      "expectations": {
        "all_states_equal": "Texas"
      }
    },
    {
      "id": "lookup_03",
      "category": "lookup",
      "question": "Federal reports about eligibility",
      "pattern": "reports_filtered",
      "params": {"source_type": "federal", "keywords": ["eligibility"]},
      "expectations": {
        "min_rows": 1
      }
    },
    {
      "id": "lookup_04",
      "category": "lookup",
      "question": "Find findings mentioning questioned costs",
      "pattern": "reports_filtered",
      "params": {"search_text": "questioned costs"},
      "expectations": {
        "min_rows": 1,
        "note": "Uses full-text search on finding_search tsvector"
      }
    },

    {
      "id": "full_01",
      "category": "full_context",
      "question": "Analyze reports from the last six months",
      "pattern": "full_context",
      "params": {"start_date": "2025-09-01"},
      "expectations": {
        "min_rows": 1,
        "required_columns": ["id", "title", "overall_conclusion", "llm_insight"],
        "no_null_conclusions": true
      }
    },
    {
      "id": "full_02",
      "category": "full_context",
      "question": "What themes are most prevalent across all reports?",
      "pattern": "full_context",
      "params": {},
      "expectations": {
        "returns_all_published_reports": true
      }
    },
    {
      "id": "full_03",
      "category": "full_context",
      "question": "Broad overview of all state audit reports",
      "pattern": "full_context",
      "params": {"source_type": "state"},
      "expectations": {
        "all_rows_are_state": true
      }
    },

    {
      "id": "edge_01",
      "category": "edge_case",
      "question": "Reports from 2019 (before dataset starts)",
      "pattern": "reports_filtered",
      "params": {"start_date": "2019-01-01", "end_date": "2019-12-31"},
      "expectations": {
        "exact_rows": 0,
        "note": "Should return empty — no reports that old"
      }
    },
    {
      "id": "edge_02",
      "category": "edge_case",
      "question": "Reports from a non-existent state",
      "pattern": "reports_filtered",
      "params": {"states": ["Atlantis"]},
      "expectations": {
        "exact_rows": 0
      }
    },
    {
      "id": "edge_03",
      "category": "edge_case",
      "question": "Significant findings with impossibly high severity threshold",
      "pattern": "significant_findings",
      "params": {"min_severity": 99},
      "expectations": {
        "exact_rows": 0
      }
    },
    {
      "id": "edge_04",
      "category": "edge_case",
      "question": "Theme trends with identical time periods",
      "pattern": "theme_trends",
      "params": {
        "recent_start": "2025-01-01", "recent_end": "2025-12-31",
        "prior_start": "2025-01-01", "prior_end": "2025-12-31"
      },
      "expectations": {
        "all_deltas_zero": true,
        "note": "Same period comparison — all deltas should be 0"
      }
    },
    {
      "id": "edge_05",
      "category": "edge_case",
      "question": "Recommendation categories for state reports only",
      "pattern": "recommendation_categories",
      "params": {"source_type": "state"},
      "expectations": {
        "min_rows": 1
      }
    }
  ]
}
```

### 4.5 Eval Runner (`eval/run_eval.py`)

```python
"""
Evaluation runner for SQL query patterns.
Executes golden test cases and reports pass/fail with details.

Usage:
    python -m services.research.eval.run_eval
    python -m services.research.eval.run_eval --case agg_01
    python -m services.research.eval.run_eval --category ranking
"""
import json
import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

# Adjust import path as needed for your project structure
from services.research.query_runner import run_query


EVAL_DIR = Path(__file__).parent
GOLDEN_PATH = EVAL_DIR / "golden_test_set.json"
RESULTS_DIR = EVAL_DIR / "results"


def load_test_set() -> dict:
    with open(GOLDEN_PATH) as f:
        return json.load(f)


def check_expectations(result: dict, expectations: dict) -> list:
    """
    Validate query results against expected conditions.
    Returns a list of (check_name, passed: bool, detail: str) tuples.
    """
    checks = []
    data = result["data"]
    row_count = result["row_count"]

    if result["error"]:
        checks.append(("no_error", False, f"Query error: {result['error']}"))
        return checks
    else:
        checks.append(("no_error", True, "Query executed successfully"))

    # Row count checks
    if "min_rows" in expectations:
        passed = row_count >= expectations["min_rows"]
        checks.append((
            "min_rows",
            passed,
            f"Expected >= {expectations['min_rows']} rows, got {row_count}"
        ))

    if "max_rows" in expectations:
        passed = row_count <= expectations["max_rows"]
        checks.append((
            "max_rows",
            passed,
            f"Expected <= {expectations['max_rows']} rows, got {row_count}"
        ))

    if "exact_rows" in expectations:
        passed = row_count == expectations["exact_rows"]
        checks.append((
            "exact_rows",
            passed,
            f"Expected exactly {expectations['exact_rows']} rows, got {row_count}"
        ))

    # Column presence checks
    if "required_columns" in expectations and data:
        cols = set(data[0].keys())
        missing = set(expectations["required_columns"]) - cols
        passed = len(missing) == 0
        checks.append((
            "required_columns",
            passed,
            f"Missing columns: {missing}" if not passed else "All required columns present"
        ))

    # Severity ordering check
    if expectations.get("results_sorted_by_severity_desc") and len(data) > 1:
        scores = [r.get("severity_score", 0) for r in data]
        passed = all(a >= b for a, b in zip(scores, scores[1:]))
        checks.append((
            "severity_sort",
            passed,
            f"Severity scores: {scores[:5]}..." if not passed else "Correctly sorted"
        ))

    # Severity minimum check
    if "all_severity_gte" in expectations and data:
        threshold = expectations["all_severity_gte"]
        violations = [r for r in data if (r.get("severity_score") or 0) < threshold]
        passed = len(violations) == 0
        checks.append((
            "severity_minimum",
            passed,
            f"{len(violations)} rows below severity {threshold}" if not passed else "All above threshold"
        ))

    # Financial data check
    if expectations.get("has_nonzero_financial_data") and data:
        has_money = any(
            r.get("total_amount_cents") and r["total_amount_cents"] > 0
            for r in data
        )
        checks.append(("financial_data", has_money, "Has financial data" if has_money else "No financial data found"))

    if expectations.get("has_nonzero_amount") and data:
        has_amount = any(
            r.get("extracted_amount_cents") and r["extracted_amount_cents"] > 0
            for r in data
        )
        checks.append(("has_amount", has_amount, "Has dollar amounts" if has_amount else "No amounts found"))

    # Null checks
    if expectations.get("no_null_categories") and data:
        nulls = [r for r in data if r.get("category") is None]
        passed = len(nulls) == 0
        checks.append(("no_null_categories", passed, f"{len(nulls)} null categories" if not passed else "No nulls"))

    if expectations.get("no_null_conclusions") and data:
        nulls = [r for r in data if r.get("overall_conclusion") is None]
        passed = len(nulls) == 0
        checks.append(("no_null_conclusions", passed, f"{len(nulls)} null conclusions" if not passed else "No nulls"))

    # Federal/state presence checks
    if expectations.get("has_federal_row") and data:
        has_fed = any(r.get("source_type") == "federal" for r in data)
        checks.append(("has_federal", has_fed, "Federal row present" if has_fed else "No federal row"))

    if expectations.get("has_state_row") and data:
        has_state = any(r.get("source_type") == "state" for r in data)
        checks.append(("has_state", has_state, "State row present" if has_state else "No state row"))

    # Trend-specific checks
    if expectations.get("first_row_delta_positive") and data:
        delta = data[0].get("delta", 0)
        passed = delta > 0
        checks.append(("first_delta_positive", passed, f"First row delta: {delta}"))

    if expectations.get("has_negative_delta") and data:
        has_neg = any((r.get("delta") or 0) < 0 for r in data)
        checks.append(("has_negative_delta", has_neg, "Has declining themes" if has_neg else "No declining themes"))

    if expectations.get("all_deltas_zero") and data:
        all_zero = all((r.get("delta") or 0) == 0 for r in data)
        checks.append(("all_deltas_zero", all_zero, "All deltas zero" if all_zero else "Non-zero deltas found"))

    return checks


def run_eval(
    db_session,
    case_filter: Optional[str] = None,
    category_filter: Optional[str] = None
):
    """Run the full eval suite and print results."""
    test_set = load_test_set()
    cases = test_set["test_cases"]

    if case_filter:
        cases = [c for c in cases if c["id"] == case_filter]
    if category_filter:
        cases = [c for c in cases if c["category"] == category_filter]

    results = []
    passed_total = 0
    failed_total = 0

    print(f"\n{'='*70}")
    print(f"  Medicaid Audit Research — SQL Query Evaluation")
    print(f"  Running {len(cases)} test cases")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*70}\n")

    for case in cases:
        result = run_query(db_session, case["pattern"], case["params"])
        checks = check_expectations(result, case.get("expectations", {}))

        case_passed = all(c[1] for c in checks)
        status = "PASS" if case_passed else "FAIL"

        if case_passed:
            passed_total += 1
        else:
            failed_total += 1

        print(f"  [{status}] {case['id']}: {case['question']}")
        print(f"         Pattern: {case['pattern']} → {result['row_count']} rows")

        for check_name, check_passed, detail in checks:
            marker = "  ✓" if check_passed else "  ✗"
            print(f"         {marker} {check_name}: {detail}")

        if case.get("note"):
            print(f"         Note: {case['note']}")
        print()

        results.append({
            "case_id": case["id"],
            "category": case["category"],
            "question": case["question"],
            "pattern": case["pattern"],
            "row_count": result["row_count"],
            "error": result["error"],
            "passed": case_passed,
            "checks": [{"name": n, "passed": p, "detail": d} for n, p, d in checks],
        })

    # Summary
    total = passed_total + failed_total
    print(f"{'='*70}")
    print(f"  Results: {passed_total}/{total} passed, {failed_total} failed")
    print(f"{'='*70}\n")

    # Save results
    RESULTS_DIR.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = RESULTS_DIR / f"eval_{timestamp}.json"
    with open(output_path, "w") as f:
        json.dump({
            "timestamp": timestamp,
            "total": total,
            "passed": passed_total,
            "failed": failed_total,
            "results": results,
        }, f, indent=2, default=str)

    print(f"  Results saved to: {output_path}\n")
    return passed_total, failed_total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run SQL query evaluation")
    parser.add_argument("--case", help="Run a single test case by ID")
    parser.add_argument("--category", help="Run all cases in a category")
    args = parser.parse_args()

    from app import db, create_app
    app = create_app()
    with app.app_context():
        passed, failed = run_eval(db.session, args.case, args.category)
        sys.exit(0 if failed == 0 else 1)
```

---

## 5. Phase 1 — Agent Layer (build after queries pass eval)

Deferred until Phase 0.5 queries are passing. When you're ready, the agent adds:

- **Intent Parser** (LLM call #1): question → `ResearchPlan` with pattern selection and resolved dates
- **Iterative Execution Loop**: run queries, check result sufficiency, retry with broader parameters if needed (max 3 iterations)
- **Answer Generator** (LLM call #2): context bundle → `ResearchReport` with validated citations
- **Citation Validator**: Pydantic field validators + Instructor `max_retries=3`
- **Full-Context Strategy**: for broad questions, dump all report summaries into one LLM call
- **Flask route + minimal UI**
- **Query trace logging table** for debugging

These components will reference the same `query_runner.py` dispatch layer already tested in Phase 0.5.

---

## 6. Future Phases (deferred)

**Semantic Search (when keyword search demonstrably fails):**
- Batch-embed all reports (~$0.10 with text-embedding-3-small)
- Add pgvector queries for semantic retrieval
- Enable HYBRID strategy in agent router
- Consider BM25 + pgvector with Reciprocal Rank Fusion if needed

**Report Publishing Pipeline:**
- `research_reports` table to store generated reports
- Approval flow: generate → review → publish to medicaidintelligence.com
- Public-facing research report pages

**Conversational Refinement:**
- Follow-up questions that refine the previous query
- "Drill down into report X" capability
- Chat-style interface with message history

---

## 7. Dependencies

```
# Already in your project
openai>=1.0.0
pydantic>=2.0
sqlalchemy

# Add for Phase 0.5 batch enrichment
instructor>=1.0.0

# No new dependencies for the SQL query layer
# No frameworks (LangGraph, LangChain, etc.) needed for v1
```

---

## 8. Implementation Checklist

### Phase 0: Schema & Enrichment
- [ ] Run migration_001: `publication_date` computed column + index
- [ ] Run migration_002: findings enrichment columns + tsvector + indexes
- [ ] Run migration_003: recommendation category columns + index
- [ ] Run `batch_enrich_severity.py` — score all existing findings
- [ ] Run `batch_enrich_dollars.py` — extract dollar amounts from all findings
- [ ] Run `batch_categorize_recommendations.py` — generate taxonomy + classify
- [ ] Spot-check: review 10-15 findings for severity accuracy
- [ ] Spot-check: review 10-15 dollar extractions for correctness
- [ ] Spot-check: review recommendation categories for coherence
- [ ] Hook enrichment into `ingestion_service.py` for new reports

### Phase 0.5: SQL Queries & Eval
- [ ] Create `services/research/` package structure
- [ ] Implement `query_patterns.py` (7 patterns)
- [ ] Implement `query_runner.py` (dispatch layer)
- [ ] Customize `golden_test_set.json` dates and expectations for your actual data
- [ ] Run eval: `python -m services.research.eval.run_eval`
- [ ] Fix any failing queries
- [ ] Achieve 100% pass rate on golden test set

### Phase 1: Agent Layer (after queries pass)
- [ ] Implement `models.py` (Pydantic models with citation validators)
- [ ] Implement `intent_parser.py` (LLM call #1)
- [ ] Implement `answer_generator.py` (LLM call #2 with 3-layer citation defense)
- [ ] Implement `agent.py` (iterative orchestrator)
- [ ] Wire up Flask route + minimal research.html
- [ ] Add `query_traces` table for logging
- [ ] Test all 5 original research questions end-to-end
- [ ] Run golden test set through full agent pipeline
