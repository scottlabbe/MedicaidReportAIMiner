# The website can now use one canonical publisher identity per report

**Front-end implementation handoff**  
**Database state verified:** November 2, 2026 (America/Chicago)

## Executive summary

- Replace public uses of `reports.audit_organization` as the publisher label with the canonical publisher joined through `reports.publisher_key`.
- Use `publishers.key` as the stable filter and URL value, and `publishers.display_name` as the visible label. Do not derive or normalize publisher names in the browser.
- The current database has 209 reports. Of those, 204 have canonical publishers. All 190 active, non-hidden reports are normalized, so there are no unresolved public records.
- The normalized data uses 34 publisher identities overall and 33 among currently public reports. The five unresolved records are incomplete, hidden, and quarantined.
- `audit_organization` is still valid data, but it means the organization that performed the audit. It is not always the publisher. Report 179 is the clearest example: the auditor is Sikich CPA LLC, while the canonical publisher is the Illinois Office of the Auditor General.

## Required field contract

The public website should treat these fields as follows:

| Purpose | Database field | Front-end behavior |
| --- | --- | --- |
| Stable identity, URL, and filter value | `reports.publisher_key` / `publishers.key` | Use this value in links, query parameters, selected filter state, analytics, and equality checks. |
| Visible publisher label | `publishers.display_name` | Display this value on report cards, lists, detail pages, search results, and filter options. |
| Optional publisher geography | `publishers.jurisdiction_code` | May be used for grouping, but it can legitimately be `NULL` for private publishers. |
| Raw publishing evidence | `reports.publisher_name_raw` | Do not display as the canonical label. Keep for administration and review. |
| Audit performer | `reports.audit_organization` | Display only where the site explicitly means “Auditor” or “Audit organization.” Do not label it “Publisher.” |

Recommended API shape:

```json
{
  "publisher": {
    "key": "hhs-oig",
    "name": "U.S. Department of Health and Human Services, Office of Inspector General",
    "jurisdictionCode": "US"
  }
}
```

If changing the response shape is disruptive, the equivalent flat fields are acceptable: `publisherKey`, `publisherName`, and `publisherJurisdictionCode`. The important requirement is that the key comes from `publishers.key` and the name comes from `publishers.display_name`.

## Recommended database query

```sql
SELECT
    r.*,
    p.display_name AS publisher_name,
    p.jurisdiction_code AS publisher_jurisdiction_code
FROM reports AS r
LEFT JOIN publishers AS p
    ON p.key = r.publisher_key
WHERE COALESCE(r.hidden, FALSE) = FALSE
  AND COALESCE(r.lifecycle_status, 'active') = 'active';
```

Keep the `LEFT JOIN` so an unexpected missing assignment is visible as a data-quality issue instead of silently removing the report. For a missing canonical publisher, omit the publisher label or show a neutral “Publisher pending” state and log the condition. Do not silently substitute `audit_organization`, because the auditor and publisher can be different.

For the publisher filter, return only publishers attached to the current result population. Use the canonical key as the option value and display name as the option label:

```sql
SELECT
    p.key,
    p.display_name,
    COUNT(*) AS report_count
FROM reports AS r
JOIN publishers AS p
    ON p.key = r.publisher_key
WHERE COALESCE(r.hidden, FALSE) = FALSE
  AND COALESCE(r.lifecycle_status, 'active') = 'active'
GROUP BY p.key, p.display_name
ORDER BY p.display_name;
```

## Website changes

1. Report cards, tables, search results, detail pages, and metadata should render `publisher.name`.
2. Publisher filter options should use `{ value: publisher.key, label: publisher.name }`.
3. Publisher URLs and query parameters should use the key, for example `?publisher=hhs-oig`, not the display name.
4. Sorting by publisher should use `publishers.display_name`.
5. Search may match both the canonical publisher name and the raw audit organization, but results should always render the canonical publisher name.
6. A private publisher with a null jurisdiction is valid. Do not hide it, label it “Unknown,” or require a state/federal code.
7. Internal review screens may continue to show `audit_organization` because the raw audit performer is useful evidence there.

If the server-rendered pages in this repository are part of the public website, the current raw-label uses that need attention are [`templates/reports.html`](../templates/reports.html), [`templates/report_detail.html`](../templates/report_detail.html), and [`templates/dashboard.html`](../templates/dashboard.html). Raw audit-organization uses in review and evidence screens should not be replaced automatically.

## Complete current replacement map

This table is the QA and legacy-compatibility map for every old `audit_organization` value currently attached to a normalized report. The application should still read canonical values from the database rather than hardcoding this table.

| Old value(s) | Canonical key | New website label | Active public reports |
| --- | --- | --- | ---: |
| Accuity LLP | `accuity` | Accuity LLP | 0 |
| Arizona Auditor General | `arizona-auditor-general` | Arizona Auditor General | 1 |
| California State Auditor | `california-state-auditor` | California State Auditor | 6 |
| Centers for Medicare & Medicaid Services<br>Centers for Medicare and Medicaid Services | `cms` | Centers for Medicare & Medicaid Services | 8 |
| Colorado Office of the State Auditor | `colorado-state-auditor` | Colorado Office of the State Auditor | 2 |
| Florida Auditor General | `florida-auditor-general` | Florida Auditor General | 2 |
| Illinois Office of the Auditor General<br>Office of the Auditor General, Illinois<br>Sikich CPA LLC | `illinois-auditor-general` | Illinois Office of the Auditor General | 4 |
| Kansas Office of the Medicaid Inspector General | `kansas-medicaid-inspector-general` | Kansas Office of the Medicaid Inspector General | 2 |
| Kentucky Auditor of Public Accounts | `kentucky-auditor-public-accounts` | Kentucky Auditor of Public Accounts | 1 |
| Louisiana Legislative Auditor | `louisiana-legislative-auditor` | Louisiana Legislative Auditor | 7 |
| Maryland Office of Legislative Audits | `maryland-legislative-audits` | Maryland Office of Legislative Audits | 4 |
| Massachusetts Office of the State Auditor | `massachusetts-state-auditor` | Massachusetts Office of the State Auditor | 7 |
| Michigan Office of the Auditor General<br>State of Michigan Auditor General | `michigan-auditor-general` | Michigan Office of the Auditor General | 9 |
| Missouri State Auditor | `missouri-state-auditor` | Missouri State Auditor | 2 |
| Myers and Stauffer LC | `myers-and-stauffer` | Myers and Stauffer LC | 1 |
| Nebraska Auditor of Public Accounts | `nebraska-auditor-public-accounts` | Nebraska Auditor of Public Accounts | 2 |
| Nevada Legislative Auditor | `nevada-legislative-auditor` | Nevada Legislative Auditor | 1 |
| New Jersey Office of the State Auditor | `new-jersey-state-auditor` | New Jersey Office of the State Auditor | 1 |
| North Carolina Office of the State Auditor | `north-carolina-state-auditor` | North Carolina Office of the State Auditor | 2 |
| North Dakota Office of the State Auditor | `north-dakota-state-auditor` | North Dakota Office of the State Auditor | 1 |
| Office of the Legislative Auditor, Minnesota | `minnesota-legislative-auditor` | Office of the Legislative Auditor, Minnesota | 1 |
| Office of the New York State Comptroller<br>Office of the New York State Comptroller Division of State Government Accountability<br>Office of the New York State Comptroller, Division of State Government Accountability | `new-york-state-comptroller` | Office of the New York State Comptroller, Division of State Government Accountability | 12 |
| Office of the Washington State Auditor | `washington-state-auditor` | Office of the Washington State Auditor | 4 |
| Auditor of State of Ohio<br>Medicaid Contract Audit, Ohio Auditor of State<br>Ohio Auditor of State | `ohio-auditor-state` | Ohio Auditor of State | 13 |
| Oregon Secretary of State Audits Division<br>Oregon Secretary of State, Audits Division | `oregon-audits-division` | Oregon Secretary of State, Audits Division | 5 |
| Pennsylvania Department of the Auditor General | `pennsylvania-auditor-general` | Pennsylvania Department of the Auditor General | 1 |
| Rhode Island Office of the Auditor General | `rhode-island-auditor-general` | Rhode Island Office of the Auditor General | 1 |
| Comptroller of the Treasury, Division of State Audit (State of Tennessee)<br>Tennessee Comptroller of the Treasury, Division of State Audit | `tennessee-state-audit` | Tennessee Comptroller of the Treasury, Division of State Audit | 1 |
| Texas Health and Human Services Commission Office of Inspector General<br>Texas Health and Human Services Office of Inspector General<br>Texas Health and Human Services Office of Inspector General Audit and Inspections Division | `texas-hhsc-oig` | Texas Health and Human Services Commission Office of Inspector General | 16 |
| Texas State Auditor's Office | `texas-state-auditor` | Texas State Auditor's Office | 7 |
| Department of Health and Human Services Office of Inspector General Office of Audit Services<br>Department of Health and Human Services, Office of Inspector General, Office of Audit Services<br>Office of Inspector General, Department of Health and Human Services<br>Office of Inspector General, U.S. Department of Health and Human Services<br>U.S. Department of Health and Human Services Office of Inspector General<br>U.S. Department of Health and Human Services, Office of Inspector General<br>U.S. Department of Health and Human Services, Office of Inspector General, Office of Audit Services<br>United States Department of Health and Human Services Office of Inspector General Office of Audit Services | `hhs-oig` | U.S. Department of Health and Human Services, Office of Inspector General | 59 |
| U.S. Government Accountability Office | `gao` | U.S. Government Accountability Office | 5 |
| Utah Office of the Legislative Auditor General | `utah-legislative-auditor-general` | Utah Office of the Legislative Auditor General | 1 |
| Virginia Auditor of Public Accounts | `virginia-auditor-public-accounts` | Virginia Auditor of Public Accounts | 1 |

The active-report counts in the table sum to 190. Across all normalized records, the map covers 53 distinct old values and 34 canonical publisher keys.

## Legacy links and saved filters

If the existing site puts a publisher name in the URL, continue accepting the exact old values in the table above for a transition period, resolve them to the canonical key, and redirect or rewrite the URL to the canonical form. Do not use display names as permanent identifiers.

The `publisher_aliases` table contains 54 reviewed name aliases, but it is not a complete redirect table for raw auditors. Manual decisions can intentionally map an auditor to a different publisher, as with Sikich CPA LLC. The current replacement map above is therefore the correct compatibility source for old website values; the canonical database join is the correct source for normal rendering.

## Acceptance checks

- A query for active, non-hidden reports returns 190 rows, and none has a null `publisher_key` or null joined publisher name.
- The publisher filter shows 33 options for the current public population; it does not show Accuity LLP because its only report is excluded and hidden.
- Report 170 displays **Myers and Stauffer LC**.
- Report 179 displays **Illinois Office of the Auditor General**, not Sikich CPA LLC.
- Report 184 remains absent from the public site. If it is restored later, it displays **Accuity LLP**.
- Report 190 displays **Centers for Medicare & Medicaid Services**.
- The eight historical HHS OIG label variants render as one label and filter under `hhs-oig`.
- The two CMS spellings render as one label and filter under `cms`.
- The five incomplete records—117, 175, 191, 212, and 213—remain hidden and do not create an “Unknown” publisher option.
- No public component labeled “Publisher” renders `audit_organization`.
- Canonical publisher links and saved filters use stable keys rather than labels.

## Sources and reproducibility

- [Canonical registry](../services/publisher/registry_v1.yaml)
- [Database model](../models.py) (`Publisher`, `PublisherAlias`, and the publisher fields on `Report`)
- [Database migration](../migrations/add_publisher_model.py)
- [Repeatable normalization command](../scripts/normalize_publishers.py)
- [Last normalization evidence](../exports/publisher-normalization.json)

The normalization process is repeatable and preserves `reports.audit_organization`; future registry additions can be dry-run, reviewed, and applied without changing this front-end contract.
