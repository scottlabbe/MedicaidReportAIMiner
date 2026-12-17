# PDF Recovery Next Steps

Updated: 2026-11-16  
Authoritative visible-report verification run: `35bfecb0-9425-4600-b4d4-d127f1e5f69b`  
Authoritative all-report audit run: `1cd5a015-dc90-4b6e-a1ee-83466f81392b`

## Current position

- 209 report rows are in the database: 178 visible and 31 hidden/excluded.
- All 178 visible reports have a verified primary PDF link. The visible recovery
  queue is empty.
- 200 reports have a verified primary PDF link in total.
- Nine hidden/excluded reports remain physically unresolved. Per the reviewed
  recovery policy, they require no more PDF work unless a person deliberately
  reopens them.
- The current machine-readable queues are
  `exports/pdf-missing-visible-2026-11-16.csv` and
  `exports/pdf-missing-all-2026-11-16.csv`.

The unresolved set is explicit rather than hidden in folders:

| Queue | Report IDs | Count |
| --- | --- | ---: |
| Visible reports requiring PDF work | None | 0 |
| Hidden/excluded unresolved records; do not work unless reopened | 26, 68, 82, 94, 117, 185, 192, 193, 194 | 9 |

## Manual work that remains

No manual PDF search is required for visible reports.

Report 64 was confirmed as the same November 2023 Maryland source document already
registered for report 101, so both logical reports correctly share one immutable
asset. Report 84 was recovered from Maryland's stable DLS archive as
`MCPA-MCO23.pdf`; the current OLA API URL stored on the historical record had
drifted to an unrelated report. The archived PDF exactly matches report 84's
historical raw SHA-256 and its rendered title page.

If a hidden report is intentionally restored to visible status later, treat that
as a new reviewed lifecycle decision and regenerate the visible missing queue. Do
not let a general recovery job silently reopen hidden rows.

## Reviewed recovery batch

The edited review CSV had SHA-256
`5382cfb9ab7a0aef5c398ac24608eb2f04f1808a684e22956f3b51eab70cc889`.

- Exact-hash apply run `589b31c9-ae68-48bb-a1b2-111f316a8f27` linked reports
  48, 77, 78, 85, and 114.
- Reviewed local-source runs linked reports 6, 81, 215, and 216:
  `0585bdbc-9ba1-4cb3-8c86-eef09ca001cf`,
  `59607262-0d33-4749-98df-9ce837ae7648`,
  `26ce9e4f-b9d0-46c3-a217-cda709aba095`, and
  `28fce586-cd49-4a68-931c-fd3b803151b8`.
- Run `d150e12b-00d3-439e-a040-87058c9ee96b` linked report 64 to the existing
  verified Maryland asset.
- Run `f37a7fd8-c015-49c1-9bbe-127463981e6f` registered the exact historical
  Maryland PDF for report 84.
- Run `c94f34ba-487e-4593-8db1-269e083d6c29` replaced report 84's drifted OLA
  API URL with the verified official DLS archive URL while retaining the same
  exact-hash asset.
- Visibility run `e9bbca91-83ba-433d-96da-a5d55a5b7f9c` excluded reports 82,
  185, 192, 193, and 194. Reports 26, 68, 94, and 117 were already hidden and
  were left unchanged.

## Safe registration workflow

Put a manually downloaded candidate anywhere inside the project except
`storage/assets/`; `storage/recovery/inbox/` is the recommended inbox. Then create
an immutable proposal:

```bash
python -m scripts.review_pdf_sources propose-local \
  --report-id <report-id> \
  --path storage/recovery/inbox/<candidate>.pdf \
  --source-url <corrected-official-url-if-the-stored-url-drifted>
```

Omit `--source-url` when the stored source URL is still authoritative. When it is
provided, the immutable proposal records the old and new URLs and apply updates the
report and active asset link only if the reviewed report state is unchanged.

Inspect:

- `storage/reconciliation/runs/<run-uid>/source-review-proposals.jsonl`
- `storage/reconciliation/runs/<run-uid>/title-pages/`

If the proposal says `manual_review`, compare the rendered title page, report
number, publisher, date, and official source. If identity is confirmed, create a
new immutable proposal (do not edit the old one):

```bash
python -m scripts.review_pdf_sources propose-local \
  --report-id <report-id> \
  --path storage/recovery/inbox/<candidate>.pdf \
  --confirm-identity \
  --reviewed-by "$USER"
```

Apply only the reviewed run and verify all reports:

```bash
python -m scripts.review_pdf_sources apply --run-uid <reviewed-run-uid>
python -m scripts.pdf_assets verify --all-reports
```

Refresh the human/agent work queue after every applied batch:

```bash
python -m scripts.pdf_assets missing --visible-only --format csv \
  --output exports/pdf-missing-visible-current.csv
python -m scripts.pdf_assets missing --all-reports --format csv \
  --output exports/pdf-missing-all-current.csv
```

## Lifecycle and duplicate decisions

- Hidden and excluded reports are intentionally outside the active PDF recovery
  queue. Their unresolved states remain in the all-report export for auditability.
- Report 82 is excluded because its source document is not publicly available.
- Reports 185, 192, 193, and 194 are excluded by the reviewed CSV decision.
- Reports 26, 68, 94, and 117 retain their existing hidden state.
- Never replace or delete an older original. A newer official PDF is a new physical
  asset and the prior link is retained as superseded provenance.

## Completion test

The active recovery phase is complete:

1. every visible report has a verified primary asset;
2. every unresolved report has a deliberately reviewed hidden/excluded lifecycle
   decision;
3. `python -m scripts.pdf_assets locate` resolves linked reports by `source_uid` or
   report ID;
4. visible verification run `35bfecb0-9425-4600-b4d4-d127f1e5f69b` passed with
   178 verified assets and zero unresolved reports; and
5. all-report audit run `1cd5a015-dc90-4b6e-a1ee-83466f81392b` retains the nine
   hidden unresolved rows for traceability rather than treating them as active
   work.
