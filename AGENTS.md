# Repository agent instructions

## Report PDF assets

- Treat `reports.source_uid` as the durable logical report identity.
- Resolve source files through `python -m scripts.pdf_assets locate`; never infer a
  report/file relationship from a filename or directory name.
- Treat exact raw SHA-256 as the physical file identity. Extracted-text SHA-256 is a
  duplicate/version signal, not a storage key.
- Do not write directly to `storage/assets/`. Use `services.pdf_assets` so signature,
  parser, hash, size, and atomic-write checks are enforced.
- Do not delete or replace an original asset. Register a new version and retain the
  superseded link.
- Run reconciliation in dry-run mode first. Apply only a reviewed run UID, and run
  `python -m scripts.pdf_assets verify --all-reports` afterward.
- Research derivatives must record the report source UID, source asset UID, source
  raw SHA-256, converter/recipe version, and page or block provenance.

The full design and migration sequence are in
`docs/pdf_asset_foundation_plan.md`.
