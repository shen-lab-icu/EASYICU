# Expert review of ICU concept definitions

- Open [CONCEPT_EXPERT_REVIEW.csv](CONCEPT_EXPERT_REVIEW.csv) as a UTF-8 comma-delimited file with quoted fields.
- Review each `definition_id@version` at `8b66f486b` against the clinical definition, citation, and listed databases. `TODO` marks missing definition text.
- `databases` lists registered schema mappings and fully derivable outputs. A blank `reference` means the registry and lane D supplied no citation.
- Lane D evidence comes from `laneD/codex_ldd1ledger4/D4_LEDGER4.md`. Resolve evidence paths from the lane workspace.
- Mixed grades prioritize `MISMATCH` first, then `DD`, then `ALIGNED`. Provisional comparisons use the last landed default grade. `NOT_REVIEWED` covers missing grades, including NOREF and guard dispositions.
- `DD` means definition difference. Follow `def_diff_link` for the rationale and check the database and comparison scope in `dd_reason`.
- Add the database, clinical concern, and supporting citation in `expert_comment`. Keep patient details out of the file.
- Set `expert_verdict` to `ACCEPT`, `REVISE`, or `DEFER`. Keep both expert fields blank until review and return the quoted UTF-8 CSV with all columns intact.
