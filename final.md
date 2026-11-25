STATUS: DONE

## Owner fix

- `src/easyicu/concept/__init__.py:142` previously kept only table names. The fallback at `:505` on the base then ignored source-level callbacks because `:458` inspected definition-level dependencies.
- Register `callback:<name>` in the existing `sources_defined` tuple for tableless sources. This reuses the resolver's database source selection and keeps physical table names in `missing_tables`.
- At `src/easyicu/concept/__init__.py:498`, both new absence records and previously attached blocked receipts require an absence of present values. Consistent producer receipts retain their typed fields. This changes availability records only.
- `src/easyicu/concept/__init__.py` is an execution-kernel member. The lead rebuilds the runner image after landing.

## Dictionary sweep

The scan covered every nonempty explicit source entry in the sealed dictionary. The key column lists callback-only entries. Each listed key moves from `unmapped` to `mapped_present` with synthetic present values and to `data_missing` with synthetic empty output. Counts are rounded and small cells suppressed.

| Database | Callback-only count | Callback-only and changed keys |
|---|---:|---|
| miiv | 10 | adm, esrd_dialysis, kidney_tx, los_hosp, los_icu, ph_dialysis, ph_kidney_tx, renal_excl, weight_admit_strict, weight_admit_strict_source, weight_admit_strict_time_h |
| mimic_demo | suppressed | adm, los_hosp, los_icu |
| eicu_demo | suppressed | ett_gcs, los_hosp, los_icu |

## Offline replay

| Input | mapped_present | data_missing | unmapped | source_unavailable |
|---|---|---|---|---|
| Existing inline availability fixtures | suppressed → suppressed | suppressed → suppressed | suppressed → suppressed | suppressed → suppressed |
| Declared-source sweep, present | 700 → 720 | suppressed → suppressed | 20 → suppressed | suppressed → suppressed |
| Declared-source sweep, empty | suppressed → suppressed | 700 → 720 | 20 → suppressed | suppressed → suppressed |
| Declared-source sweep, tables missing | suppressed → suppressed | suppressed → 20 | 20 → suppressed | 700 → 700 |

- The existing runtime availability test uses inline synthetic frames. A separate archived demo-extraction availability ledger was unavailable. The reason table uses that test's saved-in-code fixtures and a schema-only simulation.
- Replayed the checked-in baseline's full archived manuscript selection with `tools/replay_manuscript_gates.py --corpus … --scratch … --output …`, adding `--compare` for the candidate. Blocked remained 20 rounded. No manuscript was newly blocked, no blocking reason changed, and deliveries were unchanged.

## Failing-first and S2015 mutation evidence

All cases in `tests/core/test_callback_source_availability.py` failed on the base and passed after the fix. Mutations ran against separate source copies in private scratch.

| Cases | First failure on base | Removed in scratch | Failure in mutation |
|---|---|---|---|
| `los_icu`, `los_hosp`, present | `:52` `unmapped` vs `mapped_present` | callback source registration | `:53` expected callback in `sources_defined` for each |
| `los_icu`, `los_hosp`, empty | `:52` `unmapped` vs `data_missing` | callback source registration | `:52` expected `data_missing` for each |
| Present synthetic measurement, fresh receipt | `:78` `unmapped` vs `mapped_present` | present-value check on the `unmapped` branch | `:78` expected `mapped_present` |
| Present synthetic measurement, attached `unmapped` or `source_unavailable` | `:78` attached reason vs `mapped_present` | validation of blocked receipts against present values | `:78` expected `mapped_present` for each |

## Test commands and results

- Used the prescribed venv and `PYTHONPATH`. Pytest ran one file per invocation with `-m "" -p no:cacheprovider --basetemp=$TMPDIR/bt_<n>`. [Per-file results](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_194/tmp/test-results.txt). The bucket-storage file's default selection ran with `-m 'not slow'` through `python -m pytest`, grouped within that file.
- `test_concept_availability_signal.py` passed, including truly unmapped and missing-table controls. The C565 renal history, concept batch extraction, support exports, sepsis receipts, PM1a data, C187 absence semantics, RA concept availability/source support, MCP, dependency directions, kernel identity, and replay-tool tests passed.
- `ruff check --no-cache src tests` and `lint-imports --no-cache` passed.
- Architecture, module graph, foundation lock, repository contract and hygiene, and static architecture policy passed. The source-config reviewed-site assertion and the test-organization owner-directory and Node argv assertions also fail on the base.
- Same-directory direct importers completed. The native-publication failures in `test_extraction_audit_round5_u5.py`, `test_extraction_audit_round5b_ru5.py`, and `test_extraction_audit_round7_u7.py` reproduce with the base owner source. The pinned hourly contract is unconfigured for `test_s732sup4_pinned_thesis_support.py` (`KNOWN_FAILURES.md:17`).
- Optional real-data checks in `test_mimic_iii_demo_local.py` and `test_ricu_alignment.py` skipped. The default bucket-storage selection passed. The additional slow bucket-storage selection was still running at report time. The full segmented suite and triage of unlisted base failures remain merge-batch work.
