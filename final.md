STATUS: STOP catalog-dependent tests need scope approval and Figure 2 v4 needs a roster rebind

Implementation is committed as `cb0e186a4` on `s732/c187`. Both entries have EN/ZH Boolean labels and stay outside the default extraction modules. Ordinary measurements and graded or categorical values outside the listed exemptions have no semantics entry. Table values stay as extracted.

## Semantics

| Concept | Class | Reason |
|---|---|---|
| `sep3`, `vancomycin_piperacillin_tazobactam` | `positive_only_event` | Producer records onset or co-exposure events. |
| Other declared events with covered sources, including `rrt` when covered | `positive_only_event` | Event declaration and bound-source coverage support a recorded-event interpretation. |
| `cam_icu`, `delirium_positive` | `missing_is_unknown` | Unassessable stays lack a result. |
| `death_during_case`, `death_time_during_case_hours` | `missing_is_unknown` | Disposition or event time may be unknown. |
| Fixed-horizon mortality and its assumption-based flags | `missing_is_unknown` | A negative requires documented follow-up at the horizon. |
| `acute_rrt_input`, `rrt_modality`, `rrt` with incomplete coverage | `missing_is_unknown` | Absent evidence cannot establish therapy status. |
| `aki_reference`, `aki_source_native`, nullable `aki_severe*`, AKI ascertainment and evidence states | `missing_is_unknown` | Incomplete ascertainment leaves the assessment or evidence state unknown. |
| `delirium_tx_evidence`, `sofa2_cns_ascertainment`, `sofa2_cns_delirium_tx_ascertainment` | `missing_is_unknown` | The producer distinguishes unavailable from negative evidence. |
| `esrd_dialysis`, `kidney_tx`, `ph_dialysis`, `ph_kidney_tx`, `renal_excl` | `explicit_negative` | Stay-level history mappings emit negatives. |
| `furosemide_active`, `levosimendan`, `methadone`, `nsaid`, `oxycodone`, `piperacillin_tazobactam`, `remifentanil`, `sufentanil`, `terlipressin`, `torasemide`, `tramadol`, `vancomycin_iv` | `explicit_negative` | Medication mappings can emit negatives. |
| `death`, `icu_death`, `icu_stay_is_readmission`, `icu_readmission`, `persistent_critical_illness`, `rrt_criteria` | `explicit_negative` | Outcome and timed criteria producers emit explicit negatives. |

## Files, provenance and replay

- Product diff has 226 changed lines. Lines added/removed by file `concept/catalog.py` +3/−2, `concept/export_metadata.py` +58/−1, `pi_engine/tools_data.py` +44/−12, `contracts.py` +3/−0, `guard.py` +9/−2, `receipts.py` +13/−3, `validators.py` +71/−2, `skills/easyicu-definitions.md` +1/−0, `webserver/static/js/data-catalog.js` +2/−0. Test changes are catalog consistency +12/−5, C187 absence +175/−0.
- The guard preserves the typed field alongside suppressed counts. Receipts store only the enum map from successful builds. PM3 reads the map and `Definition.absence_coded_negative`, with a Methods text fallback. Conflicting table classifications resolve to unknown. The finding is advisory.
- Resolver implementation digest `045f288dfb455571e36ed4dd489ef6738b6b1f108d6585f1e1777eba8791f2dd` → `0bd54b608bb07a45b7d3834f558db9bc92b6808d02ed2ca25dc90a303a7799c5`. Catalog and metadata edits change implementation provenance.
- EV1 synthetic probe `cmp` matched Parquet byte for byte. Both SHA-256 values are `05d58cb1bbe01b416eb85abea7f88eed5fa79f9212e75bc8b13ae15b1d6cd3ec`. Both roles changed `value` → `event_status`. Release verification used the synthetic probe.
- `v4rows.py` gave identical base/candidate membership. The manifest already omits PI-engine core files at base. Base tree digest `dea47a208cd6510c0899e93022632871868c2268ba386f78b12e76c5a2af23b4` → candidate `86978ed9a6c18c6ddf945b6e9db00633c42c200cb25b760c04318c3171f44402`. Scratch-only digest rebind still failed core membership. The tracked rubric requires a roster update.
- Offline `tools/replay_manuscript_gates.py --corpus "$HOME/easyicu_dev9/demo_drive/corpus_s1972.json"` used `replay_base` and `replay_final` scratch/output directories and candidate `--compare`. No newly blocked manuscripts or reason changes. Every outcome total matched, including both delivery outcomes (suppressed).
- `sealed_paths_check.sh 570fc98b7 HEAD` passed. Kernel identity and dependency direction checks passed.

## Tests

- Prescribed venv and PYTHONPATH used. Pytest ran one file per command with a distinct `--basetemp="$TMPDIR/bt_<n>" -p no:cacheprovider -q`. `failing_first_pi.log` and `failing_first_catalog.log` show every new or changed case red on base. The same cases passed on candidate. `failing_first_assessment.log` and `assessment_followup_tests.log` cover the assessment and horizon follow-up.
- Exact commands and per-file results are in `$TMPDIR/matrix_pi.log`, `matrix_checks.log`, `matrix_core.log`, and `matrix_other.log`. All PI files passed, as did the catalog consistency, export metadata, concept event status importers, positive-only materializer and non-v4 governance checks.
- All v4 benchmark files and versioned CI failed on the base roster drift. The remaining catalog importers passed except the hidden assertions below. The default marker deselected the slow score callback file. Its Sepsis cases passed with `-m '' -k 'sepsis3_sofa1 or sepsis3_sofa2'` (see `score_callback_sepsis.log`). The static mirror generator `--check` also passed.
- `lint-imports --no-cache` and changed-file `ruff check --no-cache` passed. Repository-wide Ruff found diagnostics in existing scripts outside this patch. The merge-batch full suite remains unverified. A source excerpt surfaced pre-existing unrounded aggregate counts from dictionary comments.
- Base-pass / candidate-fail catalog blockers are `tests/core/test_s732_diuretic_nephrotoxin.py:33` and `tests/core/test_s732_tb1_diuretic_nephrotoxin.py:165`. Both require the newly cataloged co-exposure to remain hidden. Those test files require explicit edit authorization.

## S2015 mutation proof

Each scratch mutation failed the named test. Assertion lines are in `test_c187_absence_semantics.py` unless given otherwise. Full commands and nodes are in `$TMPDIR/mutation_results.log`.

| Test | Removed behavior and failed assertion |
|---|---|
| Table synthetic streams | No metadata or no small-cell retention → map at 70. Ignore missing sources → class at 70. Fill positives → values at 79. Allow foreign metadata → rejection at 83. |
| KEEP exemptions | Ignore owner exemptions → unknown class at 98. |
| RRT coverage | Ignore modality coverage or disk resolution → unknown class at 105 or 107. |
| Receipt | Drop enum filter or success check → type or absence check at 124 or 129. |
| Undisclosed positive-only coding | Drop Methods disclosure requirement → finding at 151. |
| Missing unknown coded negative | Drop unknown-negative check → finding at 155. |
| Methods paraphrases | Remove each matching pattern separately → no-finding assertion at 161 failed for en1, en2, en3, zh1 and zh2. |
| Typed precedence and fallback | Drop explicit false precedence or missing-type text fallback → assertions at 165 or 166. |
| Assessment and horizon cases | Restore the pre-fix owner exemptions → unknown class at 175 failed for every parameter. |
| Catalog roster, mirror and partition | Remove either entry separately → `test_concept_catalog_consistency.py:189`, `:247`, and `:366` failed in both mutations. |
