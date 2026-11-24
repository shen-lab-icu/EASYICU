STATUS: DONE

# C153 registered concept variants

- The base Planner cohort menu independently opened raw dictionaries (`src/easyicu/research_agent/planning/cohort_contract.py:764` at the base). The shared resource owner now resolves the packaged dictionaries and overlays (`src/easyicu/resources.py:200`). `easyicu.concepts.show/search` expose exact variant IDs, definitions, citations, units and capability records (`src/easyicu/concepts.py:21`, `:94`). The CLI uses the same functions (`src/easyicu/scripts/extract_features.py:447`).
- Planner menu and predicate validation use that registry (`src/easyicu/research_agent/agents/planner.py:104`, `src/easyicu/research_agent/planning/cohort_contract.py:442`, `:769`). Fresh plan parsing surfaces `unregistered_definition` with nearest IDs and retains sealed physical columns (`src/easyicu/research_agent/planning/planner_output_contract.py:33`). Progressive compilation preserves the cause and suggestions (`src/easyicu/research_agent/planning/progressive_compiler.py:575`).
- Successful `manifest.json` results carry `concept_variant_ids` for the plan's bound inputs and cohort predicates (`src/easyicu/research_agent/orchestration/finalize.py:114`, `:1402`, and `src/easyicu/research_agent/schema.py:2743`). C150 merged into `s732/rc3o_prep1` during verification. The results manifest uses its existing evidence list for C150's registered `run_reproducibility.json` receipt and adds the chosen IDs after planning. Both focused suites passed on a private merge preview.
- The context builder counts retained exact zeros using the registered lower bound and measurement metadata (`src/easyicu/research_agent/research_context/builder.py:1359`, `:1379`). Writer QA emits an open item in `manuscript_quality_audit.json` (`src/easyicu/research_agent/reporting/manuscript_quality.py:2282`). The audit reports rounded counts and suppresses small cells. Counts describe the analysis input columns.
- The S2432 v2 card ships at `src/easyicu/data/registered-concept-variants.md` through the existing wheel and source-distribution rules (`pyproject.toml:144`, `MANIFEST.in:41`). Verified the wheel contents and ran the example from the wheel against the public demo schema with network calls disabled.
- Addendum coverage. Point 1 is in **Read the registered definition** (line 22). `show` projects the existing score defaults, component descriptions and output rules (`src/easyicu/concepts.py:60`). Points 2 and 3 are in **Loader return types and columns** (line 46), including `ICUTable.dataframe()`. Point 4 is in **Link stays, hospital admissions, and outcomes** (line 89). Point 5 is in the opening discovery steps and **Prepare a local dataset before extraction** (line 37).

```text
lact mapped on eicu_demo
death mapped on eicu_demo
Exposure units: mmol/L
Exposure window: [0, 24) hours from ICU admission, maximum
```

## 0.1.6 plausibility reseal backlog

- blood gas — hbco, lact, methb
- cardiovascular — ci, co, evlwi, gedvi, gef, intra_abdominal_pres, lact_venous, pap_dia, pap_mean, pap_sys, pawp, ppv, scvo2, svo2, svr, svv
- chemistry — alb, alp, alt, ammonia, amylase, ast, bili, bili_dir, bnp, bun, cholesterol, ck, ckmb, ckmb_activity, ckmb_hirid_raw, cortisol, crea, crp, d_dimer, ferritin, ft4, ggt, glu, hdl, il6, iron, k, ldh, ldl, lipase, myoglobin, ntprobnp, pct, phos, potassium, prealbumin, t4, tibc, tnt, tnt_hs, total_protein, transferrin, tri, trig, tsh, uric_acid
- hematology — basos, eos, esr, fgn, lymph, lymph_abs, mch, monos, mpv, neut, neut_abs, pt, ptt, rbc, rdw, retic, wbc
- output — other_output_ml, urine
- renal — beta2_microglobulin_urine, renal_resistive_index, urine_cl, urine_crea, urine_k, urine_na, urine_osm, urine_urea
- respiratory — resp
- vitals — hr

## Test commands and mutation proof

Each file ran with `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD ~/easyicu_dev9/venv311/bin/python -m pytest FILE --basetemp=$TMPDIR/bt_N -q`. Module graph used `-m ""`. Full segmented-suite verification remains the merge-batch gate. Ruff passed on touched Python files. Kernel membership matched the base exactly (578).

- Static architecture, module graph, repository hygiene, architecture ratchet, package dependency directions, and kernel identity passed.
- Demo release pack, public demo replay, and public demo model acceptance passed. `tests/core/test_mimic_demo_extraction.py` hit the known server read-guard denial documented at `KNOWN_FAILURES.md:13`.
- Adjacent test commands and file outcomes are in `$TMPDIR/c153-adjacent-results.tsv`. Sparse-source antibiotic timing cases match `KNOWN_FAILURES.md:12`. The score callback file used `-m ""` on rerun. The storage file passed across the initial run and individual tail cases. Redundant storage attempts were stopped after verification.

Each new test in `tests/research_agent/core/test_registered_concept_variants.py` failed on the base, passed after the change, and failed with its own scratch mutation.

| Test | Base failure | Removed in scratch | Failing assertion |
| --- | --- | --- | --- |
| Lookup search/show and CLI | Missing public module | Search projection and exact show selection, independently | Registered search roster at line 35 and exact variant ID at line 37 |
| Windows and components | Missing `time_window` before the addendum | Registered score defaults and registered output rules, independently | Sepsis window at line 53 and KDIGO urine rule at line 59 |
| Planner refusal | Generic validation exception | Registered-ID predicate check | Refusal expected at line 89 |
| Results JSON | Missing field | Selected-variant manifest write | Registry ID mapping at line 127 |
| Writer zero audit | Missing open items | Registered lower-bound check | Expected rounded and suppressed open items at line 152 |

## Offline corpus replay

`tools/replay_manuscript_gates.py` and `tools/calibrate_manuscript_replay.py` ran before and after with the corpus83 manifest, supplied proof root, `--explain`, and comparison to this unit's baseline. Producing-tip calibration passed. The tool resolved about 20 records from about 80 inputs under its path and attribution rules. Counts are rounded for privacy. The remaining records were outside resolved replay coverage.

| Newly blocked | Newly delivered or draft | Deliveries lost | Changed blocking reasons |
| --- | --- | --- | --- |
| 0 | 0 | 0 | 0 |

Every replayed record retained its outcome. Per-record counts for `MANUSCRIPT_REGISTERED_LABEL_LEAK`, `MANUSCRIPT_PRIMARY_RESULT_COVERAGE_INCOMPLETE`, `MANUSCRIPT_UNVERIFIED_EVIDENCE`, and `MANUSCRIPT_METHOD_RECORD_CONTRADICTION` stayed flat. The private `$TMPDIR/c153-replay-record-deltas.tsv` lists the counts in replay order with suppression.
