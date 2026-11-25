STATUS: DONE

## Builder and manuscript

- `definitions` contains the population entry and one entry per requested column. Fields are `key`, `source_concept`, `window`, `aggregation`, `missing_handling`, `absence_semantics`, `linkage`, `baseline`, `units`, `population_rules`, `availability`, `terminal_clipping`, and `unit_validation`. `null_reasons` explains unknowns. AKI entries also carry the mode, profile, RRT scope, and mode-specific criterion combinations or smoothing.
- `population_rules` carries adult threshold, effective age and inclusive LOS bounds, first-stay scope and order, and dialysis status, used mappings, unavailable mappings, and unused alternatives. Timed windows use ICU admission-relative hours with an inclusive start and exclusive end.
- Guarded records go to the analysis journal and successful tool receipts. The manuscript writer appends them to the agent's Methods. Dialysis-specific flags take precedence over `renal_excl`, which also includes kidney transplant. An enabled screen requires evaluable history before staging. The build's cohort flow carries the exclusion.
- Product delta under `src/easyicu/pi_engine/` is 363 added and 25 removed lines. `builder_aki.py` +84, `builder_definitions.py` +89, `tools_data.py` +160/−22, `guard.py` +10/−1, `receipts.py` +15/−1, `tools_replication.py` +2/−1, `tools_results.py` +3. `tests/pi_engine/test_c195_definitions.py` +251.

## Reused owners

- Registered metadata and aliases — `src/easyicu/resources.py:217`, `src/easyicu/concept/export_metadata.py:22`, `src/easyicu/concept/export_metadata.py:86`, `src/easyicu/concept_output_sources.py:18`, `src/easyicu/concept_output_sources.py:92`.
- Runtime metadata, linkage, and clipping — `src/easyicu/table/__init__.py:22`, `src/easyicu/concept/availability_signal.py:68`, `src/easyicu/datasource.py:5461`, `src/easyicu/datasource.py:5572`, `src/easyicu/concept/__init__.py:7041`.
- KDIGO evidence, legacy stage, and registered rules — `src/easyicu/scores/aki_profiles.py:525`, `src/easyicu/scores/aki_profiles.py:1436`, `src/easyicu/scores/kdigo_aki.py:1071`, `src/easyicu/data/aki-profile-registry.json:25`.
- Cohort and aggregation — `src/easyicu/concept/c565_renal_history.py:218`, `src/easyicu/webserver/raw_source_authority.py:735`, `src/easyicu/research_agent/acquisition/first_icu_stay.py:212`, `src/easyicu/patient_filter.py:899`, `src/easyicu/table/utils.py:249`.

## Verification

- `~/easyicu_dev9/venv311/bin/python -m pytest <one file> -q --tb=short -p no:cacheprovider --basetemp="$TMPDIR/<unique>"`. Focused file against a scratch copy of the base with `--noconftest` had 17 failures. The same isolated invocation and the regular invocation passed all 17 at the updated tip.
- All `tests/pi_engine/test_*.py` passed, including the benchmark-phrase checks in `test_pm2_skills.py`. The first-stay compatibility fix cleared the intermediate `test_pm1a_data.py` failures on rerun.
- Governance `test_static_architecture_policy.py`, `test_research_agent_module_graph.py -m ""`, `test_repository_hygiene.py`, `test_arch_measure.py`, `test_package_dependency_directions.py`, and `test_execution_kernel_identity.py` all passed.
- `lint-imports --no-cache --no-logo`, `ruff check --no-cache <changed Python files>`, `git diff --check`, and the invented kernel-bundle smoke check passed.
- `tools/pi_engine/run_engine_pi.sh DE1 "$TMPDIR/c195-stub" --stub --synthetic` completed. A second invocation with a scratch fixture prepended a synthetic build to the stub's tool sequence and produced the Methods excerpt below.
- Offline `tools/replay_manuscript_gates.py --corpus <matched archive manifest> --scratch <private directory> --output <report>` ran at the base and updated tips. The archived corpus matched in both reports. Newly blocked and newly delivered manuscripts were both absent. Delivery totals and gate reasons were identical.
- The full merge-batch suite is outside this unit's permitted test scope. An early inspection output included hashed archive-run labels from the checked-in replay baseline.

## Scratch mutation proof

| Test or parametrized case | Removed guard or behavior | Failing assertion |
| --- | --- | --- |
| Definitions coverage | Population entry emission | Definition key roster |
| Alias provenance | Producer mapping | Alias points to its producer |
| Methods / window | Receipt-driven Methods append | Both window settings appear |
| Methods / aggregation | Receipt-driven Methods append | Both aggregation settings appear |
| Methods / first stay | Receipt-driven Methods append | First-stay selection and ordering key appear |
| Methods / missing components | Receipt-driven Methods append | Both mode names appear |
| Methods / dialysis | Receipt-driven Methods append | Applied and disabled statuses appear |
| KDIGO / available criteria | Observed-component stage projection | Unobserved group stays missing |
| KDIGO / all required | All-observed mask | Partial-evidence group stays missing |
| KDIGO / coalesced | Legacy passthrough | Unobserved group's legacy stage is retained |
| Criterion combinations | Grouping by observed criteria | Creatinine-only rounded aggregate |
| Dialysis default | Exclusion mask before loading AKI | Rounded cohort-flow exclusion |
| Receipt persistence | Guarded definition storage | Successful entry carries matching definitions |
| Timed AKI outcome | Column mode override | Outcome uses the column's mode |
| Dialysis fallback | Registered composite fallback | Build succeeds using the available mapping |
| Dialysis history unavailable | Missing-source refusal | Build returns a population error |
| Guard under suppression | Nested privacy projection | Injected identifier is blocked |

## Stub Methods excerpt

> Synthetic aggregate stub run.
>
> ### Builder definitions
>
> Window = start hours = 0.0, end hours = 24.0, basis = ICU admission-relative hours, bounds = half-open, start inclusive, end exclusive, builder terminal clipping = False
>
> Missing components = mode = available_criteria, rule = Maximum of observed component stages at evaluation. Zero requires observed negative evidence.
