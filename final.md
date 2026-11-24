STATUS: DONE

# C153b registered concept variants

- Merged `s732/c153` on `7b49bff5c`. C153’s `final.md` was read and removed. `LEAD_ADDENDUM_C153.md` was absent from the named tip and reachable history. The packaged page and handoff supplied the addendum coverage.
- `git diff --name-only 7b49bff5c` lists no sealed path. `schema.py` compares byte-for-byte to base. The `CohortSchemaError` import alias and `_coerce_cohort_definition` were both reverted, including the `None` return and the `ValueError` wrap (`src/easyicu/research_agent/schema.py:2402`).
- `ConceptDescriptor.registered_exact_zero_n` moved to `cohort.provenance.registered_exact_zero_counts` in `research_context/builder.py`. `reporting/manuscript_quality.py` reads this aggregate for the non-blocking open item. Values stay in the analysis and small cells are suppressed.
- `AnalysisManifest.concept_variant_ids` moved to the registered `concept_variant_selection.json` receipt. `orchestration/finalize.py` binds it to the executed plan and context, and exposes its current path in `manifest.json` under `artifact_paths`. A finalized synthetic run verified C150’s `run_reproducibility.json`, the selection receipt, and the selection receipt’s executed-plan digest.
- The base cohort owner loaded separate dictionaries and raised an untyped unknown-ID error (`src/easyicu/research_agent/planning/cohort_contract.py:440`, `:764` at base). `resources.py`, `concepts.py`, and `scripts/extract_features.py` now provide the common registry and Python/CLI search/show. `agents/planner.py` only offers separately produced outcomes when bound to a column. `planning/planner_output_contract.py` retrieves the typed guard error from Pydantic’s `ctx.error.__cause__`. The retry event carries `unregistered_definition` and the repair message carries nearest registered variants. `planning/progressive_compiler.py` retains the cause and suggestions for progressive planning.
- `src/easyicu/data/README.md` links the packaged `registered-concept-variants.md` on definition windows and scoring rules, local preparation, return types/columns, and hospital linkage. Figure 2 v4 core membership gains `src/easyicu/concepts.py`.

## Tests

Each file ran via `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD ~/easyicu_dev9/venv311/bin/python -m pytest FILE --basetemp="$TMPDIR/bt_N" -q -p no:cacheprovider`. Module graph and selected slow files used `-m ""`.

- PASS `test_registered_concept_variants.py`, `test_c150_run_reproducibility.py`, `test_demo_release_pack.py`, `test_public_demo_replay.py`, and `test_public_demo_model_acceptance.py`.
- PASS `test_static_architecture_policy.py`, `test_research_agent_module_graph.py`, `test_repository_hygiene.py`, `test_arch_measure.py`, `test_package_dependency_directions.py`, `test_execution_kernel_identity.py`, and Ruff on changed Python files. The module graph `--diff` passed. `tools/arch_measure.py --diff tools/arch_baselines/execution_phase.json` passed. Kernel membership matched base (578).
- The adjacent sweep finished. The antibiotic-timing assertions and the synthetic MIMIC read-guard denial match `KNOWN_FAILURES.md:12` and `:13`. The other files passed, including storage-layout and extraction-metadata. Materialized-cohort, review-resume, and signed-trajectory passed with `-m ""`. `test_research_capabilities.py` passed on separate base and final-tip reruns. Per-file commands and outcomes are in `$TMPDIR/c153b-adjacent-results.tsv` and `c153b-neighbor-results.tsv`. Full segmented verification remains the merge-batch gate.
- Resource `tools/research_agent_resource_baseline.py --diff tools/arch_baselines/research_agent_resource_context.current.json` passed at base and flags source SHA changes on this tip for `agents/planner.py`, `planning/cohort_contract.py`, and `resources.py`. All other measured fields match. Separate synthetic Planner/Writer request bytes matched across tips, including with the host zero-count metadata set. The resource-baseline pytest file failed only its checked-in snapshot equality test. Historical ceilings passed. No baseline was rebound.

All cases in `tests/research_agent/core/test_registered_concept_variants.py` failed first at the base and passed at the merge tip (`$TMPDIR/c153b-final-base-tests.log`, `$TMPDIR/c153b-final-owner.log`). Each scratch mutation below failed its test at the stated assertion. Logs are in `$TMPDIR/c153b-final-mut-*.log`.

| Test | Removed in scratch | Failing assertion |
| --- | --- | --- |
| `test_lookup_search_show_and_cli` | Full search projection, exact show selection | Registered roster at line 35, exact variant at line 37 |
| `test_lookup_surfaces_registered_windows_and_component_rules` | Score defaults, registered output rules | Sepsis window at line 53, urine rule at line 59 |
| `test_planner_only_offers_separate_outcomes_with_a_bound_column` | Bound inclusion, default-menu exclusion | Bound variant at line 69, unbound variant at line 70 |
| `test_planner_refuses_unregistered_definition_with_suggestions` | Predicate registry guard, Pydantic cause recovery, suggestion text | Typed retry reason at line 106, repair suggestions at line 107 |
| `test_results_json_records_selected_variant` | Selected-variant receipt payload | Exact selected mapping at line 147 |
| `test_writer_zero_count_is_an_open_item_and_values_are_retained` | Registered lower-bound check, small-cell suppression | Rounded and suppressed open items at line 172 |

## Offline corpus replay

Both `tools/replay_manuscript_gates.py` and `tools/calibrate_manuscript_replay.py` ran offline before and after with `--corpus artifacts/corpus/corpus.json`, the supplied `--proof-root`, `--explain`, and the base replay as the final `--compare`. Producing-tip calibration passed using archived copies in private scratch. About 20 of about 80 entries resolved under archive lookup and attribution. Coverage is limited to those records. `replay_llm_call_required` was treated as a replay limit.

| Newly blocked | Newly passed | Newly draft | Lost deliveries | Records with outcome or gate changes |
| --- | --- | --- | --- | --- |
| 0 | 0 | 0 | 0 | 0 |

The per-record counts for `MANUSCRIPT_REGISTERED_LABEL_LEAK`, `MANUSCRIPT_PRIMARY_RESULT_COVERAGE_INCOMPLETE`, `MANUSCRIPT_UNVERIFIED_EVIDENCE`, and `MANUSCRIPT_METHOD_RECORD_CONTRADICTION` stayed flat. `$TMPDIR/c153b-final-calibrated-record-deltas.tsv` gives the counts in replay order, with rounding and suppression.

## Offline example from the built wheel

```text
lact mapped on eicu_demo
death mapped on eicu_demo
Exposure units: mmol/L
Exposure window: [0, 24) hours from ICU admission, maximum
```
