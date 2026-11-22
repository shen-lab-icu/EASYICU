STATUS: DONE

## Changes

- C(ii) reproduced on the live adjudicator. It accepted exact labels from its selected verified plan/context, but rejected the host-rendered roster when the host formatted a context label or used a label held in the verified working plan. The synthetic approved plan supplies the adjustment IDs and the working revision supplies presentation metadata. `manuscript_method_facts.py:324` and `registered_plan_sources.py:14` share host naming and accept a complete distinct display roster only for the same registered plan. `manuscript_host_convergence.py` uses the shared renderer.
- C(i) also reproduced for that input. Replay omitted the immutable working revision. `tools/replay_manuscript_gates.py:443` admits that exact log with the registered digest and aggregate JSON screening. The Methods comparison still uses exact sets and retains prior accepted rosters and templates. Wrong, missing and extra covariates each remain integrity stops.
- `tools/replay_manuscript_gates.py:1104` reports typed repair receipts and limits Writer classification to rejected attempts that match the requested sections and lack independent integrity failures. `tools/replay_manuscript_repair.py:229` reports demoted placeholders, cited caveat IDs and severities, and Reader provenance failure IDs when known. The explanation carries the per-attempt evidence-check status.
- Added `tests/research_agent/reporting/test_replay_offline_repair_diagnostics.py`. Production STRICT binding, kernel membership and ratchets were untouched.

## Failing-first and mutation checks

The new file was red on the base sources in a private scratch copy. C failed at `audit(rendered)` with a Methods contradiction, A lacked `audit_repair`, and B lacked `unverified_evidence_sources`. The file is green on the branch.

- C `[wrong]`, `[missing]`, `[extra]` each failed `audit(rendered)` when host label acceptance, the verified working label overlay, or revision snapshot admission was removed separately. Each also failed the expected `EvidenceEnforcementError` when exact roster matching was bypassed.
- A `[model-only]` failed the `requires_model_repair` assertion with Writer-only classification removed, and failed the `audit_repair` assertion with summary publication removed.
- A `[numeric]` failed the assertion that `requires_model_repair` was absent after removing the independent numeric stop. `[named-evidence]` failed the same assertion without the named evidence guard.
- A `[wrong-sections]` failed that assertion without the section match. `[evidence-check-failed]` failed it without the receipt evidence-check guard.
- B `test_empty_resolver_ids_explain_binding_findings_and_receipt_evidence_checks` failed its exact source summary assertion when the demotion/caveat projection was removed and when the receipt evidence-check status field was removed.

## Test commands and results

```sh
export PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" PYTHONDONTWRITEBYTECODE=1
~/easyicu_dev9/venv311/bin/python -m pytest -q --tb=short -p no:cacheprovider --basetemp="$TMPDIR/bt_${N}" "$TEST"
~/easyicu_dev9/venv311/bin/ruff check --no-cache $(git diff --name-only HEAD^ HEAD -- '*.py')
```

- Green per file for all reporting `test_replay_*.py` and `test_reporting_write_phase_boundary.py`. Producing-tip calibration also passed after moving current-tip imports out of audit-only startup.
- Green for `test_manuscript_registered_sentence_integrity.py`, `test_manuscript_method_facts.py`, `test_a_grouped_exposures_rules_are_stated_in_the_methods.py` and `test_u40_host_convergence_and_claim_feedback.py`. No separate `test_registered_sentence_integrity.py` exists.
- Green adjacent reporting imports, with filenames abbreviated by omitting `test_` and `.py`: `a_limitation_the_plan_review_left_is_stated`, `a_prediction_comparison_is_reported_from_its_verified_table`, `a_prepared_context_states_its_definitions`, `an_owner_states_the_design_it_executed`, `association_manuscript_reporting_contract`, `c11_reader_rendering_regressions`, `c31_manuscript_delivery`, `delivered_manuscript_population_and_claims`, `descriptive_interval_limitations`, `descriptive_prose_revision`, `manuscript_claim_policy`, `manuscript_policy_composition`, `prediction_manuscript_reporting`, `publication_authority_limitations`, `recorded_definition_host_repair`, `the_rmst_horizon_reads_as_methods_states_it`, `the_survival_suite_states_the_design_it_executed`, `u33_manuscript_completeness_and_dedup`.
- Green governance `test_static_architecture_policy.py`, `test_research_agent_module_graph.py` with `-m ""`, `test_repository_hygiene.py`, `test_arch_measure.py`, plus core `test_package_dependency_directions.py` and authority `test_execution_kernel_identity.py`. Ruff and `git diff --check` passed.
- The full segmented suite belongs to the merge batch. No whole-directory test was run.

## Recorded-pass expectations and lead replay

- A, each RC3 with the rejected Results/Conclusion repair. Expect `replay_llm_call_required` with `MANUSCRIPT_PRIMARY_RESULT_COVERAGE_INCOMPLETE` and `MANUSCRIPT_REPEATED_SENTENCE` when binding has no independent evidence defect. A named or independently failed source keeps the replay blocked.
- B, the RC3 with only the evidence code. Expect an evidence stop with binding-source/receipt diagnostics unless a matching Writer repair accounts for the stop and evidence checks show no independent defect. The recorded cause and any extra snapshot admission needed for B await the lead replay.
- C, RC3c. Expect the covariate contradiction to clear with the verified labels available. The resulting outcome still depends on the remaining delivery checks and offline model availability.
- S2023. The archived corpus was outside this unit's authorized reads. The replay tool is present. Synthetic old-tip calibration passed, prior covariate set matches are retained, and the replay limit preserves independent evidence and numeric stops. Newly blocked manuscripts and delivery delta remain unmeasured on the archive.

```sh
~/easyicu_dev9/venv311/bin/python tools/replay_manuscript_gates.py --corpus "$CORPUS" --pilot-root "$PILOT_ROOT" --proof-root "$PROOFS" --scratch "$TMPDIR" --compare "$BASE_REPLAY" --explain --output "$TMPDIR/c60-replay.json"
~/easyicu_dev9/venv311/bin/python tools/calibrate_manuscript_replay.py --corpus "$CORPUS" --pilot-root "$PILOT_ROOT" --proof-root "$PROOFS" --scratch "$TMPDIR" --compare "$BASE_REPLAY" --explain --diagnostics "$TMPDIR/c60-diagnostics.json" --output "$TMPDIR/c60-calibration.json"
```
