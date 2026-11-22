STATUS: DONE

## Changes

- `src/easyicu/research_agent/reporting/manuscript_method_facts.py` builds exact aliases from verified plan IDs, approved and matching working revision display labels, host labels, and context/dictionary reader labels. `manuscript_finding_classes.py` resolves mixed rosters to IDs and requires exact set equality. Existing complete rosters still match and the source-owned rewrite template still applies.
- `tools/replay_manuscript_gates.py` admits registered, step-owned `code` or `log` evidence with the exact analysis-script filename. The existing archive reader checks the filename for row markers, requires a digest, and verifies read size and the size cap before copying the bytes. Scripts stay opaque throughout replay, and Reader provenance resolves the immutable copy.
- Added synthetic contracts in `test_manuscript_covariate_aliases.py` and `test_replay_step_code.py`.

## Failing first and mutation proof

Both new files failed on the base in a private scratch copy. Covariate cases stopped at the valid-roster adjudication. Code cases failed Reader verification, the expected archive refusal, or the valid-copy control. Both files passed with the fix.

- Covariates `reader`, `mixed-id`, and `mixed-approved` each failed at the valid adjudication when alias resolution was removed.
- Covariates `wrong`, `missing`, `extra`, `unregistered`, and `ambiguous` each failed the expected `EvidenceEnforcementError` when equality of the ID sets was bypassed. `ambiguous` also failed it when alias uniqueness was removed.
- Replay `code` and `log` each failed `_verify_record` when analysis script admission was removed.
- Replay `digest` failed the expected digest exception with digest comparison removed. `size` failed the expected size reason with read-size equality removed. `oversize` failed the expected oversize reason with the script size cap bypassed.
- Replay `unregistered` failed the expected unsafe-file exception with registration bypassed. `wrong-pattern`, `no-step`, and `wrong-kind` each failed the no-copy assertion with its filename, ownership, or evidence-kind guard removed.
- Replay `row-name` failed the no-copy assertion with filename and row-name checks bypassed. The independent filename-screen test failed the expected unsafe-file exception when the low-level row-name check was removed.

## Test commands and results

```sh
export PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" PYTHONDONTWRITEBYTECODE=1
~/easyicu_dev9/venv311/bin/python -m pytest -q --tb=short -p no:cacheprovider --basetemp="$TMPDIR/bt_${N}" "$TEST"
~/easyicu_dev9/venv311/bin/ruff check --no-cache $(git diff --name-only HEAD^ HEAD -- '*.py')
git diff --check
```

- Ruff and diff whitespace checks passed. Pytest ran one file per command. The module graph used `-m ""`.
- Passed all reporting `test_replay_*.py`, both new files, and `test_replay_and_lease_reads_go_through_the_platform_owner.py`.
- Passed `test_static_architecture_policy.py`, `test_research_agent_module_graph.py`, `test_repository_hygiene.py`, `test_arch_measure.py`, `test_package_dependency_directions.py`, and `test_execution_kernel_identity.py`.
- Passed reporting files below, with `test_` and `.py` omitted.
  `a_grouped_exposures_rules_are_stated_in_the_methods`, `a_limitation_the_plan_review_left_is_stated`, `a_prediction_comparison_is_reported_from_its_verified_table`, `a_prepared_context_states_its_definitions`, `an_owner_states_the_design_it_executed`,
  `association_manuscript_reporting_contract`, `delivered_manuscript_population_and_claims`, `descriptive_interval_limitations`, `descriptive_prose_revision`, `editorial_critique_delivery`,
  `imputation_methods_facts`, `manuscript_claim_policy`, `manuscript_editorial_draft_delivery`, `manuscript_finding_classes`, `manuscript_method_facts`,
  `manuscript_policy_composition`, `manuscript_registered_sentence_integrity`, `manuscript_required_section_refill`, `post_binding_writer_recovery`, `publication_authority_limitations`,
  `recorded_definition_host_repair`, `registered_demo_manuscript_source`, `reporting_write_phase_boundary`, `required_section_open_items`, `the_rmst_horizon_reads_as_methods_states_it`,
  `the_survival_suite_states_the_design_it_executed`, `u31_manuscript_host_convergence`, `u33_manuscript_completeness_and_dedup`, `u39_pdf_hygiene_and_table_one`, `u40_host_convergence_and_claim_feedback`,
  `writer_only_migration`.
- Full segmented suite validation belongs to the merge batch.

## Offline replay

- `tools/replay_manuscript_gates.py --explain --scratch "$TMPDIR" --output "$OUT" "$SYNTHETIC_RUN" "$SYNTHETIC_LEAK"` ran on the base and branch with `--compare "$BASE_OUT"` on the branch. Synthetic delivery totals and typed reasons matched.
- The covariate check retains every previously accepted roster and adds only equal-ID alias matches. That change cannot introduce a contradiction for a previously accepted sentence. Replay script admission requires verified bytes and fails closed on a mismatch.
- The sealed corpus manifest was unavailable in the private workspace and the unit prohibits opening real-run files. Archive newly blocked manuscripts, delivery delta, and the remaining typed RC3c outcome require the lead's sealed replay. Gates touched are `MANUSCRIPT_METHOD_RECORD_CONTRADICTION` and replay's path to `MANUSCRIPT_UNVERIFIED_EVIDENCE`.

```sh
~/easyicu_dev9/venv311/bin/python tools/replay_manuscript_gates.py --corpus "$CORPUS" --pilot-root "$PILOT_ROOT" --proof-root "$PROOFS" --scratch "$TMPDIR" --compare "$BASE_REPLAY" --explain --output "$TMPDIR/c61-sealed-replay.json"
```
