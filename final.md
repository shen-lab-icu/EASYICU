STATUS: DONE

## Owners and implementation

- Base `e9c8c2dbe` required a signed trial for causal planning (`src/easyicu/research_agent/planning/primary_result_contract.py:49–52,193–198`). `methods/propensity_weighting.py:3–11` supplied preparation and diagnostics. The baseline contrast lacked an outcome owner.
- `src/easyicu/research_agent/planning/primary_result_contract.py:112` binds the named method, verified 0/1 treatment at time zero, exact numeric pretreatment roster, and compatible endpoint and scale. `pipeline.py:2421` dispatches the plan through normal plan shaping. `contracts/family_primary.py:58` checks the typed products and inputs.
- `execution/runners/selection.py:358` selects the host runner. `execution/runners/covariate_balance_executor.py:228,252,290` calls the existing propensity preparation, then `robustness/estimators.py:297` for the outcome fit. It registers `table:causal_effect`, `table:covariate_balance`, and the balance receipt. The balance table includes SMD before and after adjustment and effective sample sizes.
- Stabilized IPTW targets the complete-case ATE with sandwich uncertainty or patient-clustered uncertainty when grouping is bound. Nearest-neighbor PSM without replacement targets the matched treated population with pair-clustered uncertainty. The outcome model uses the stated supported scale (OR, RR, RD, or mean difference) and registers its confidence interval. Intervals condition on the fitted weights or selected pairs. Unsupported timing, dependence, or unestimable fits stop.
- `planning/advanced_plan_contract.py:128` retains the exact host outputs. `planning/analysis_method_suite.py:506`, `planning/capability_registry.py:1600`, `method_skills.py:697`, `skill_packages/host_sources.py:479`, and `docs/analysis_method_suite.md` register and expose this path under the existing causal method entry.
- `src/easyicu/webserver/causal_trial_reading.py:184`, `target_trial_proposal.py:724,757`, and `target_trial_card.py:172,298` expose the supported method and the CCW alternative with its reason when the baseline design is unsupported. `static/js/screens-guided-pi-target-trial.js:170` uses the normal plan action. `static/js/screens-guided-pi-plan-actions.js:1064` starts planning after the switched CCW trial receives its compiled-trial approval.
- `src/easyicu/webserver/target_trial_runtime_projection.py:213` binds the switch to the matching approved compile. `src/easyicu/research_agent/planning/target_trial_configuration.py:271` and `pipeline.py:2776` copy the requested methods, chosen estimator, reason and digests into `analysis_plan.json`. `schema.py:2271` types the receipt and `authority/plan_scope.py:374` binds it to scientific scope. CCW uses the fixed host policy.

## Verification

- `tests/webserver/copilot/test_named_propensity_primary.py:52,121,173` failed on the base and passed on the change. Baseline assertions identified the missing planner binding, switch receipt, and typed reason. The synthetic plan tests execute the selected script on an in-memory cohort and reconcile its registered effect table. See `$TMPDIR/before-final-tests.log` and `$TMPDIR/tip-tests.log`.
- Per-file commands and final results are in `$TMPDIR/final-test-ledger.log`. All scoped files passed, including adjacent importers, C149’s Python tests, architecture policy, module graph, repository hygiene, architecture metrics, dependency directions, and execution kernel identity. Commands used `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD ~/easyicu_dev9/venv311/bin/python -m pytest <file> -q --tb=short --basetemp=$TMPDIR/bt_<name>` with `-m ""` for the module graph and the slow advanced-plan tests.
- `~/easyicu_dev9/venv311/bin/python tools/run_js_contracts.py guided_pi_typed_clarification_defaults.test.js`, Ruff on touched Python, and `git diff --check` passed. Kernel membership was identical at 578 files. The full segmented suite remains at merge-batch scope. Browser verification used contract tests.

| New test | Guard removed in a scratch copy | Failing assertion |
|---|---|---|
| `test_stated_propensity_primary_executes[IPTW]` | Apply kernel weights | Post-adjustment SMD improves |
| `test_stated_propensity_primary_executes[PSM]` | Exclude unmatched units from the adjustment cohort | Post-adjustment SMD improves |
| `test_approved_ccw_receipt_is_bound_to_the_plan` | Copy the receipt into the plan | Serialized basis matches the approved choice |
| Same CCW test | Match the receipt’s compile digest | Receipt for a different compile is absent |
| `test_unsupported_propensity_coordinates_offer_ccw_with_reason` | Project the supported CCW alternative’s typed reason | Reason is `post_baseline_strategy` |

- Each mutation exited with the intended assertion failure. See `$TMPDIR/mutations-commit.log`.

## Offline replays

| Replay | Result |
|---|---|
| RC3m selection index after cutoff | No archived H2 plan input |
| RC3l pilots, 2026-11-24 08:48–10:15Z | No archived H2 plan input in the requested window |
| Manuscript corpus against base | No new blocks, passed deliveries, or watermarked drafts. Delivered dispositions are identical. |

- `tools/calibrate_manuscript_replay.py --corpus "$TMPDIR/artifacts/corpus/corpus.json" --proof-root "$HOME/workspace/claude-ws/_data/v6_97f508c6/s732h2/tmp_c50cal/proofs" --scratch "$TMPDIR" --explain --compare "$TMPDIR/base.replay.json" --output "$TMPDIR/commit.replay.json"` ran offline with the requested Python and invoked `tools/replay_manuscript_gates.py`. The pre-change run omitted `--compare`.
- Approximately 20 records resolved from approximately 80 corpus records. The comparison covers locally resolvable archives. `replay_llm_call_required` is a replay limit. The checked changes cover propensity coordinates, fit validity, and the approved switch receipt.
- Every resolvable record kept its counts for `MANUSCRIPT_REGISTERED_LABEL_LEAK`, `MANUSCRIPT_PRIMARY_RESULT_COVERAGE_INCOMPLETE`, `MANUSCRIPT_UNVERIFIED_EVIDENCE`, and `MANUSCRIPT_METHOD_RECORD_CONTRADICTION`. See `$TMPDIR/corpus-summary.log` and `$TMPDIR/corpus-per-record.json` for the privacy-filtered comparison.
