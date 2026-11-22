STATUS: DONE

## Changes and root cause

- The survival receipt's `reader_display_labels` violation fingerprint matched `vent_ind_onset_time` against the saved column schema. Retrieval omitted this sealed onset column from `variable_roster` while the request still required its label. A synthetic column reproduced the same `family_spec_reader_label_unavailable` on the base and on the pre-C23 tip `860c31caf`. The C23 manuscript-language and C30 figure-precedence changes did not introduce the roster mismatch. The detached pre-C23 worktree was removed.
- `planning/family_spec/{request,contract}.py` binds required materialized columns back into the sealed survival roster. `agents/{family_spec_planner,progressive_planner}.py` uses that same roster for parsing and outline validation. `reporting/manuscript_labels.py` supplies source-bound English defaults and deterministic key humanization, and `planning/progressive_compiler.py` recognizes the owner-issued default. A genuinely unlabelled, unregistered key still raises `family_spec_reader_label_missing` with its typed name.
- `acquisition/foundation.py` rejects empty and unusable response shapes and uses the existing bounded structured retry for Web acquisition. `webserver/agent_pipeline_runs.py` records the preparation stop before adding host-required concepts, writes `diagnostics/research_pipeline_failure.json`, and exposes the typed stage, reason, attempt count, and redacted outcome in the manifest the card opens.
- `webserver/stop_next_actions.py` offers `kind=retry`, `label_key=stop_next_actions.retry`, and `params={"route":"retry","stage":"planning","operation":"prepare_data"}` alongside question revision. The saved-run card already routes this through `failed_pipeline_requires_fresh_plan` to confirmation. The UI lead can render “Prepare data again” from `operation`.

## Failing first and verification

The two new test files failed on the base. The survival tests reproduced the roster error, the missing fallback, and the absent typed concept name. The preparation tests found a single model call, an empty response that could proceed using host-required concepts, and an edit-only action. Both files pass with the fixes.

```bash
export PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD"
py=~/easyicu_dev9/venv311/bin/python
"$py" -m pytest -q -p no:cacheprovider tests/research_agent/planning/test_c39_survival_reader_labels.py --basetemp="$TMPDIR/bt_20"  # base, failed
"$py" -m pytest -q tests/webserver/test_c39_foundation_retry.py --basetemp="$TMPDIR/bt_15"  # base, failed
"$py" -m pytest -q -p no:cacheprovider tests/research_agent/planning/test_c39_survival_reader_labels.py --basetemp="$TMPDIR/bt_16"  # passed
"$py" -m pytest -q -p no:cacheprovider tests/webserver/test_c39_foundation_retry.py --basetemp="$TMPDIR/bt_17"  # passed
"$py" -m pytest -q -p no:cacheprovider tests/governance/test_arch_measure.py --basetemp="$TMPDIR/bt_19"  # passed
"$py" -m pytest -q -p no:cacheprovider -m '' tests/governance/test_research_agent_module_graph.py --basetemp="$TMPDIR/bt_18"  # passed
"$py" -m pytest -q -p no:cacheprovider tests/governance/test_figure2_versioned_ci.py --basetemp="$TMPDIR/bt_31"  # digest mismatch
"$py" -m pytest -q -p no:cacheprovider tests/governance/test_figure2_versioned_ci.py --basetemp="$TMPDIR/bt_30"  # scratch digest rebind, passed
```

## Mutation proof

Each mutation ran against an isolated source copy. All affected tests failed at the checks below.

- `test_explicit_label_for_sealed_onset_survives_retrieval` failed before its label assertion with `family_spec_reader_label_unavailable` after removing required-column retention.
- `test_missing_survival_label_uses_the_source_label_owner[source]` and `[humanized]` failed with `family_spec_reader_label_missing` after removing default binding. The humanized case also failed with `progressive_required_reader_display_labels_missing` when the compiler's owner-label check was removed.
- `test_unlabelled_unregistered_survival_column_is_named_in_the_stop` failed the reason/name tuple assertion when the typed coordinate was removed. Bypassing the missing-label guard failed the expected-exception assertion.
- `test_empty_selection_retries_before_using_required_concepts` failed `len(llm.calls) == 2` when Web retry was disabled.
- `test_exhausted_selection_writes_redacted_failure_receipt` failed the blocked/no-universe assertion when empty selection was allowed, the manifest/receipt assertion when the write was removed, and the redaction assertion when the simulated provider text was added to the receipt.
- `test_selection_failure_offers_a_preparation_retry` failed `actions[0]["kind"] == "retry"` when the typed action branch was removed.

## Integration

The Figure 2 gate passes with only the v4 scorer digest refreshed in a scratch copy. The lead must rebind `scorer_tree_sha256` in `benchmarks/figure2_canonical9/figure2_paper_rubric_v4.json` during integration. The unit's benchmark restriction leaves the branch's manifest on its prior digest. A read-only client route check accepted the retry payload. Verification used synthetic providers and the supplied diagnostic and schema metadata. Live candidate reruns require resources outside this unit's offline scope.
