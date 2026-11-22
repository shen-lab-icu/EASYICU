STATUS: DONE

## Changes

- `contracts/registered_event_labels.py` shares the registered event wording between planning and reporting.
- `planning/progressive_compiler.py` assigns the registered group labels before validation and plan hashing. `planning/progressive_contract.py` records replaced labels and their registered values as `display_label_replaced_by_registered`. `agents/progressive_prompt_contracts.py` tells the planner that the host owns the group-level labels.
- `reporting/manuscript_tables.py` retains the definition mismatch check. `reporting/write_phase.py`, `reporting/readiness.py`, `reporting/completion.py`, and `webserver/agent_pipeline_runs.py` carry the pre-writer block as `manuscript_table_projection_blocked`, with the concern and the action to recompile, approve, and rerun. The analysis outcome remains completed when its own checks pass.
- `tests/research_agent/planning/test_registered_event_group_labels.py` exercises the compiler receipt, the omitted-label case, and the reporting and web outcomes for a hand-corrupted label.

## Failing-first evidence

- The threshold test failed because the compiled plan retained the planner's label.
- The omitted-label test failed with `progressive_required_binary_display_labels_missing`.
- The corrupted-label test reached the blocked critique and failed because the manuscript outcome reported `research_pipeline_article_preview_delivery_unverified`.

## Verification

Before the fix, the new regression file failed as described above.

```bash
PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" ~/easyicu_dev9/venv311/bin/python -m pytest tests/research_agent/planning/test_registered_event_group_labels.py -q --tb=short --basetemp="$TMPDIR/bt_26"
```

After the fix, the regression file passed. It checks that the projection block expires when a subsequent writer attempt records a different state.

```bash
PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$TMPDIR/mpl_c26" PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" ~/easyicu_dev9/venv311/bin/python -m pytest tests/research_agent/planning/test_registered_event_group_labels.py -q --tb=short -p no:cacheprovider --basetemp="$TMPDIR/bt_28"
git diff --check
```

Verification used synthetic metadata and successful step statuses. The pilot runs and manuscript rendering were outside this verification.
