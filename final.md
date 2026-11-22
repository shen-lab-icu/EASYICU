STATUS: DONE

## Changes

- `src/easyicu/webserver/agent_pipeline_runs.py:8594` keeps long-panel materialization enabled for a signed trajectory with verified patient grouping. The grouped materializer applies the same stay-key mapping to the cohort and panel. The launch also retains the design's trajectory concepts when it rebuilds the reviewed materialization roster.
- `src/easyicu/webserver/execution_failure.py:190` preserves the stable fallback reason and records the deepest available EasyICU `module:line`, an allowlisted exception type, and the observed phase and step. It checks enclosing tracebacks when a lower-layer exception has no EasyICU frame.
- `src/easyicu/webserver/agent_pipeline_runs.py:1171` projects those fields from the host boundary and exception chain. Initial-run and review-resume diagnostics keep them in the private receipt with bounded code coordinates.
- `src/easyicu/research_agent/execution/phase.py:1200` records entry into Execute before input binding and preflight can raise.
- `tests/webserver/test_pipeline_operation_failure_and_grouped_trajectory.py` covers the cause and location, disclosure bounds, preflight phase, and the signed grouped route.

## Reproduction and limits

- The archived H3 `agent_plan.json` and scientific plan review describe a signed mixed-mode trajectory plan with patient clustering. The copied checkpoints, gates, and manifests end at human review. The historical execution exception and its exact location remain unverified.
- The synthetic Web launch reproduced the grouped acquisition defect. The launcher suppressed the long panel, and the signed projection failed while reading its provenance in `src/easyicu/webserver/trajectory_runtime_projection.py:190`. The same launch reached signed projection after the fix.
- Separate synthetic smoke checks verified matching stay keys and both materialization authorities, and ran representation, mixed-mode candidate selection, and patient-clustered stability successfully.

## Tests

```bash
PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1 \
  ~/easyicu_dev9/venv311/bin/python -m pytest \
  tests/webserver/test_pipeline_operation_failure_and_grouped_trajectory.py \
  --basetemp="$TMPDIR/$case_dir" -p no:cacheprovider --tb=no -q
```

- `case_dir=bt_1` failed first on each new test. The wrapper lost the owner's frame and type, generated traceback metadata leaked, Execute preflight was attributed to planning, and grouped launch disabled the panel. Private scratch log `c5_red.log`.
- `case_dir=bt_3` reproduced the added review-resume privacy assertion before that projection was fixed. Private scratch log `c5_review_red.log`.
- `case_dir=bt_4` passed the complete targeted file. Private scratch log `c5_final_green.log`.
- `git diff --check` and targeted Ruff undefined-name checks passed. Only the new test file was run with pytest.

## UI copy

`src/easyicu/webserver/static/js/screens-guided-pi-error-text.js:827` already asks the user to send the failure receipt to support. If this copy is revised, show the observed phase and step when available and say the receipt includes any available source location. Suggested fallback wording is “EasyICU stopped on an internal error. Send the failure receipt to support and retry after the fix.”
