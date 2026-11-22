STATUS: DONE

### Diagnosis

- The synthetic family spec used the recorded requirement shape with `kind=definition`, `coverage=definition_only`, and `concepts=[]`. Its pre-change rendered error matched both saved fingerprints. The rejecting rule requires a definition to name a concept. See `artifacts/H3_rb/diagnostics/research_pipeline_failure.json:90`, `artifacts/H3_rb/diagnostics/research_pipeline_failure.json:154`, and `src/easyicu/research_agent/planning/question_requirements.py:597`.
- The standard retry renderer already included validator prose at the requirement path. The compact renderer kept the problem-count header and lost the rule text. The saved diagnostic has no prompt or response, so the exact historical prompt and the model's choice of requirement kind could not be inspected. See `artifacts/H3_rb/diagnostics/research_pipeline_failure.json:47`.
- The intervening rejection at `question_requirements[1].gap` represents an unverifiable model claim. The host checks it against typed study evidence and requests bounded reconsideration. The diagnostic omits the gap declaration, so its scientific merits could not be established. See `artifacts/H3_rb/diagnostics/research_pipeline_failure.json:22`, `src/easyicu/research_agent/agents/family_spec_planner.py:1184`, and `src/easyicu/research_agent/planning/capability_gap.py:83` and `:215`.

### Changes

- `src/easyicu/research_agent/planning/question_requirements.py` locates the existing rule at `question_requirements[5].concepts` for the reproduced error, assigns a typed reason code, and shares the rule text with the schema and written contract.
- `src/easyicu/research_agent/agents/family_spec_planner.py` preserves the rule description in the strict provider schema.
- `src/easyicu/research_agent/providers/structured_retry.py` preserves the validator message in compact feedback and removes rejected input values from structured violation rendering.
- `tests/research_agent/planning/test_definition_requirement_repair.py` covers regular and compact retry feedback, acceptance after correcting the definition, the provider schema and written contract, and input redaction.

### Failing-first and verification

```bash
export PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD"
test_file=tests/research_agent/planning/test_definition_requirement_repair.py
~/easyicu_dev9/venv311/bin/python -m pytest "$test_file" --basetemp="$TMPDIR/bt_1" -p no:cacheprovider --tb=short -q
~/easyicu_dev9/venv311/bin/python -m pytest "$test_file" --basetemp="$TMPDIR/bt_2" -p no:cacheprovider --tb=short -q
```

- Before the fix, the regular retry lacked the field path, compact retry lacked the field path and rule, the provider schema lacked the description, and validation feedback echoed the synthetic rejected value.
- After the fix, every case passed. `git diff --check` passed. Verification used offline synthetic responses.
