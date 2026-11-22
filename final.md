STATUS: DONE

## Changes

- `tools/replay_manuscript_gates.py` checks the saved draft's evidence links and numeric bindings before running current-tip repair. It re-audits the repaired candidate and requires the host delivery receipt for a repaired editorial draft.
- `tools/replay_manuscript_repair.py` passes the saved Writer output to the production write phase and audit-repair owner in the allowlisted snapshot. It uses a digest-verified Writer scaffold when available and a checked bound draft otherwise. Model requests return the live unavailable-model failure and appear as `replay_llm_call_required`.
- The snapshot projects `cohort.provenance.exposure_group_labels` from verified grouping declarations via the context builder. An unrecoverable field is reported as `legacy_evidence_incompatible` with its registered object. Replay reports and comparisons track both replay limits independently of gate blocks.
- `tools/calibrate_manuscript_replay.py` selects audit-only replay at each producing tip. `tests/research_agent/reporting/test_replay_current_tip_repairs.py` covers current-tip repairs, both result limits, and calibration modes. Production gates and the tracked corpus baseline remain unchanged.

## Failing-first and mutation evidence

The new test file failed at base `ecaa3c7ace` and passed after the changes. Base replay lacked the repair flag, the producing-tip mode, and the comparison fields. Each isolated scratch mutation failed the corresponding test.

| Test contract | Guard removed in scratch | Failing check |
| --- | --- | --- |
| Label leak | Current-tip host repair dispatch | Outcome was outside the deliverable set |
| Unbound number | Saved numeric verification prerequisite | Outcome differed from `blocked` |
| Model refusal | Offline role records the attempted call | Typed Critic refusal entry missing |
| Grouping backfill | Return the projected context to the audit | Level labels differed from the registered declaration |
| Unrecoverable grouping | Report the missing-field classification | Outcome differed from `legacy_evidence_incompatible` |
| Producing-tip calibration | Append `--audit-only` to the historical child | Producing-tip mode assertion failed |
| Comparison | Require a gate block for `newly_blocked` | Replay-limit rows appeared in `newly_blocked` |

## Tests

Used `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD` and ran each file separately with `~/easyicu_dev9/venv311/bin/python -m pytest -q --tb=no -p no:cacheprovider --basetemp="$TMPDIR/bt_<n>" <file>`. The module-graph run included `-m ""`.

- Passed all `tests/research_agent/reporting/test_replay_*.py` files, including the synthetic calibration that exercises the producing-tip worktrees.
- Passed `tests/governance/test_static_architecture_policy.py`, `test_research_agent_module_graph.py`, `test_repository_hygiene.py`, and `test_arch_measure.py`.
- Passed `tests/research_agent/core/test_package_dependency_directions.py`.
- Passed `RUFF_CACHE_DIR="$TMPDIR/ruff" ~/easyicu_dev9/venv311/bin/ruff check tools/{replay_manuscript_gates,calibrate_manuscript_replay,replay_manuscript_repair}.py tests/research_agent/reporting/test_replay_current_tip_repairs.py` and `git diff --check`.

## Lead corpus calibration

Real-run access was excluded from this unit. Corpus delivery counts and newly blocked manuscripts versus the base remain unmeasured. Reuse the existing approved corpus and proof bundle with the following command.

```bash
PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" ~/easyicu_dev9/venv311/bin/python tools/calibrate_manuscript_replay.py \
  --corpus "$CORPUS" --pilot-root "$PILOT_ROOT" --proof-root "$PROOF_ROOT" --scratch "$TMPDIR" \
  --compare replay_baseline.json --output "$TMPDIR/c58-replay-baseline.json" \
  --diagnostics "$TMPDIR/c58-own-tip-diagnostics.json" --explain
```

Expected current-tip results for the recorded passes, pending corpus verification

- RC3 grouping case one and RC3 grouping case two each report a backfill when the registered declarations are complete. Each reports `legacy_evidence_incompatible` when the grouping declaration lacks recoverable labels. The table gate still checks contradictions after any backfill.
- RC3 primary-coverage and label case is expected to deliver `draft_with_open_items` if the registered facts cover the missing results and the host accepts the repaired draft. The Critic attempt is typed.
- RC3c display, label, and sensitivity case is expected to retain a block if the sensitivity reference still claims an unavailable result. The host rechecks the display and label repairs.
