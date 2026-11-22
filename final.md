STATUS: DONE

## Changes

- `tools/replay_manuscript_gates.py` snapshots allowlisted archive inputs in private scratch and replays the manuscript quality, section, reader-label, STRICT binding, causal, completion and host-delivery checks. Its `--help` documents run, corpus and comparison inputs.
- `tests/research_agent/reporting/test_replay_manuscript_gates.py` adds synthetic contracts for passing delivery, label leakage, untraceable values, mismatched bindings and refusal of archive symlinks.
- `replay_baseline.json` records the hash-only corpus baseline. The base is `3936c5e89`. Base history has no C40-tagged commit. The tool uses the integrity/editorial classification table already present in the base.

## Verification

```bash
export PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD"
~/easyicu_dev9/venv311/bin/python -m pytest -q --tb=short tests/research_agent/reporting/test_replay_manuscript_gates.py --basetemp="$TMPDIR/bt_1"
~/easyicu_dev9/venv311/bin/python -m pytest -q --tb=short tests/research_agent/reporting/test_replay_manuscript_gates.py --basetemp="$TMPDIR/bt_8"
~/easyicu_dev9/venv311/bin/python tools/replay_manuscript_gates.py --corpus artifacts/corpus/corpus.json --output replay_baseline.json
~/easyicu_dev9/venv311/bin/python tools/replay_manuscript_gates.py --corpus artifacts/corpus/corpus.json --compare replay_baseline.json --output "$TMPDIR/final_compare.json"
```

Every contract failed first with `ModuleNotFoundError` for the replay tool. All contracts passed with the tool present. The repeated corpus replay had identical rows and an empty comparison. Synthetic smoke checks verified that modifying a receipted host-delivery file blocks delivery and that comparison reports transitions in both directions. Ruff and the module-graph baseline comparison passed.

Each mutation ran the named test alone against a scratch copy of the tool, with its own `--basetemp`. Every targeted test failed.

| Test | Guard removed | Failing assertion |
| --- | --- | --- |
| `test_saved_manuscript_passes` | Forwarding the verified readiness decision to completion | Expected `passed`, observed `blocked` |
| `test_registered_label_leak_blocks` | Adding blocking reader-label findings | Expected `blocked`, observed `draft_with_open_items` |
| `test_mismatched_number_blocks` | Propagating the STRICT numeric refusal | Expected `blocked`, observed `passed` |
| `test_number_cannot_borrow_another_registered_binding` | Comparing the saved and freshly bound numeric sources | Expected `blocked`, observed `passed` |
| `test_snapshot_refuses_symlink_before_open` | Checking for a regular single-link file before opening | Expected the typed replay refusal. The no-follow open raised `OSError` first. |

## Corpus on the base tip

The lead's attributed corpus manifest resolved to 17 runs. Replay classified 17 as blocked and delivered zero. The remaining archived stops stayed blocked. The originally delivered cases changed as follows.

| Path hash prefix | Original → replay | Findings in addition to unavailable evidence and primary-result authority |
| --- | --- | --- |
| `333c622adb5e` | passed → blocked | Unverified table projection and a number the replay could not trace |
| `70a312c36f55` | passed → blocked | Registered label leak and unavailable Methods fact authority |
| `7768ec9c193c` (RC3c) | passed → blocked | Registered label leak and display language mismatch |
| `90bd8d2a991b` | passed → blocked | Unverified table projection |

The unavailable sources limit delivery comparisons. Replay cannot certify the historical deliveries from the permitted files. A numeric refusal with a missing source needs the permitted source evidence before it can establish an incorrect value. C44 changes the replay harness only. The repeat comparison found no newly blocked or newly delivered run versus this base replay.
