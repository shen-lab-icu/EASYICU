STATUS: STOP historical passes still require protected cohort authority

## Changes

- `tools/replay_manuscript_gates.py` snapshots registered aggregate products, typed reader exhibits, evidence authority and attempt history. It preserves manifest times and selects execution checkpoints through the live ledger loader.
- Replay rejects protected filenames before filesystem access and checks allowlisted CSV headers before reading their payloads. A current, ledger-verified bare `.sha256` sidecar can verify a digest-only evidence link. That proof supplies no file to a numeric, table or cohort reader. Terminal summaries contain rounded or suppressed totals.
- `tests/research_agent/reporting/test_replay_archive_authority.py` adds synthetic contracts. `replay_baseline.json` contains path hashes, original and replay outcomes, and classified reason codes.

## Corpus replay and limits

- Ran the current tool with `--corpus artifacts/corpus/corpus.json --output "$TMPDIR/c48_current.json" --compare replay_baseline.json`. For each producing tip, copied the harness into a private detached worktree and ran it with that tree's source on `PYTHONPATH`, selecting the resolved entries by archived commit. Removed the throwaway worktrees.
- All recorded passes still block at their own tip. The probe profile and cited clinical semantics packet are recovered. The remaining primary-result checks ask for registered `analysis_cohort.parquet` or `cohort_analysis.parquet`. The ordinary envelope checks immutable SHA-256 and size. The host cohort check also verifies row counts and typed materialization authority. The archives lack standalone digest sidecars for these parquet products. Current Methods can also require a `cohort_flow.csv` that the explicit cohort CSV exclusion covers.
- The current-tip findings for recorded passes include integrity-class reader-label, language and empty sensitivity cross-reference findings, plus authority, table projection and numeric findings. The per-run reasons at both tips are in the baseline. The same-tip authority failures prevent attributing the blocked deliveries to current-tip regressions.
- Compared with the original replay, the corpus shows no newly blocked or delivered manuscript. That comparison starts from an all-blocked baseline. The privacy guards apply to the snapshot, and the production manuscript gates are unchanged.

## Tests and mutation proof

Commands used `PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" ~/easyicu_dev9/venv311/bin/python -m pytest <file> --basetemp="$TMPDIR/bt_<n>" --tb=no --no-header -q`, one file per invocation.

- Passed `tests/research_agent/reporting/test_replay_archive_authority.py` and the adjacent importer `tests/research_agent/reporting/test_replay_manuscript_gates.py`.
- Passed `tests/governance/test_static_architecture_policy.py`, `test_research_agent_module_graph.py`, `test_shared_owners_carry_no_benchmark_answers.py`, and `test_repository_hygiene.py`.
- All new contracts failed against the base harness before the fix. Each mutation ran the named test alone against a scratch copy of the harness.
- `test_snapshot_retains_verified_aggregate_step_product` failed at the snapshot evidence read when coefficient table admission was removed. It also failed at the step-output read when step-output copying was removed.
- `test_row_marked_csv_is_refused_before_payload_read` failed at the expected `ReplayError` when header marker rejection was removed.
- `test_row_marked_name_cannot_use_figure_exception` failed at the filesystem-access assertion when filename denial was removed.
- `test_hash_only_link_requires_matching_sidecar` failed at the mismatched-digest assertion when comparison to the registered artifact digest was removed.
- Ruff and `git diff --check` passed. The full segmented suite was outside this unit's test scope.
