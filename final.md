STATUS: STOP archived same-tip calibration and corpus deltas require the lead's server run

## Changes and authority

- `tools/build_replay_cohort_proofs.py` selects protected products from the current evidence and checkpoint ledgers. It streams bytes for SHA-256 and size and reads only parquet footer metadata. CSV dimensions are `unavailable`. It publishes a private proof bundle atomically without copying a protected file.
- `tools/replay_cohort_authority.py` and `tools/replay_manuscript_gates.py` use those proofs at the existing verifier boundaries. The ordinary Writer envelope requires a unique current registered artifact with matching SHA-256 and byte size. The `.sha256` sidecar supplies those observations. Missing, malformed, or mismatched proofs block with typed reasons.
- The historical host verifier requires the sealed cohort digest, a separate matching digest on the canonical cohort, and canonical parquet rows equal to its inline checkpoint count. The `.sha256` and `.footer.json` sidecars supply these observations. The host still checks flow reconciliation against the registered aggregate `cohort_analysis_flow.csv` when declared.
- The host's typed lane additionally requires a matching inline and registered materialization reference, the locked cohort definition, and the canonical provenance selector, typed authority receipt and column metadata. The snapshot supplies those aggregate files. The proofs supply digest, size, dimensions and footer schema hash for comparison with the sealed receipt. Replay relies on the registered receipt for ordered-subset and row-identity provenance. The live verifier and STRICT evidence rules are unchanged.
- Methods can read registered `cohort_flow.csv` when its header matches the aggregate flow schema and its bytes match the registered digest. Proofs never serve as table or numeric input. Replay reuses each selected tip's gate source and fails closed if the adapted host read boundary changes.
- `tools/calibrate_manuscript_replay.py` uses private detached checkouts and removes them after replay. It writes a path-hashed baseline only after the recorded passes pass at their producing tips. It can save path-hashed findings when calibration stops.

## Lead-only offline commands

Run from this worktree on the server, with a fresh private proof root. The single-run helper accepts a resolved pipeline directory and a new or empty snapshot destination. The bulk preparation command places each bundle under the canonical run-path hash expected by replay.

```sh
export PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD"
~/easyicu_dev9/venv311/bin/python tools/build_replay_cohort_proofs.py --run-dir "$run_dir" --snapshot-dir "$snapshot_dir"
~/easyicu_dev9/venv311/bin/python tools/calibrate_manuscript_replay.py --prepare-proofs --corpus artifacts/corpus/corpus.json --proof-root "$TMPDIR/c50_corpus_proofs"
~/easyicu_dev9/venv311/bin/python tools/calibrate_manuscript_replay.py --corpus artifacts/corpus/corpus.json --proof-root "$TMPDIR/c50_corpus_proofs" --scratch "$TMPDIR" --compare replay_baseline.json --output replay_baseline.json --diagnostics "$TMPDIR/c50_same_tip_findings.json"
```

The worker used only synthetic archives. Newly blocked and newly delivered corpus manuscripts, their causes, and delivery preservation are unverified. The checked-in baseline remains C48's. It includes a same-tip `untraced_numerics_present` finding whose resolution still needs the server replay. Gates touched are replay admission of immutable protected envelope artifacts, host cohort receipts and count reconciliation, and registered aggregate Methods flow tables. The current-tip comparison runs only after same-tip calibration succeeds.

## Tests and mutation evidence

Used the requested interpreter and `PYTHONPATH` above. Each invocation was `-m pytest <file> --basetemp="$TMPDIR/bt_<n>" --tb=short --no-header -q`, with `--tb=no` for failing-first. All contracts in `tests/research_agent/reporting/test_replay_protected_cohort_proofs.py` failed on the base checkout and passed with this change. The synthetic calibration exercised both historical tips and current-tip replay.

- `test_proof_builder_decodes_no_rows` failed at the forbidden reader assertion after adding `ParquetFile.read()`.
- `test_envelope_requires_proof_digest_and_size` failed at the missing-proof reason assertion after removing its typed handling. It also failed at the expected digest and size errors when each comparison was removed independently.
- `test_host_uses_canonical_footer_and_registered_flow` failed at the expected row-count error when the host footer comparison was removed.
- `test_flow_role_rejects_unrecognized_headers` failed at the expected unsafe-file error when the flow header check was removed. It also failed at the expected digest error when the flow digest check was removed.
- `test_calibration_uses_both_tips_before_replacing_baseline` failed at the expected same-tip error when the continuation guard was removed.
- `test_materialization_receipt_binds_the_observed_schema` failed at the expected schema error when the footer-to-receipt schema comparison was removed.

Each mutation ran only its named test in a private scratch copy. The adjacent `tests/research_agent/reporting/test_replay_archive_authority.py` and `test_replay_manuscript_gates.py` passed separately. The selected `tests/governance/` files passed their enabled checks: `test_static_architecture_policy.py`, `test_research_agent_module_graph.py`, `test_shared_owners_carry_no_benchmark_answers.py`, `test_repository_hygiene.py`, and `test_current_foundation_lock.py`. Ruff and `git diff --check` passed. The full segmented suite was outside the unit's per-file test scope.
