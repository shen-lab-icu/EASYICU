STATUS: DONE

## Merge and root cause

- Merged `s732/c157` into the RC3o base `43ce22bca` without conflicts. Removed C157's superseded report. The installed SDK moved from `0.84.1` to `1.6.0`, and npm placed `pi-agent-core` at the top level (`node_app/package-lock.json:419`). The previous tests still expected the old version, revision, and nested path. The release revision is `faac585884ae2c013a6b1400f3e9e77f10b34bac` (`install.py:20`).
- Copilot paths below are relative to `src/easyicu/webserver/pi_copilot/`. `install.py:122`, `install.py:276`, `service.py:793`, and `node_app/package{,-lock}.json` preserve the seal, locked versions, and runtime identity. `install.py:324` projects canonical Codex chat IDs.
- `node_app/src/main.mjs:1478` separates the host conversation from the provider wire transcript. `post-tool-finalization.mjs`, `research-context.mjs`, and `shell-budget.mjs` preserve tool selection, memory, and request receipts. `main.mjs:557` enables the session cache key, `main.mjs:1409` disables warming, and `provider-retry.mjs:12` selects Codex SSE with SDK retries disabled.
- Updated the Pi architecture doc, Node README and third-party notices. Kept `tools/measure_pi_copilot_cache.py`. The sealed-path audit of `git diff --name-only 43ce22bca` returned an empty list. Figure 2 v4 scorer core membership matched the base.

## Pin edits and mutation proof

The four affected test groups failed before the pin edits with the upgraded SDK installed. All passed after. Only version, source revision, and import-path expectations were edited. Tests below are under `tests/webserver/copilot/`. Receipts are in `$TMPDIR/pins-before.tsv` and `$TMPDIR/mutation-proof.tsv`.

| Test or authorized pin | Scratch mutation and observed failure |
| --- | --- |
| `test_pi_copilot_gateway.py:64` package, lock, and source revision | Reverted each dependency, override, lock or entrypoint revision independently. The assertions at `:64`, `:65`, `:66`, `:67`, and `:72` each failed. |
| `test_pi_copilot_gateway.py:186` SDK import | Restored the nested `pi-agent-core` layout. Node reported `ERR_MODULE_NOT_FOUND`, failing the return-code assertion at `:256`. |
| `test_pi_copilot_context_memory.py:224` installed package version | Restored the installed SDK version pin. The version assertion at `:224` failed. |
| `test_atomic_workspace_edit.py:189` SDK import | Restored the nested layout. The edit and write cases each failed the return-code assertion at `:242` with `ERR_MODULE_NOT_FOUND`. |
| New `test_pi_copilot_codex_registry.py:23` | Restored bare registry-key enumeration. The canonical ID assertion failed, then passed with the reader restored. |
| New `test_pi_copilot_proxy_cache.py:93` | Ran upgraded SDK without `promptCacheKeyMode`. The wire cache key assertion failed, then passed with the setting restored. |

## Verification

- Per-file command used `PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" ~/easyicu_dev9/venv311/bin/python -B -m pytest FILE -q -m "" --tb=no -rN -p no:cacheprovider --basetemp="$TMPDIR/bt_<n>"` with loopback-only networking. C157’s Copilot and Pi files and same-directory importers passed, including the C149 named-trial and typed-default checks and the C159 stage-concurrency and transport-receipt checks. Per-file receipts are under `$TMPDIR` in `unit-results.tsv`, `pins-after.tsv`, and `new-tests-after.tsv`. The merge-batch segmented suite was outside this unit's file selection.
- `test_multitable_guarded_process.py:120` failed through the logical worktree symlink. It passed on a serial rerun after `cd -P .`. See `$TMPDIR/multitable-physical.tsv`.
- `python tools/run_js_contracts.py` passed all contracts including Pi Node harnesses. `npm ci --ignore-scripts --omit=dev` used a local cache and the identical merged manifests. `npm ls --omit=dev --all` and `npm run check` passed.
- Architecture metrics matched the base, and the architecture and resource ratchets passed. Module graph, repository hygiene, static architecture policy, package dependency directions, kernel identity, Ruff on changed Python, and `git diff --check` passed. Kernel membership matched across all 578 source paths. Baseline files match the base.

## Offline manuscript replay

- Copied the archive manifest into `artifacts/corpus/corpus.json`. Ran `tools/calibrate_manuscript_replay.py --explain` with the specified proof root and private output/diagnostics, then ran it on the tip with `--compare` against my base replay. The calibrator runs `tools/replay_manuscript_gates.py` at `tools/calibrate_manuscript_replay.py:58`.
- Approximately 20 of 80 declared records resolved at each tip. The archive filter selects delivered or draft-recovery records and requires saved inputs and offline-verifiable evidence. Model-required outcomes are replay limits. All resolved records already returned blocked verdicts at the base, limiting delivery coverage. Receipts are in `$TMPDIR/replay-comparison.log` and `$TMPDIR/replay-gate-counts-by-record.json`.

| Base → tip comparison | Result |
| --- | --- |
| Newly blocked, newly delivered, newly watermarked drafts | None for every resolved record. Total deliveries stayed equal. |
| `MANUSCRIPT_REGISTERED_LABEL_LEAK` and `MANUSCRIPT_PRIMARY_RESULT_COVERAGE_INCOMPLETE` | Per-record counts stayed equal. |
| `MANUSCRIPT_UNVERIFIED_EVIDENCE` and `MANUSCRIPT_METHOD_RECORD_CONTRADICTION` | Per-record counts stayed equal. |

## Lead cache measurement

The helper passed against a synthetic SSE proxy. On the Mac, set `BASE_WORKTREE` and `UPGRADE_WORKTREE` to the absolute paths of both installed checkouts. Run with the same local proxy URL, credentials, model, and private `TMPDIR`.

```bash
export EASYICU_PI_BASE_URL EASYICU_PI_API_KEY EASYICU_PI_MODEL TMPDIR
c157_measure="$UPGRADE_WORKTREE/tools/measure_pi_copilot_cache.py"
for tree in "$BASE_WORKTREE" "$UPGRADE_WORKTREE"; do
  (cd "$tree" && PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" ~/easyicu_dev9/venv311/bin/python "$c157_measure") || break
done
```

Compare the printed `cached input share` from each run. It is `cacheRead / (input + cacheRead + cacheWrite)` at `tools/measure_pi_copilot_cache.py:69` and `:77`.
