STATUS: DONE

Base 92a8b37e2, finding VERIFIED. `src/easyicu/api/extraction.py:9601,9667,9848,10058` made the guard and stop-bound limits conditional on an explicit budget. `src/easyicu/webserver/routes/jobs.py:204` dispatched to `src/easyicu/webserver/dataio.py:2847,3072,3151`, which planned then loaded concepts directly. The CLI lives under `src/easyicu/scripts/extract_features.py:139,412,664,669`. Its minute API call omitted the budget and ordinary groups used a resolver directly. The release launcher keeps its explicit 8 GiB default (`scripts/releases/EX-A03_refresh_selected_modules.py:162,1738`).

- Shared extraction guard chosen. Routing through standalone native publication would replace the app's output and evidence path. The existing app owns module projection, availability, LOS bounds and publication (`dataio.py:2851,2964,3289`). Its isolated workers and the CLI reuse the API's stop-bound decision, RSS sampling, limits and downgrade sizing (`extraction.py:1345,1360,1401,1476`). The worker stages module files and hands metadata back to the same app publisher. Job cancellation stops the active worker tree. Embedded process-local loader or writer replacements retain their local call path.
- `runtime/memory_manager.py:247` resolves 75% of effective total memory and attaches the existing effective-memory manifest. The detected plan uses current headroom when lower. The app and CLI record budget provenance and guard receipts. The native API adds provenance for detected defaults and when supplied by the CLI, preserving explicit-budget receipt fields. The explicit adaptive API option retains its experimental planner.
- `webserver/settings.py:178,438`, `routes/jobs.py` and `static/js/screens-settings.js:91` add the advanced MiB setting, detected default display and above-limit confirmation. `scripts/extract_features.py` adds the flag, guards ordinary CSV groups and passes the budget into native exports. Its module selector accepts registered hourly modules for native output. `docs/extraction_resource_strategy.md:141` includes the measured eICU timings.

### Verification

The synthetic eICU demo export matches the base file set, row totals, key hash, table bytes and content-addressed column sidecar. Provenance implementation digests reflect the code changes. The deterministic API plans and guard receipts at 8192 and 12288 MiB matched the base byte for byte in the scratch comparison. All extraction verification used synthetic data.

Python from `~/easyicu_dev9/venv311/bin/python` with `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD` and one `-m pytest <file> -q --basetemp=$TMPDIR/bt_<n>` per test file. Each new Python and JS test failed on the base and passed on the branch. The JS suite (`tools/run_js_contracts.py`) and ruff on touched Python files passed.

| New test | Scratch mutation | Failing assertion |
|---|---|---|
| Core budget owner | Used host total in the default | Detected cgroup budget |
| Core API identity, both values | Removed the stop-bound RSS fraction | Explicit stop-bound threshold |
| App default worker | Removed stop-bound worker selection | Guard threshold |
| App demo parity | Bypassed isolated guard execution | Guard receipt for demo module |
| Settings round-trip | Removed above-limit confirmation | Unconfirmed setting must return a refusal |
| CLI invalid budgets, all cases | Replaced positive parser with float | Invalid flag must raise usage error |
| CLI ordinary CSV | Disabled the worker RSS threshold | Guard receipt threshold |
| CLI minute export | Dropped budget and provenance handoff | Forwarded flag value |
| JS advanced setting | Bypassed over-limit confirmation | No save after decline |

Verification accounted for 220 adjacent files under the repository marker policy. The remaining failures matched the documented baseline or environment entries. The named API, CLI, settings, export/jobs, native batching, RSS downgrade, stream resume and OOM checks passed. Bucket storage passed across the original and independently selected cases. The remaining repeat was stopped after coverage was verified.

Governance, module graph with `-m ""`, kernel identity, dependency directions, resource baseline and C161's native refusal diagnostics passed. Kernel membership is 578 on both trees. Sealed files and ratchets retained their base state. Corpus replay was unnecessary because the changes concern extraction only.

Per-file results and evidence are in `/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_167/adjacent-final.tsv` and the private `logs/` directory. Known outcomes follow `KNOWN_FAILURES.md:12,13,17`.

Both layout audits were attempted against a local server. Chromium exited during startup before either audit could measure the page. The executable Settings UI contract passed. Approved local demo archives were unavailable. Full real-data acceptance is reserved for the lead.

### Lead commands

Set `EICU_DATA`, `EICU_APP_OUT` and `EICU_CLI_OUT` to the approved source and output paths inside the test environment. Both commands use the detected default.

```bash
PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" ~/easyicu_dev9/venv311/bin/python -c 'import os; from types import SimpleNamespace; from easyicu.webserver.dataio import make_export_runner; make_export_runner(os.environ["EICU_DATA"], "eicu", modules=["vitals"], export_format="parquet", out_dir=os.environ["EICU_APP_OUT"], create_run_subdir=True)(SimpleNamespace(emit=lambda _: None, cancel_requested=False))' >/dev/null
```

```bash
PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" ~/easyicu_dev9/venv311/bin/python -m easyicu.scripts.extract_features extract --sources eicu --data-dirs "$EICU_DATA" --output "$EICU_CLI_OUT" --modules demographics outcome ventilator --log-level ERROR >/dev/null
```
