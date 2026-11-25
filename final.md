STATUS: DONE

- The worker-local LRU evicted GCS/AVPU and ungridded RASS between score branches. qSOFA consumes GCS directly and NEWS/MEWS reach it via AVPU. GCS loads the ETT/sedation input, which forwards ungridded RASS. The later branch reran this chain in the same nested worker and patient batch. The parent’s `keep_cache` was outside the spawned attempt. No batch retry occurred. [App](src/easyicu/webserver/dataio.py#L3180), [LRU](src/easyicu/concept/__init__.py#L1185), [forwarding](src/easyicu/concept/__init__.py#L9791), [nested batching](src/easyicu/api/concepts.py#L1784).
- Synthetic full module selection through `make_export_runner`, with guarded spawn on the launch and fixed tips. Over 10 batches, release base `92a8b37e2` loaded RASS 10 times, launch tip `3df9e2f2a` loaded it 20 times, and the fix loaded it 10 times. The guarded reproduction scaled the resolver cap to 6,250 bytes for the small fixture. At 4,500 bytes the launch tip loaded RASS 30 times and the fix still loaded it 10 times. All runs published 100 rows and matching SHA-256 for each CSV.
- `concept/__init__.py` prioritizes repeated dependency results and exact ungridded forwarded inputs within the existing resolver LRU. The keys include the source and batch scope, and results clear on resolver-call exit. The guarded laptop profile charges them to the existing 512 MiB per-resolver estimate. Large entries can be refused or evicted. [Budget](src/easyicu/api/extraction.py#L202), [release](src/easyicu/concept/__init__.py#L2941).
- `runtime/memory_manager.py` carries up to 256 unmapped schemas between batches and module workers. Each lookup still checks the live dictionary mapping. The transferred schemas contain column names and type information. [Schema lookup](src/easyicu/concept/__init__.py#L3124), [cap](src/easyicu/runtime/memory_manager.py#L44).
- `api/concepts.py`, `runtime/memory_manager.py` and `webserver/dataio.py` publish `module_execution` in the export job result. Fields are `wall_seconds`, `planned_batches`, `executed_batches` (completed in the published attempt), and `keep_cache_by_source_table` with resolver lookup hits/misses. Wall time includes retries and publication. These measurements live only in the job result. [Job result](src/easyicu/webserver/dataio.py#L3514).
- Kernel membership is identical. `api/concepts.py`, `concept/__init__.py` and `runtime/memory_manager.py` are members. `webserver/dataio.py` is outside the kernel. Rebuild the image. No manuscript gate changed. S2023 replay is inapplicable. Sealed files and ratchets were untouched.

## Nested worker

- Reachable product failure on valid raw eICU CSV with an all-numeric diagnosis code column. The CSV path inferred numeric data and the comorbidity loader called `.str.split`. The child exited with code 1 and `comorbidity_load_failed:elixhauser`. The parent raised `ConceptExtractionUnavailable` at `subprocess_batch_load`. `other_scores` includes special comorbidity concepts, so any plan smaller than the cohort enters the nested subprocess path even under the guarded worker's in-process preference. The fixture now uses a valid alphanumeric ICD token and completes. The raw CSV ingestion defect remains, and #742's lap8 failure has no confirmed matching reason. [Dispatcher](src/easyicu/api/concepts.py#L1784), [CSV read](src/easyicu/datasource.py#L2038), [parser](src/easyicu/scores/comorbidity.py#L1268), [worker](src/easyicu/runtime/memory_manager.py#L1079).

## Tests and mutation proof

- Commands used `PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" ~/easyicu_dev9/venv311/bin/python -m pytest -q --tb=line -p no:cacheprovider "$file" --basetemp="$TMPDIR/bt_$label"`, one file at a time. The new file is `tests/webserver/test_c167_export_cache_reuse.py`. Each test failed on the pristine launch tip and passed on the fix.
- Both C167 owner files, C123/C128/C137, and B6 passed. The focused eICU B6 byte checks passed again on the final patch. The sparse-source failures also reproduced on the launch tip and are listed in `KNOWN_FAILURES.md`. The selected r14-linked support tests encountered the listed missing frozen contract. [Per-file adjacent results](</home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_167bd2/tmp/c167-adjacent-results.txt>).
- Scores/parity and governance commands used the same prefix and one file each. `test_score_module_callback_total_contract.py` and `test_research_agent_module_graph.py` passed with `-m ""`. The remaining cache/parity owners, source-config, static architecture, repository hygiene, arch measure, package dependency directions and kernel identity files passed. `~/easyicu_dev9/venv311/bin/ruff check --no-cache` passed on all edited Python files. The lead owns the real demo/full-eICU gates and the merge batch's full segmented suite. The external r14 harness was unavailable in this tree.

| New test | Guard removed in scratch | Failing assertion |
|---|---|---|
| `test_guarded_batches_reuse_shared_inputs_and_unmapped_schema` | Shared-result admission and separately unmapped-schema admission | Per-batch load ceiling and single unmapped note |
| `test_shared_inputs_preserve_release_base_rows_and_bytes` | Source-table cache lookup | Positive cache hits during byte comparison |
| `test_module_execution_aggregates_live_outside_export_manifest` | Nested-worker cache receipt collection | Nonempty per-table diagnostics |

## Lead and #742 app gates

Use the local app API, matching archived baselines and separate INFO logs. Export `{DEMO,FULL}_{API,SOURCE,OUT,BASE_MANIFEST,INFO_LOG}`.

```bash
~/easyicu_dev9/venv311/bin/python - <<'PY_GATE'
import json, os, time, urllib.request
from pathlib import Path
def request(api, path, body=None):
    payload = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(api.rstrip("/") + path, payload, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as response:
        return json.load(response)
def inventory(path):
    items = json.loads(path.read_text())["files"]
    assert len(items) == 2 and {f["file"] for f in items} == {"ventilator.csv", "other_scores.csv"}
    return sorted((f["file"], f["rows"], f["sha256"]) for f in items)
for tag, db in (("DEMO", "eicu_demo"), ("FULL", "eicu")):
    api, source, out, base, log = (os.environ[tag + "_" + key] for key in ("API", "SOURCE", "OUT", "BASE_MANIFEST", "INFO_LOG"))
    request(api, "/api/settings", {"extraction_memory_budget_mb": ""})
    job = request(api, "/api/jobs/extract", dict(path=source, database=db, out_dir=out, modules=["ventilator", "other_scores"], format="csv"))
    while (status := request(api, "/api/jobs/" + job["job_id"]))["status"] in {"queued", "running"}:
        time.sleep(30)
    assert status["status"] == "done", "app extraction did not finish"
    result = status["result"]
    assert inventory(Path(result["out_dir"]) / "_manifest.json") == inventory(Path(base)), "export rows or hashes differ"
    receipt = result["module_execution"]
    (Path(out) / "module-execution.json").write_text(json.dumps(receipt))
    with Path(log).open() as handle:
        loads = sum("Loading concept 'rass'" in line for line in handle)
    print(tag, "rows/hash match, RASS loads", "<10" if loads < 10 else 10 * ((loads + 5) // 10))
    assert 0 < loads <= receipt["other_scores"]["executed_batches"], "RASS load gate"
PY_GATE
```
