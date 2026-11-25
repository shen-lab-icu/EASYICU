STATUS: STOP Existing chunk-cap assertions need an authorized update

## Diagnosis and change

- The old eICU profile starts at 25,000 stays at both tiers (`src/easyicu/api/extraction.py:706`). SOFA-2 previously used the generic guard because it had no one-shot stop record (`:352`, `:1376`). The guard trips on RSS plus positive growth (`:1476`), so a recorded peak can sit just below the 7,168 / 10,752 MiB thresholds. The retry drops to 12,500 stays (`:1392`). The 7,152.89 / 10,738 MiB measurements include the stopped attempt and cannot identify the phase or the retry peak on their own.
- Synthetic native extraction, 12,000 invented stays, batches of 3,000 / 6,000. Tree peaks during isolated children were 672.8 / 901.0 MiB, including 420.5 / 573.4 MiB in descendants at the peak. Parent append peaked at 309.4 / 345.3 MiB. Between children, tree RSS went from 271.8 to 271.1 MiB and from 297.2 to 296.8 MiB. The worker joins before bounded Arrow append (`:4292`, `:3698`), with file metadata and the writer held across batches.
- Native parent publication follows the worker guard (`:11123`), reads `outcome.los_icu` for time bounds (`:8913`) and runs R8 on bounded frames (`:8084`, `:6654`). Synthetic outcome bounds peaked at 273.1 / 299.2 MiB, native validation with R8 at 483.3 / 498.5 MiB and canonical sort at 408.7 / 412.8 MiB. `sepsis_shared` and SOFA-1 score parquet reads belong to the separate Sepsis-3 dependency path (`:5505`).
- The app reads `los_icu` in its caller, and its guarded publication worker assembles the full frame before R8 (`src/easyicu/webserver/dataio.py:3240`, `:2875`, `:2899`). In-process batching buffers frames for concatenation (`src/easyicu/runtime/memory_manager.py:1309`, `:1336`). At 24,000 invented stays, 3,000 / 6,000 batches peaked at 446.1 / 607.8 MiB during loading. At 200,850 invented stays with 6,000 per batch, loading peaked at 985.9 MiB, concat at 1,698.2 MiB and R8 at 729.9 MiB. Synthetic source buffers represent scale, without calibrating production allocations.
- `src/easyicu/api/extraction.py` adds a full-cohort eICU SOFA-2 batched RSS profile to the stop-bound execution owner (`:374`, `:1376`, `:1740`). The 12,500-stay reference is charged the higher observed whole-run peak, plus a 2,048 MiB fixed allowance. The 80% model gives **5,244 / 6,198 / 9,059** stays and **6,552.8 / 7,372.3 / 9,830.0 MiB** at budgets 8,192 / 9,216 / 12,288 MiB. An automatic plan below the one-stay floor refuses. Both receipt paths add structured `observation` and per-event `threshold_mb`, retaining the existing flattened evidence (`:1399`, `:1576`, `:10773`).
- Invented native data published identical rows, key hash, dtypes and bytes at both tested batch sizes. The app writer also produced identical Parquet bytes at those batch sizes. Base/current comparison of 56 unaffected plan serializations was byte-identical across synthetic measured/unknown modules and real module names on synthetic cohorts, including explicit batch requests. Scratch sampler scripts and aggregate results live in the unit `TMPDIR` as `c169_*sample*`. Corpus replay is unnecessary for this extraction-only change.

## Verification

- `tests/core/test_c169_eicu_sofa2_rss_plan.py` failed seven cases on the base and passed all seven with the patch. Base and mutation runs loaded a scratch copy of the product module via `$TMPDIR/c169_mutation/pytest_overlay.py`.
- Commands used `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" ~/easyicu_dev9/venv311/bin/python -m pytest -q --tb=line -p no:cacheprovider <file> --basetemp="$TMPDIR/bt_<n>"`, one file per command. Module graph and score callback contract used `-m ""`.
- Core pass counts for `test_*.py`: `c137_stop_bound_engine_threads` 5, `extraction_performance_p8` 72, `extraction_budget_execution` 137, `extraction_rss_downgrade` 8, `native_export_batching` 5, `selected_module_refresh` 39, `extraction_module_execution_limits` 2.
- Other core pass counts: `c167_cli_extraction_budget` 6, `c167_extraction_memory_budget` 3, `grouped_web_sofa_gw1` 24, `native_grouped_export_sofa` 2, `sofa2_extraction_temporal_contract` 7, `score_module_callback_total_contract` 72 with 9 skips, `c128_eicu_other_scores_stop_bound` 4, `c124_extraction_memory_snapshot` 3, `reextract_native_export_v2` 37, `stream_resume_and_oom_evidence` 31, `c123_extraction_resource_guard` 8, `extraction_worker_failure_metadata` 5, `sepsis3_execution_mode_parity` 8.
- Governance pass counts: `research_agent_resource_baseline` 9, `static_architecture_policy` 2, `research_agent_module_graph` 16, `repository_hygiene` 5, `arch_measure` 35, `package_dependency_directions` 7, `execution_kernel_identity` 9. Web pass counts: `c167_web_extraction_memory_budget` 3, `static_frontend_ownership` 26, `extraction_resource_plan_contract` 12, `native_export_time_window` 41.
- `test_native_export_deterministic_order.py` passed all six on the stable source. Its first run overlapped edits, which made the source-inspection tests resolve stale line numbers.
- `node --test tests/js/c167_extraction_memory_setting.test.js` and `ruff check --no-cache` on the touched Python files passed. Full segmented suite belongs to the merge batch. No sealed change appears in `git diff --name-only ca0348e76`.
- `tests/core/test_extract_chunk_cap.py` has 164 passes and two legacy assertions that pass on base and fail under the intended cap. The full-request summary pins 7,570 at line 561 and the per-module map pins 25,000 for SOFA-2 at line 674. Updating those two assertions to 5,244 in a scratch copy gave 166 passes. Each then failed on base and when the product sizing cap was removed. The tracked updates require explicit authorization under this unit's scope.

| Test case | Scratch mutation | Failure |
|---|---|---|
| Full eICU plan, 8,192 / 9,216 / 12,288 | Bypass the per-stay sizing cap | Each violates `batch_size < 12_500` |
| Full eICU plan below floor | Remove minimum RSS check | Expected `ExtractionResourceBudgetExceeded` is absent |
| Other module plan bytes | Remove module membership filter | Serialized synthetic control plan differs |
| Database downgrade receipt | Remove the structured observation, then remove threshold in a separate run | `KeyError: observation`, then `KeyError: threshold_mb` |
| Publication downgrade receipt | Remove the structured observation, then remove threshold in a separate run | `KeyError: observation`, then `KeyError: threshold_mb` |

## Lead gates

Set `EICU_SOURCE` to the sealed source and `C169_GATE_DIR` to a fresh private destination. The monitor JSON records tree peak and wall time. Compare the approved r14 row count and key multiset, require no RSS downgrade, and cap measured peaks at 6,696 MiB for the explicit API and 10,044 MiB for the app scope. Real-data verification remains lead-owned.

```bash
export EICU_SOURCE C169_GATE_DIR TMPDIR="$C169_GATE_DIR/tmp" EASYICU_HOME="$C169_GATE_DIR/state"
mkdir -p "$TMPDIR"
export PY="$HOME/easyicu_dev9/venv311/bin/python" PYTHONPATH="$PWD/src:$PWD${RUN_WW3_GUARD:+:$RUN_WW3_GUARD}"
systemd-run --user --scope -p MemoryMax=8G -p MemorySwapMax=0 "$PY" tools/run_with_memory_evidence.py --interval .05 --rss-limit-mb 7440 --output "$C169_GATE_DIR/api-memory.json" -- "$PY" -c '
import os
from easyicu import extract_database
extract_database("eicu", data_path=os.environ["EICU_SOURCE"], output_dir=os.path.join(os.environ["C169_GATE_DIR"], "api"), resource_budget_mb=8192, modules=["sofa2_score", "outcome"], verbose=False)
' >/dev/null 2>&1
systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0 "$PY" tools/run_with_memory_evidence.py --interval .05 --rss-limit-mb 11160 --output "$C169_GATE_DIR/app-memory.json" -- "$PY" -c '
import os
from types import SimpleNamespace
from easyicu.webserver.dataio import make_export_runner
make_export_runner(os.environ["EICU_SOURCE"], "eicu", modules=["sofa2_score", "outcome"], export_format="parquet", out_dir=os.path.join(os.environ["C169_GATE_DIR"], "app"), include_feature_definitions=False)(SimpleNamespace(emit=lambda event: None))
' >/dev/null 2>&1
```
