# `tools/pi_engine` — S2432 Run Harness for `engine=pi` (PM7)

Headless and app-mode harness for running S2432 pilot items (`DE1`, `E2_miiv`, `E3`) through EasyICU's `engine=pi` on public MIMIC-IV demo data and handing off run directories to 51bf's scorer in the exact same contract as arms A, B, and C.

## Architecture & Reused Components

- **Staging, metering, timing, collection, small-cell scan** — reused directly from the frozen S2432 harness (`~/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_art_180_s2432/harness/`: `stage.py`, `launch.py`, `meter.py`, `timing.py`, `collect.py`, `result_contract.md`, and `../smalln_scan.py`). Override with `S2432_HARNESS_DIR` if needed.
- **Headless pi 1.6.0 launcher & bwrap isolation** — adapted from C180's P launcher (`~/workspace/claude-ws/_wt/s732c180/w/spike/harness/`):
  - Separate `--unshare-all --cap-drop ALL` `bwrap` namespaces for the pi agent and for compute/tool execution.
  - Pre-launch leak self-test (`leak_check.json`) verifying `~/easyicu_dev9/baseline_s2432` (`sealed_ref*`, `build_ref*`, `*score*`, `*review*`, etc.), `demo_sources`, and the host S2432 harness directory are hidden from both namespaces.
  - Read-only pi 1.6.0 `node_modules` from `~/easyicu_dev9/m1/code_b1a43dbee/src/easyicu/webserver/pi_copilot/node_app/node_modules` (no npm download).
- **Tool registry & skills** — `registry_bridge.py` automatically delegates to `easyicu.pi_engine.registry.{all_tools, catalog, dispatch}` and PM4's research prompt once PM4 lands, and loads enabled skills from `src/easyicu/pi_engine/skills/*.md` (PM2). Until PM4 lands, it discovers whichever `src/easyicu/pi_engine/tools_*.py` / `validators.py` / `sandbox.py` modules exist and falls back to contract-compliant stub tools (`pe_data_describe`, `pe_results_write`, `pe_validators_check`, `pe_sandbox_run_python`), still routed through `easyicu.pi_engine.guard`.
- **Deliverables bridge** — `deliverables_bridge.py` maps `work/results/result_tables.json` (`ResultsDocument`), `work/manuscript/*`, `work/code/*`, and `work/receipts/run_receipt.json` into `work/deliverables/` so S2432's `collect.py` validates all five artifacts identically to arms A/B/C.

## 1. Offline Stub Dry Run (No Provider)

Run offline preflight with the real pi 1.6.0 client, bwrap sandboxes, leak self-test, stub model, and S2432 collector:

```bash
export PI_RUN_ROOT="$HOME/easyicu_dev9/runs_pi_preflight"
mkdir -p "$PI_RUN_ROOT"
CPUS="$("$HOME/easyicu_dev9/venv311/bin/python" -B -c 'import os; print(",".join(map(str, sorted(os.sched_getaffinity(0))[:4])))')"

tools/pi_engine/run_engine_pi.sh DE1 "$PI_RUN_ROOT/pi-DE1-stub" "$CPUS" --stub --synthetic
```

Verify the run root contains:
- `leak_check.json` (`agent_hidden: true`, `compute_hidden: true`)
- `meter.json` (`requested_model: "gpt-6-luna"`, `effort: "medium"`, `model_receipt: "matched"`, `small_cells: "clear"`)
- `timing.json` (S2432 per-call timing split)
- `collect.json` (`five_artifacts_valid: true`, `privacy.flagged: false`, `privacy.review_inputs_clear: true`)
- `guard.jsonl`, `work/guard_log.jsonl`, `work/receipts/run_receipt.json`, and `work/deliverables/{manuscript.pdf,references.bib,result_tables.json,analysis.py,run.log}`

## 2. Live S2432 Launch Commands (Cores 332–347)

Set the frozen literature packet, metered `gpt-6-luna` Responses relay, and optional credential/proxy settings matching the S2432 harness:

```bash
export PI_RUN_ROOT="$HOME/easyicu_dev9/runs_pi_s2432"
export S2432_HARNESS_DIR="$HOME/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_art_180_s2432/harness"
export S2432_LITERATURE_PACKET="$HOME/easyicu_dev9/baseline_s2432/build_lit/litpack"
export PI_ENGINE_NODE_MODULES="$HOME/easyicu_dev9/m1/code_b1a43dbee/src/easyicu/webserver/pi_copilot/node_app/node_modules"

# Metered Responses-compatible relay (must end in /v1). Keep any API key in host env only.
export PI_ENGINE_RELAY_BASE_URL="http://127.0.0.1:PORT/v1"
# export PI_ENGINE_RELAY_API_KEY="..."        # if relay requires Bearer auth
# For remote relays, gateway_pi.py automatically inherits HTTP_PROXY/HTTPS_PROXY
# from the environment or the first same-UID Codex app-server/exec process
# (same mechanism as S2432 harness/launch.py).

# Pin Node binary hash across attempts (recommended, matching C180 RUNBOOK):
export PI_ENGINE_NODE="$(command -v node)"
export PI_ENGINE_NODE_SHA256="$(sha256sum "$PI_ENGINE_NODE" | cut -d ' ' -f1)"

mkdir -p "$PI_RUN_ROOT"
```

### Parallel launch across cores 332–347 (four 4-core S2432 slots)

Cores `332–347` provide four 4-core `S2432_CPUS` slots (`332,333,334,335`, `336,337,338,339`, `340,341,342,343`, and spare `344,345,346,347`):

```bash
# Run all three MIMIC-IV demo pilot items concurrently (one 4-core slot each):
tools/pi_engine/run_engine_pi.sh DE1     "$PI_RUN_ROOT/pi-DE1-s1-attempt1"     332,333,334,335 &
tools/pi_engine/run_engine_pi.sh E2_miiv "$PI_RUN_ROOT/pi-E2_miiv-s1-attempt1" 336,337,338,339 &
tools/pi_engine/run_engine_pi.sh E3      "$PI_RUN_ROOT/pi-E3-s1-attempt1"      340,341,342,343 &
wait
```

Or sequentially on one 4-core slot (`332,333,334,335`):

```bash
for qid in DE1 E2_miiv E3; do
  tools/pi_engine/run_engine_pi.sh "$qid" "$PI_RUN_ROOT/pi-${qid}-s1-attempt1" 332,333,334,335
done
```

### Optional Ablation Config

Pass any `EngineConfig` ablation toggles via `PI_ENGINE_CONFIG_JSON` or `--config-json`:

```bash
tools/pi_engine/run_engine_pi.sh E2_miiv "$PI_RUN_ROOT/pi-E2_miiv-raw" 344,345,346,347 \
  --config-json '{"engine":"pi","raw_tables_mode":true}'
```

### Handoff to 51bf's Scorer

Each completed `<RUN_DIR>` is self-contained and matches arms A/B/C:
- `work/deliverables/{manuscript.pdf,references.bib,result_tables.json,analysis.py,run.log}`
- `collect.json` (S2432 structural validation + aggregate privacy scan)
- `meter.json` (35-min cap, token usage, resolved model receipt, `small_cells` disposition)
- `timing.json` (S2432 model vs. tool wall-time breakdown)
- `leak_check.json`, `guard.jsonl`, `work/guard_log.jsonl`, `work/receipts/run_receipt.json`

Never share flagged or unscanned artifacts outside the private run root.

## 3. Secondary Path (After PM4): Real-App `engine=pi` Driver Note

Once PM4 wires `EASYICU_ENGINE=pi` into `webserver/pi_copilot/service.py`, `tools.py`, and `main.mjs`, the same S2432 items can be driven through the live web app reusing the Arm C demo-driver pattern (`~/easyicu_dev9/demo_drive/drive_dev9.py` and `chain_armc_s2432.sh`):

1. **Launch a dedicated demo-only app instance** from branch `s732/pi-engine` with:
   - `EASYICU_ENGINE=pi` (enables `pe_*` tool routing and research prompt; disables `easyicu_run`).
   - `DEV9_CREDENTIALED_OK` **unset** (public MIMIC-IV demo only; never mount sealed references).
   - Model pinned to `gpt-6-luna` at `thinking_level=medium`, live web literature search disabled, offline literature packet mounted read-only.
2. **Drive the three pilot items** using the unchanged S2432 bank JSON (`questions_baseline_demo.json`, which carries the exact bank wording + shared delivery paragraph):
   ```bash
   BANK="$HOME/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_art_180_s2432/harness/questions_baseline_demo.json"
   DRIVE="$HOME/easyicu_dev9/demo_drive"
   for qid in DE1 E2_miiv E3; do
     APP_RUN="$HOME/easyicu_dev9/runs_pi_app/piapp-${qid}-s1-attempt1"
     env -u DEV9_CREDENTIALED_OK PILOT="$DEMO_PILOT" QUESTIONS="$BANK" \
       "$HOME/easyicu_dev9/drive_venv/bin/python" "$DRIVE/drive_dev9.py" "$APP_RUN" "$qid"
   done
   ```
   *(Note: because `engine=pi` has no legacy pipeline confirmation cards, `drive_dev9.py` will run straight through to session completion without card approvals; verify that `drive_dev9.py`'s idle/completion check recognizes the pi session's final assistant message and exported workspace artifacts.)*
3. **Collect for 51bf scoring**: after each app run finishes, copy/link the study's pi workspace (`tables/`, `results/`, `manuscript/`, `code/`, `receipts/run_receipt.json`, `guard_log.jsonl`) into `<APP_RUN>/work/`, run `deliverables_bridge.bridge_deliverables(...)` to populate `<APP_RUN>/work/deliverables/`, and run S2432 `collect.py` + `smalln_scan.py` to produce `collect.json` alongside the app's native receipts.
