# `tools/pi_engine` — Trimmed S2432 Run Harness for `engine=pi` (PM7t)

Headless S2432 run harness for EasyICU's `engine=pi` on public MIMIC-IV demo items (`DE1`, `E2_miiv`, `E3`), handing off run directories in the exact S2432 `result_contract` and `ADDENDUM_blind_review_layout.md` format.

## Responsibilities & Owners

- **Staging, metering, timing, collection, small-cell scan** — reused directly from the frozen S2432 harness (`S2432_HARNESS_DIR`: `stage.py`, `launch.py`, `meter.py`, `timing.py`, `collect.py`, `../smalln_scan.py`).
- **Tool registry & guard** — owned by PM4 (`easyicu.pi_engine.registry.{all_tools, catalog, dispatch}`) and PM5 (`easyicu.pi_engine.guard`). Imported directly by `launch_pi.py` and `gateway_pi.py` with no stub registry in production code.
- **Compute sandbox** — owned by PM5 (`easyicu.pi_engine.sandbox`). `sandbox_pi.py` retains only the harness-specific agent-namespace bwrap mount plan and pre-launch leak self-test (`leak_check.json`, verifying `baseline_s2432`, `demo_sources`, and `~/.pi/agent/auth.json` are hidden from both namespaces).
- **Host-side `openai-codex` model path** — `codex_bridge.mjs` runs host-side via `gateway_pi.py` using pi 1.6.0's `ModelRuntime` (`openai-codex`, `gpt-6-luna`, effort `medium`, credentials in `~/.pi/agent/auth.json`). Tokens never enter either bwrap namespace and are never logged. Before launching, `check_codex_model` verifies `gpt-6-luna` is available with no substitution. `PI_ENGINE_RELAY_BASE_URL` remains an optional fallback.
- **Deliverables layout bridge** — `deliverables_bridge.py` verifies `manuscript/manuscript.pdf`, `manuscript/references.bib`, and `deliverables/result_tables.json` against `work/receipts/deliverables.json` before bridging (withholding and removing unverified files), concatenates `code/**/*.py` in run order into `deliverables/analysis.py`, and writes aggregate `deliverables/run.log` (never copying `tables/`).

## One-Prompt Live Smoke (`openai-codex`)

```bash
tools/pi_engine/smoke_codex_login.sh
```

Lists available `openai-codex` model IDs, sends one short prompt to `gpt-6-luna`, and prints `ok model=<id> usage=<in>/<out>`.

## Offline Stub Dry Run

```bash
CPUS="$("$HOME/easyicu_dev9/venv311/bin/python" -B -c 'import os; print(",".join(map(str, sorted(os.sched_getaffinity(0))[:4])))')"
tools/pi_engine/run_engine_pi.sh DE1 "$PI_RUN_ROOT/pi-DE1-stub" "$CPUS" --stub --synthetic
```

## Live S2432 Launch

```bash
export S2432_LITERATURE_PACKET="$HOME/easyicu_dev9/baseline_s2432/build_lit/litpack"
tools/pi_engine/run_engine_pi.sh DE1 "$PI_RUN_ROOT/pi-DE1-s1-attempt1" 332,333,334,335
```

Pass `--arm <label>` (default `pi`), `--config-json '<EngineConfig JSON>'`, or `PI_ENGINE_RELAY_BASE_URL` for optional relay fallback.
