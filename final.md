STATUS: STOP Existing Copilot test pins and import paths require an edit-scope exception

## Upgrade and cache
- Pi `0.84.1` → `1.6.0`. `node_app/package.json:13` and `node_app/package-lock.json:419` pin the production graph, including new Pi dependencies. Release commit `faac585884ae2c013a6b1400f3e9e77f10b34bac` comes from npm provenance. All `node_app` paths below are under `src/easyicu/webserver/pi_copilot/`.
- The runtime seal hashes the updated inputs and checks the locked package versions at `install.py:122` and `install.py:276`. `service.py:792` and `node_app/src/main.mjs:62` report the new identity. Attribution and architecture were updated in the Node README and notices and in `docs/pi_copilot_integration_architecture.md:14`.
- Pi now embeds tool declarations in system messages. `node_app/src/main.mjs:1478` separates host finalization from the wire transcript, `post-tool-finalization.mjs:682` resolves and restricts quick-answer tool declarations, and `shell-budget.mjs:19` records schema egress. The event projection contract stays at `event-projection.mjs:412` and JSONL resume uses `main.mjs:1399`.
- `install.py:324` reads canonical chat IDs from the bundled typed Codex registry and still reads older bare-key registries. This prevents `chat:` registry keys from becoming account model selections.
- The `easyicu-local` OpenAI-compatible route sets `promptCacheKeyMode: "enabled"` at `main.mjs:557`. The key follows the persisted Pi session. `main.mjs:1409` disables cache warming because it can issue unbudgeted provider calls. `provider-retry.mjs:8` disables SDK retries and selects Codex SSE because WebSocket reconnect/fallback can precede host accounting.
- Live cache share was unavailable in this offline unit. `tools/measure_pi_copilot_cache.py:14` fixes the public MIMIC-IV Demo schema prompts and reads Pi's aggregate usage. It was exercised against a mock proxy.
- Lead command with the same installed base and upgrade checkouts, local proxy credentials, model, and private `TMPDIR`: `C157_SCRIPT="$UPGRADE_WORKTREE/tools/measure_pi_copilot_cache.py"; for tree in "$BASE_WORKTREE" "$UPGRADE_WORKTREE"; do (cd "$tree" && PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" ~/easyicu_dev9/venv311/bin/python "$C157_SCRIPT") || break; done`.

## Breaking, removed, and renamed notes
Line numbers refer to the lead's `pi-coding-agent_CHANGELOG_1.6.0.md`. JS paths in this table are relative to `node_app/src/`.

| Release and changelog lines | Integration disposition |
|---|---|
| 1.6.0 L11 readonly TUI render buffers · L25 find patterns · L26 llama.cpp port · L83 Qwen Team model removals | Not used by us. |
| 1.6.0 L23 undici security patch · L24 default GPT-6.2 model | Adapted the undici pin at `node_app/package.json:24`. The default model is not used by us. |
| 1.5.2 L93 missing-CWD interactive continuation · L97 failed import cleanup | Not used by us. The host owns file open and resume. |
| 1.5.1 L113 grep callbacks · L114 omit empty tools array | Not used by us. The host owns search and has no empty-array requirement. |
| 1.5.1 L125 cache key compatibility · L135 idle warming | Adapted at `main.mjs:557` and `main.mjs:1409`. |
| 1.5.1 L137 Codex display name restored · L136 warm cost notices | Not used by us. |
| 1.5.0 L227 JSON Schema validation · L244 TypeBox export removal | Adapted through the direct TypeBox pin. Raw artifact checks remain at `main.mjs:185`. |
| 1.5.0 L246 updater age flag · L247 picker labels · L331 native sandbox example | Not used by us. |
| 1.5.0 L250 typed model catalog and chat filtering | Adapted at `install.py:324`. |
| 1.4.0 L353 identity headers · L374 extension tool restoration · L383 deferred tool cache | Not used by us. Host-configured tools and credentials are explicit. |
| 1.3.0 L407 drop foreign-model thinking | Not used by us. Host projection exposes lifecycle timing. |
| 1.2.0 L447 theme schema move · L448 start hook for custom messages · L449 startup busy/abort · L450 MCP list shape | Not used by us. EasyICU has a context hook and does its own turn admission. |
| 1.2.0 L462 hardware cursor · L464 MCP codemode declarations · L496 Chord dependency removal | Not used by us. |
| 1.2.0 L495 experimental client/plugin exports and client/protocol/server packages removed | Adapted in `node_app/package.json:17` and lock. |
| 1.1.0 L510 tool modifiers · L518 classifier-only models · L523 MCP login timeout | Not used by us. |
| 1.0.3 L577/L582 Azure provider rename · L592 editor bindings | Not used by us. |
| 1.0.1 L632 inline Anthropic tool redefinitions · L647 Together model rename | Not used by us. Guided turns expose explicit selections and host-owned definitions. |
| 1.0.1 L652 shrinkwrap removed | Adapted in `node_app/package-lock.json:1` and existing installer seal. |
| 1.0.0 L677 provider docs rename · L681 credential label change | Not used by us. |
| 0.99.2 L715 tool reload · L719 exposure alias · L720 deferred tool descriptions · L721 MCP background connect | Not used by us. The host manages MCP discovery and tool authorization. |
| 0.99.0 L794 themes banner removed · L795 header logo · L797 appearance detection · L798 Codex label · L800 built-in names · L803 shell results | Not used by us. |
| 0.99.0 L817 Fireworks · L818 OpenCode Go · L819 Together model retirements | Not used by us. |
| 0.87.0 L871 stop predicate · L872 context-edit entries · L873 canonical session context · L874 turn boundaries · L875 settle dispatch | Not used by us. Resume delegates to SessionManager and event projection consumes common fields. |
| 0.86.0 L933 normalized provider transcript · L934 JSON-compatible arguments and tool results | Adapted at `main.mjs:1478` and `post-tool-finalization.mjs:682`. Bridge payloads are JSON. |
| 0.86.0 L935 bash failure behavior · L1006 retired Codex GPT-5.4 models | Bash is unused. Adapted by the bundled registry projection at `install.py:324`. |
| 0.85.0 L1050 Grok removal · L1071 write byte count · 0.84.4 L1093 queue RPC · 0.84.3 L1132 Google type rename · L1153 clipboard archive · L1191 GLM retirement | Not used by us. |

## Verification
- Failing first and scratch mutations: `test_proxy_cache_key_survives_sidecar_resume` failed its wire key check before the compat setting and after removing it (`test_pi_copilot_proxy_cache.py:93`). `test_codex_registry_uses_chat_model_ids` failed its canonical-chat-ID assertion before the change and after restoring bare-key enumeration (`test_pi_copilot_codex_registry.py:23`). Both passed with the fixes.
- One file per invocation with `PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" ~/easyicu_dev9/venv311/bin/python -m pytest -q -m "" --basetemp="$TMPDIR/bt_<n>" <file>`. Copilot and adjacent results are in `copilot-final.tsv`, `copilot-rerun.tsv`, `final-owners.tsv`, `final-stream.tsv` and `governance-final.tsv`. Account sessions, install, real sidecar, desktop seal/staging, static policy, module graph, hygiene, architecture measures, dependency directions and kernel identity passed. Kernel membership is 578. The contract and queue files passed serial reruns.
- Existing failures: `test_pi_copilot_gateway.py:64` and `:186`, `test_pi_copilot_context_memory.py:224` and `test_atomic_workspace_edit.py:189` pin the previous version, source commit or nested SDK path. All passed in scratch diagnostics with the pins and import paths updated. The original tests need a named edit exception.
- `python tools/run_js_contracts.py <file>` covered every JS contract, including Pi Node harnesses. Final retry, quick-answer, request-receipt and resume owner reruns passed. `npm ci --ignore-scripts --omit=dev`, `npm ls --omit=dev --all`, `npm run check`, ruff on touched Python and `git diff --check` passed. The full segmented merge-batch suite was outside this unit.

## Offline corpus replay

`tools/calibrate_manuscript_replay.py --explain` ran before and after with the same corpus and proof root and `--compare` against the base result. Replay reports and aggregate logs are under `$TMPDIR`.

| Comparison | Result |
|---|---|
| Resolvable coverage | About 20 records from about 80 declared. Coverage depends on archived inputs and offline-resolvable evidence. LLM-required cases are replay limits. |
| Newly blocked, delivered, watermarked draft transitions | None. |
| Per-record gate counts | Unchanged for `MANUSCRIPT_REGISTERED_LABEL_LEAK`, `MANUSCRIPT_PRIMARY_RESULT_COVERAGE_INCOMPLETE`, `MANUSCRIPT_UNVERIFIED_EVIDENCE` and `MANUSCRIPT_METHOD_RECORD_CONTRADICTION`. |
