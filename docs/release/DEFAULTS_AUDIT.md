# EasyICU release defaults audit

Scope is the v0.1.8 release source at `35534442f`. The review covers the Python package and bundled assets, desktop shell and sidecar, release and launch configuration, repository tools and scripts, and the static site. Distribution boundaries come from `MANIFEST.in:10`, `pyproject.toml:129`, `pyproject.toml:143` and `desktop/src-tauri/tauri.conf.json:34`. Repository tools are included in the audit because users can run them from a checkout. The explicit sdist and desktop resource lists do not install those tools.

A hit is one default or one capture site. The first coordinate in each non-neutral row is its ledger key. Supporting call sites do not add to the count. Each neutral row groups the listed owners of a single behavior. Rows name source locations only. The final scan covers code and configuration and excludes generated demo outputs and replay fixtures. Build rows distinguish source-visible risks from observed artifact contents.

## Installed surfaces

| Category | Count | File:line | Neutral? | Proposed fix |
| --- | ---: | --- | --- | --- |
| Data root | 1 | `src/easyicu/base.py:329` | No | Require an admitted source or explicit path before using an existing home data root. |
| Data root | 1 | `src/easyicu/base.py:330` | No | Remove implicit selection of the machine-wide data mount. Require an explicit path. |
| Data root | 1 | `src/easyicu/base.py:331`, `src/easyicu/base.py:341` | No | Require explicit selection before using a data directory relative to the launch directory. |
| Data root | 1 | `src/easyicu/utils/file_utils.py:76` | No | Gate automatic lookup in the historical macOS data location behind source selection. Keep the OS path available to the picker. |
| Data root | 1 | `src/easyicu/utils/file_utils.py:78` | No | Gate automatic lookup in the historical Windows data location behind source selection. |
| Data root | 1 | `src/easyicu/utils/file_utils.py:80` | No | Gate automatic lookup in the historical XDG data location behind source selection. |
| Data root | 1 | `src/easyicu/config.py:257`, `src/easyicu/runtime/project_config.py:66`, `src/easyicu/api/extraction.py:2737`, `src/easyicu/webserver/hosted.py:32` | Yes | Keep unset configuration and explicit environment overrides for CLI and hosted deployments. |
| Data root | 1 | `src/easyicu/webserver/storage_locations.py:29`, `src/easyicu/webserver/storage_locations.py:37`, `src/easyicu/webserver/settings.py:58` | Yes | Keep the OS-derived data and project suggestions and the data confirmation field. |
| Export and workspace | 1 | `src/easyicu/webserver/sources.py:373`, `src/easyicu/webserver/sources.py:397`, `src/easyicu/webserver/static/js/api.js:266` | No | Offer legacy home export discovery after an explicit first-run choice. |
| Export and workspace | 1 | `src/easyicu/webserver/sources.py:374`, `src/easyicu/state_paths.py:70` | No | Offer conventional export discovery after an explicit first-run choice. |
| Export and workspace | 1 | `src/easyicu/webserver/sources.py:375` | No | Limit first-load discovery in the application-state export folder to confirmed registrations. |
| Export and workspace | 1 | `src/easyicu/webserver/demo_source_storage.py:77`, `src/easyicu/webserver/demo_source_storage.py:81` | No | Offer to resume a validated legacy demo cache after the user chooses the data location. |
| Export and workspace | 1 | `src/easyicu/webserver/static/js/screens-viz.js:164` | No | Restore the browser's last export path only after it matches an admitted registration for this install. |
| Export and workspace | 1 | `src/easyicu/webserver/static/js/screens-viz.js:173` | No | Reconcile remembered cross-database paths with this install's confirmed registrations before use. |
| Export and workspace | 1 | `src/easyicu/webserver/static/js/screens-guided-project-continuity.js:29` | No | Bind browser project continuity to the confirmed workspace and clear missing projects on restore. |
| Export and workspace | 1 | `src/easyicu/webserver/settings.py:53`, `src/easyicu/webserver/routes/jobs.py:202`, `src/easyicu/webserver/static/js/screens-extraction.js:298` | Yes | Keep the saved export preference and empty fresh-profile selection. |
| Export and workspace | 1 | `src/easyicu/state_paths.py:64`, `src/easyicu/webserver/guided_sessions.py:648`, `src/easyicu/runtime/project_config.py:59` | Yes | Keep the app-owned or caller-configured workspace. |
| Export and workspace | 1 | `src/easyicu/scripts/extract_features.py:367`, `src/easyicu/research_agent/cli.py:167` | Yes | Keep documented, invocation-relative CLI output directories. |
| Environment | 1 | `desktop/src-tauri/src/lib.rs:170`, `desktop/src-tauri/src/runtime_config.rs:79`, `desktop/backend_entry.py:48` | No | Allowlist the desktop child environment. Require intentional configuration before adopting inherited data, provider or runner coordinates. |
| Environment | 1 | `scripts/launch_easyicu.py:72`, `scripts/launch_easyicu.py:175` | No | Give the source launcher an explicit configuration boundary for inherited EasyICU settings and package-index overrides. |
| Environment | 1 | `src/easyicu/webserver/pi_copilot/provider_config.py:708`, `src/easyicu/webserver/pi_copilot/node_app/src/main.mjs:487`, `src/easyicu/webserver/routes/pi_copilot.py:518` | No | Require a confirmed endpoint before applying the local proxy fallback to an otherwise incomplete provider configuration. Preserve the explicit UI preset. |
| Environment | 1 | `src/easyicu/hosted_gateway/cli.py:94` | No | Require explicit gateway config or use a dedicated app config location. |
| Environment | 1 | `src/easyicu/hosted_gateway/cli.py:99` | No | Require an administrator-provided hosted users root. |
| Environment | 1 | `src/easyicu/pi_engine/tools_data.py:232`, `src/easyicu/pi_engine/tools_data.py:238`, `src/easyicu/pi_engine/tools_data.py:1878` | No | Require a declared registry for the evaluator snapshot entry point. |
| Environment | 1 | `src/easyicu/pi_engine/tools_data.py:283` | No | Move the evaluator's exclusion root to explicit configuration and fail closed when it is required. Preserve the path exclusion. |
| Existing state | 1 | `src/easyicu/config.py:730`, `src/easyicu/config.py:706`, `src/easyicu/state_paths.py:76` | Yes | Desktop supplies app-scoped state before import. Library and source installs retain their conventional same-app config unless explicitly isolated. |
| Existing state | 1 | `src/easyicu/config.py:698`, `src/easyicu/resources.py:118` | Yes | Keep app-scoped source configuration and packaged defaults. Preserve versioned source and concept bindings if migration is added. |
| Existing state | 1 | `desktop/src-tauri/src/lib.rs:125`, `desktop/src-tauri/src/windows.rs:15`, `desktop/src-tauri/src/lib.rs:137`, `desktop/src-tauri/src/runtime_config.rs:12` | Yes | Keep OS-scoped EasyICU runtime and WebView storage. Startup can reuse a previous EasyICU installation's private Docker runtime configuration. |
| Existing state | 1 | `src/easyicu/webserver/settings.py:353`, `src/easyicu/webserver/sources.py:435`, `src/easyicu/webserver/app.py:174`, `src/easyicu/webserver/pi_copilot/provider_config.py:84` | Yes | Keep same-app, per-profile settings, registrations, job recovery and provider configuration. |
| Existing state | 1 | `src/easyicu/webserver/pi_copilot/provider_credentials.py:151`, `src/easyicu/webserver/pi_copilot/provider_credentials.py:165`, `src/easyicu/webserver/pi_copilot/provider_config.py:661` | Yes | Keep remembered credentials bound to the EasyICU profile and its own OS credential entries. |
| Existing state | 1 | `src/easyicu/webserver/static/js/study-context.js:282`, `src/easyicu/webserver/static/js/study-context.js:292`, `src/easyicu/webserver/static/js/i18n.js:9` | Yes | Keep same-origin study cache and display preferences. Validate any restored data selection against the server. |
| Existing state | 1 | `src/easyicu/runtime/cache_manager.py:50` | No | Scope the automatic cache inventory to the current app profile or process. |
| Existing state | 1 | `src/easyicu/runtime/cache_manager.py:56` | No | Remove the fixed shared POSIX cache probe. |
| Other app state | 1 | `src/easyicu/research_agent/providers/codex_app_server.py:296`, `src/easyicu/research_agent/providers/codex_app_server.py:311`, `src/easyicu/webserver/codex_account_sessions.py:247` | Yes | Keep bundled executable precedence and isolated sign-in state. The optional Codex fallback locates installed binaries when requested. |
| Other app state | 1 | `src/easyicu/research_agent/providers/codex_app_server.py:314`, `src/easyicu/research_agent/providers/codex_app_server.py:106` | No | Require an explicit installed-Codex choice before consulting login-shell startup configuration. |
| Other app state | 1 | `src/easyicu/webserver/capabilities.py:261`, `src/easyicu/webserver/settings.py:64`, `src/easyicu/webserver/zotero_probe.py:28` | Yes | Keep the Zotero local connector off until enabled. |
| Other app state | 1 | `start_easyicu.sh:29`, `start_easyicu.bat:34`, `start_easyicu.command:1`, `src/easyicu/research_agent/execution/docker_locality.py:27` | Yes | Keep portable interpreter and tool discovery on the executing machine. |
| Embedded path text | 1 | `src/easyicu/runtime/memory_manager.py:392` | No | Remove the machine-specific mount reference from the packaged comment. |

## Checkout tools and examples

| Category | Count | File:line | Neutral? | Proposed fix |
| --- | ---: | --- | --- | --- |
| Checkout data default | 1 | `scripts/complete_mined_ideas_demo.py:24` | No | Require an explicit data root. |
| Checkout data default | 1 | `scripts/mine_discovery_gpt54.py:81` | No | Require an explicit export root. |
| Checkout data default | 1 | `scripts/obesity_paradox_crossdb.py:24` | No | Require an explicit data root. |
| Checkout data default | 1 | `scripts/r4_crossdb_sofa2_extract.py:50` | No | Remove the lab fallback from the database root override. |
| Checkout data default | 1 | `tools/audit_extraction_coverage.py:55` | No | Require an explicit export root. |
| Checkout data default | 1 | `tools/audit_full_concept_dictionary_structure.py:31` | No | Require a data-root argument or configured override. |
| Checkout data default | 1 | `tools/audit_source_dictionary_coverage.py:31` | No | Require a data-root argument or configured override. |
| Checkout data default | 1 | `tools/build_discovery_universe.py:25` | No | Require an explicit export root. |
| Checkout data default | 1 | `tools/build_source_item_catalog.py:35` | No | Require a data-root argument or configured override. |
| Checkout data default | 1 | `tools/build_top_level_mechanism_qc.py:57` | No | Resolve this source under an explicitly declared root. |
| Checkout data default | 1 | `tools/build_top_level_mechanism_qc.py:64` | No | Resolve this source under an explicitly declared root. |
| Checkout data default | 1 | `tools/build_top_level_mechanism_qc.py:71` | No | Resolve this source under an explicitly declared root. |
| Checkout data default | 1 | `tools/build_top_level_mechanism_qc.py:78` | No | Resolve this source under an explicitly declared root. |
| Checkout data default | 1 | `tools/build_top_level_mechanism_qc.py:85` | No | Resolve this source under an explicitly declared root. |
| Checkout data default | 1 | `tools/build_top_level_mechanism_qc.py:92` | No | Resolve this source under an explicitly declared root. |
| Checkout data default | 1 | `tools/conformance/concepts_d2_ld5si.py:18` | No | Resolve the demo root from the caller's prepared cache. |
| Checkout data default | 1 | `tools/conformance/run.py:11` | No | Require the data root from the caller. |
| Checkout data default | 1 | `tools/conformance/run.py:12` | No | Use a declared demo cache location. |
| Checkout data default | 1 | `tools/import_canonical9_to_agent_projects.py:21` | No | Require an explicit import source. |
| Checkout data default | 1 | `tools/profile_idea_mining_source_status.py:32` | No | Require an explicit export root. |
| Checkout data default | 1 | `tools/run_concept_proposer.py:45` | No | Require a data-root argument or configured override. |
| Checkout data default | 1 | `tools/run_idea_mining_real_discovery.py:72` | No | Require an explicit export root. |
| Checkout workspace default | 1 | `tools/calibrate_manuscript_replay.py:166` | No | Require an explicit pilot root. |
| Checkout workspace default | 1 | `tools/conformance/core.py:17` | No | Require an explicit governance tool directory. |
| Checkout workspace default | 1 | `tools/conformance/core.py:18` | No | Require an explicit evidence directory. |
| Checkout workspace default | 1 | `tools/formal/bench7v3e.sh:70` | No | Require an explicit gate file. |
| Checkout workspace default | 1 | `tools/formal/bench7v3e.sh:71` | No | Require an explicit benchmark directory. |
| Checkout workspace default | 1 | `tools/formal/bench7v3e.sh:72` | No | Use a caller-selected interpreter. |
| Checkout workspace default | 1 | `tools/formal/bench7v3e.sh:73` | No | Require an explicit repository mirror. |
| Checkout workspace default | 1 | `tools/formal/bench7v3f.sh:175` | No | Require an explicit gate file. |
| Checkout workspace default | 1 | `tools/formal/bench7v3f.sh:176` | No | Require the benchmark directory override. |
| Checkout workspace default | 1 | `tools/formal/bench7v3f.sh:177` | No | Remove the machine-specific interpreter fallback. |
| Checkout workspace default | 1 | `tools/formal/bench7v3f.sh:178` | No | Require the repository mirror override. |
| Checkout workspace default | 1 | `tools/formal/memgate.py:13` | No | Store the lock under a caller-selected gate directory. |
| Checkout workspace default | 1 | `tools/hosted_instances.py:567` | No | Require explicit hosted-instance storage. |
| Checkout workspace default | 1 | `tools/pi_engine/run_engine_pi.sh:17` | No | Require the interpreter override or use the active environment. |
| Checkout workspace default | 1 | `tools/pi_engine/sandbox_pi.py:17` | No | Require the evaluator deployment root. |
| Checkout workspace default | 1 | `tools/pi_engine/sandbox_pi.py:18` | No | Require an explicit evaluator harness directory. |
| Checkout workspace default | 1 | `tools/pi_engine/sandbox_pi.py:19` | No | Resolve dependencies from declared runtime inputs. |
| Checkout workspace default | 1 | `tools/pi_engine/sandbox_pi.py:37` | No | Remove the fallback search through private checkout layouts. |
| Checkout workspace default | 1 | `tools/pi_engine/smoke_codex_login.sh:5` | No | Require the interpreter override or use the active environment. |
| Checkout workspace default | 1 | `tools/replay_manuscript_gates.py:1576` | No | Require an explicit pilot root. |
| Checkout workspace default | 1 | `tools/seal_buckets/seal_rebuild.py:174` | No | Require a declared repository mirror. |
| Checkout workspace default | 1 | `tools/seal_buckets/seal_rebuild.py:297` | No | Require this stage root in the caller's configuration. |
| Checkout workspace default | 1 | `tools/seal_buckets/seal_rebuild.py:298` | No | Require this benchmark root in the caller's configuration. |
| Checkout workspace default | 1 | `tools/seal_buckets/seal_rebuild.py:299` | No | Require this source location in the caller's configuration. |
| Checkout workspace default | 1 | `tools/seal_buckets/seal_rebuild.py:304` | No | Use the same explicit mirror binding for the preset and the CLI. |
| Checkout workspace default | 1 | `tools/seal_buckets/seal_rebuild.py:305` | No | Require an explicit interpreter for the preset. |
| Checkout workspace default | 1 | `tools/seal_buckets/seal_rebuild.py:306` | No | Require an explicit allowlist of roots. Preserve the root gate. |
| Checkout workspace default | 1 | `tools/seal_buckets/seal_rebuild.sh:15` | No | Require the interpreter override or use the active environment. |
| Checkout workspace default | 1 | `tools/seal_buckets/seal_rebuild.sh:16` | No | Require the mirror override. |
| Checkout workspace default | 1 | `tools/seal_buckets/seal_rebuild.sh:51` | No | Require an explicit diagnostic output directory. |
| Checkout workspace default | 1 | `tools/thesis_support/frozen_equivalence.py:57` | No | Require the frozen source directory. |
| Checkout workspace default | 1 | `tools/thesis_support/frozen_equivalence.py:66` | No | Remove the fallback to a sibling worktree. |
| Checkout other app state | 1 | `tools/pi_engine/codex_bridge.mjs:16`, `tools/pi_engine/gateway_pi.py:738`, `tools/pi_engine/README.md:10` | No | Require an explicit credential binding for the checkout bridge. The omitted override delegates to Pi's existing per-user credential state. |
| Embedded path text | 1 | `scripts/figures/QC-A02_easyicu_cross_database_reliability_audit.py:379` | No | Replace the workstation path in the example with a placeholder. |
| Embedded path text | 1 | `scripts/figures/QC-A02_easyicu_cross_database_reliability_audit.py:380` | No | Replace the workstation path in the example with a placeholder. |
| Embedded path text | 1 | `tools/measure_executor_ownership.py:54` | No | Use a placeholder in the command example. |
| Embedded path text | 1 | `tools/record_partition_invariance_evidence.py:11` | No | Use a placeholder in the command example. |

## Desktop build captures

| Category | Count | File:line | Neutral? | Proposed fix |
| --- | ---: | --- | --- | --- |
| Build capture | 1 | `desktop/src-tauri/tauri.conf.json:7`, `desktop/src-tauri/tauri.conf.json:34`, `desktop/src-tauri/tauri.windows.conf.json:7`, `desktop/src-tauri/build.rs:5` | Yes | Keep relative frontend, manifest and resource paths. |
| Build capture | 1 | `desktop/scripts/build_common.py:866`, `desktop/scripts/build_macos.py:184`, `desktop/scripts/build_windows.py:166` | Yes | Keep the published build receipt to versions, relative paths and digests. |
| Build capture | 1 | `desktop/scripts/build_common.py:832`, `desktop/scripts/build_common.py:807`, `desktop/scripts/build_common.py:842` | No | Check the frozen backend for build-root paths, including local-install metadata copied into the package. Capture risk is unverified. |
| Build capture | 1 | `desktop/scripts/build_macos.py:94` | No | Apply build-path remapping where supported and check the macOS bundle and installer before publication. Capture risk is unverified. |
| Build capture | 1 | `desktop/scripts/build_windows.py:88` | No | Apply build-path remapping where supported and check the Windows payload and installer before publication. Capture risk is unverified. |
| Build capture | 1 | `desktop/scripts/build_common.py:777`, `desktop/scripts/build_common.py:708` | No | Use pinned release Node binaries and check copied payloads for developer-build coordinates. Capture risk is unverified. |

The in-repository build-output scan found **0 desktop artifacts**. Absolute-path string matches were **0 ASCII, 0 UTF-16LE and 0 UTF-16BE** across the files found. The scan cannot establish the contents of a compressed installer or any installer outside this checkout. Release acceptance should scan both the installer and its unpacked payload.

Static JS contains no developer-machine path literal in the reviewed defaults. The browser findings above come from origin-local restoration. Conventional OS and container paths, explicit local-service presets, public source URLs, schema URLs, and path-redaction patterns do not carry a developer coordinate.
