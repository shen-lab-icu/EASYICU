# What the pi engine sends to a model provider

This page describes the headless EasyICU pi engine at commit `61908e0b9`.
Pi sends requests to a local gateway that filters the tool catalog. The gateway
answers stub requests locally. For a non-stub run it posts to the configured
Responses API relay or, when no relay is configured, hands the request to the
Codex bridge. The bridge converts instructions, messages, calls, and tool results
to the Codex model runtime's format. [Gateway routing][gateway] · [Relay POST][relay]
· [Codex handoff][codex] · [Codex translation][translate]

The gateway refuses file attachments, `data:` URIs, and recognisable encoded
files. Row-level protection comes from `guard_output`, which publishes only
aggregates before gateway text filtering runs.

## Reaches the model provider

| What | Code at the pinned commit | Test evidence |
| --- | --- | --- |
| System instructions, enabled skill text, and optional workflow prompt | [`pi_runner.mjs:23–38`][skills] and [`pi_runner.mjs:149–153`][session] append the staged skills to the system prompt. [`pi_runner.mjs:51–59`][workflow] also loads and appends workflow text if subagents are enabled and the workflow file exists. | [Relay canary] checks for staged skill text with subagents disabled. [Codex bridge test] checks the combined system-text metadata at the bridge. |
| Enabled tool names, descriptions, and parameter schemas | [`registry.py:171–182`][catalog] builds the catalog. [`gateway_pi.py:223–228`][project] keeps allowed function tools. | [Relay canary] checks the tool names on the first request. |
| Staged user prompt and conversation history, including assistant turns and tool calls | [`stage_pi.py:56–59`][stage-prompt] appends workspace instructions when staging a normal launcher run. [`runtime_pi.py:35–36`][stdin] passes the file to the runner. [`pi_runner.mjs:163–171`][prompt] submits it and can add follow-up prompts. [`codex_bridge_request.mjs:12–32`][translate] carries supported conversation items into the Codex context. | [Relay canary] checks the exact fixture text in the relay user message and later tool-call history. |
| Code and arguments the agent writes | [`pi_runner.mjs:12–21`][tool-bridge] sends arguments to the local gateway. [`codex_bridge_request.mjs:21–28`][translate-calls] carries function arguments and results in history. | [Relay canary] finds the scripted sandbox Python source in the captured history. |
| Source and schema metadata | [`tools_data.py:442–454`][sources], [`tools_data.py:484–549`][concepts], and [`tools_data.py:1590–1617`][build] return source labels and formats, registered concept information and mappings, and built column names and types. | [Relay canary] checks source and concept discovery and a successful build. [Data tool tests] check the schema and concept details. |
| Guarded results, aggregate statistics, and relative file names | [`receipts.py:406–428`][dispatch] calls the registry guard path. [`guard.py:223–233`][count] suppresses counts below the configured minimum and rounds other counts. The pi defaults are a minimum of 10 and rounding to 10. Aggregate estimates can retain precision. [`contracts.py:42–59`][config] · [`guard.py:486–526`][guard] · [`tools_results.py:1029–1074`][export] | [Relay canary] checks rounded cohort and group counts, Table 1 and sandbox suppression, and results, manuscript, and export responses. [Egress guard tests] check complementary suppression. |
| Skill pointers and excerpts attached to tool replies | [`registry.py:319–330`][skill-excerpts] adds an excerpt on the first use of a matching skill section in a run. [`registry.py:454–458`][skill-attachments] attaches these pointers to eligible successful replies after guard dispatch. | [Relay canary] exercises staged skills and the locked gateway's skill directory. |
| Error summaries, guard decisions, and selected error codes or field hints | [`registry.py:187–205`][arg-errors] builds validation hints from the schema. [`registry.py:414–453`][guard-dispatch] handles errors and withheld results. [`sandbox.py:319–339`][stream-use] can report an exception class. | [Relay canary] checks the blocked responses and the raw-path exception class. [Data tool tests] check that validation hints omit the rejected values. |
| Protocol fields and relay authentication | [`gateway_pi.py:454–485`][gateway] checks the model and streaming fields. [`gateway_pi.py:529–551`][relay] adds an Authorization header when a relay key is configured. | [Relay canary] completes streaming requests to a keyless relay. The header behavior is from the cited code. |

## Withheld on the paths below

The rows describe what the listed tool paths withhold under the conditions
shown. A column name, relative file name, or tool call ID is conversation
metadata.

| What stays local or is withheld | Enforcing code at the pinned commit | Test evidence |
| --- | --- | --- |
| The cohort builder's row values and patient or stay identifiers | [`tools_data.py:1035–1061`][parquet] writes the row-level Parquet file locally. [`tools_data.py:1590–1617`][build] returns metadata and aggregate counts. [`guard.py:304–419`][projection] screens output shapes, identifiers, and text. | [Relay canary] checks every captured request for synthetic identifiers and numeric values from the built cohort and for free text and a timestamp from a synthetic table joined in the sandbox. [Output guard tests] exercise structured identifier and row refusals. |
| The raw source table and private cohort file contents through ordinary agent file or shell tools | [`sandbox_pi.py:76–96`][mount] gives the agent runtime only its listed mounts. [`pi_runner.mjs:149–153`][session] disables built-in tools. When the guard hook is loaded, [`guard_hook.ts:31–45`][roots] and [`guard_hook.ts:62–79`][hook] block shell tools and protected paths. | [Relay canary] exercises an attempted raw-table read from compute with the default mounts. [Subagent guard tests] exercise direct reads and shell refusals with the hook loaded. |
| Unstructured sandbox output and the tested row-shaped publication | [`guard.py:548–578`][streams] parses sandbox stdout as restricted aggregate JSON and rejects nonempty stderr. [`sandbox.py:267–283`][publish] scans result files before moving them into the workspace. | [Relay canary] attempts to print cohort rows and publish a row CSV. [Sandbox tests] check stream rejection and staged-file handling. |
| Recognized calendar timestamps, secret-like strings, and exact counts and statistics for the tested small strata | [`guard.py:304–419`][projection] and [`guard.py:486–526`][guard] apply typed-output rules. [`tools_methods.py:463–516`][describe] suppresses small-group counts in both native tables and masks small-group Table 1 statistics. | [Relay canary] checks the planted timestamp, suppression and rounding in `table_one` and the `analysis_groups` denominators, and the sandbox aggregate's small-group suppression. [Egress guard tests] cover calendar and epoch values and complementary suppression. [Secret guard tests] cover secret patterns. |
| Full export file bytes through the package tool response | [`tools_results.py:1033–1064`][export-write] prepares and writes aggregate results and a receipt locally. [`tools_results.py:1065–1073`][export-reply] returns analysis status, related feedback, and the two relative paths. | [Relay canary] checks the package reply shape, analysis status and exact relative paths after rendering a synthetic manuscript. [Results tool tests] exercise local export. |

## What you control

- The launcher uses `PI_ENGINE_RELAY_BASE_URL` (or `C180_RELAY_BASE_URL`) for a
  Responses relay on non-stub runs. A non-stub run without a relay uses the
  Codex bridge. Use `--stub --synthetic` for an offline launcher run with generated
  fixture data. Check the destination and its downstream routing before using
  a live relay. [Launch selection][launch] · [Synthetic fixture][synthetic]
- The staged prompt is sent as user message text, including workspace instructions
  appended by normal launcher staging. The relay canary compares the exact staged
  fixture with the captured user message. Keep identifiers, clinical notes, and
  sensitive values out of prompts and any system prompt override you supply. The
  tool-output guard sits on the local tool response path. [Prompt staging][stage-prompt]
  · [Prompt input][prompt] · [System override][override] · [Guarded dispatch][guard-dispatch]

## Known limits

- The relay canary uses a generated eICU-shaped snapshot and the real sandboxed
  headless runner, gateway, and registered tools. It replaces the provider with
  a loopback server and the launcher staging with a test workspace. Relay cases
  require Node, the pinned pi Node modules and working bubblewrap namespaces.
  The manuscript/export case also requires a local TeX renderer that compiles
  the scaffold. Discovery, cohort build, grouped Table 1, sandbox computation
  and refusals, and results recording run without TeX. The `.github/workflows/ci.yml`
  `test` matrix selects the file and can exercise the portable detector alone
  when pinned pi is unavailable. The Pi Workspace Security workflow installs
  pinned pi and selects web tests. [CI shard][ci]
  · [Pi Workspace Security job][ci-pi]
  Codex provider traffic, web Copilot, live credentials, other native methods,
  and other datasets are outside that capture. [Relay canary]
- Compute may read private cohort tables locally. `raw_tables_mode` additionally
  mounts the bound raw input read-only for compute. The canary uses the default
  with that mount off. Stream checks verify shape and value types. They cannot
  verify how a statistic was calculated. File scans check supported formats
  and patterns. Review the proposed computation and exported artifacts before
  sharing them. [Compute mounts][compute] · [Stream parser][streams] ·
  [Publish scan][publish] · [Sandbox tests]
- Stored pi settings and the EVO path call the privacy validator. The headless
  launcher's direct CLI or environment JSON override validates the `EngineConfig`
  model only. The model enforces `min_cell >= 10`. This path bypasses the pi
  `round_to == 10` check and lets the JSON `engine` field replace the default
  `pi` value. Check `round_to` and `engine` when supplying an override.
  [Configuration validation][privacy-config] · [EVO validation][evo]
  · [Launcher override][launch-config] · [EngineConfig floor][config]

[gateway]: ../tools/pi_engine/gateway_pi.py#L454-L485
[relay]: ../tools/pi_engine/gateway_pi.py#L529-L551
[codex]: ../tools/pi_engine/codex_bridge.mjs#L29-L38
[translate]: ../tools/pi_engine/codex_bridge_request.mjs#L12-L32
[translate-calls]: ../tools/pi_engine/codex_bridge_request.mjs#L21-L28
[skills]: ../tools/pi_engine/pi_runner.mjs#L23-L38
[workflow]: ../tools/pi_engine/pi_runner.mjs#L51-L59
[session]: ../tools/pi_engine/pi_runner.mjs#L149-L153
[stage-prompt]: ../tools/pi_engine/stage_pi.py#L56-L59
[catalog]: ../src/easyicu/pi_engine/registry.py#L171-L182
[project]: ../tools/pi_engine/gateway_pi.py#L223-L228
[stdin]: ../tools/pi_engine/runtime_pi.py#L35-L36
[prompt]: ../tools/pi_engine/pi_runner.mjs#L163-L171
[tool-bridge]: ../tools/pi_engine/pi_runner.mjs#L12-L21
[sources]: ../src/easyicu/pi_engine/tools_data.py#L442-L454
[concepts]: ../src/easyicu/pi_engine/tools_data.py#L484-L549
[build]: ../src/easyicu/pi_engine/tools_data.py#L1590-L1617
[config]: ../src/easyicu/pi_engine/contracts.py#L42-L59
[count]: ../src/easyicu/pi_engine/guard.py#L223-L233
[guard]: ../src/easyicu/pi_engine/guard.py#L486-L526
[dispatch]: ../src/easyicu/pi_engine/receipts.py#L406-L428
[skill-excerpts]: ../src/easyicu/pi_engine/registry.py#L319-L330
[skill-attachments]: ../src/easyicu/pi_engine/registry.py#L454-L458
[export]: ../src/easyicu/pi_engine/tools_results.py#L1029-L1074
[export-write]: ../src/easyicu/pi_engine/tools_results.py#L1033-L1064
[export-reply]: ../src/easyicu/pi_engine/tools_results.py#L1065-L1073
[arg-errors]: ../src/easyicu/pi_engine/registry.py#L187-L205
[guard-dispatch]: ../src/easyicu/pi_engine/registry.py#L414-L453
[stream-use]: ../src/easyicu/pi_engine/sandbox.py#L319-L339
[parquet]: ../src/easyicu/pi_engine/tools_data.py#L1035-L1061
[projection]: ../src/easyicu/pi_engine/guard.py#L304-L419
[mount]: ../tools/pi_engine/sandbox_pi.py#L76-L96
[roots]: ../src/easyicu/pi_engine/extensions/guard_hook.ts#L31-L45
[hook]: ../src/easyicu/pi_engine/extensions/guard_hook.ts#L62-L79
[streams]: ../src/easyicu/pi_engine/guard.py#L548-L578
[publish]: ../src/easyicu/pi_engine/sandbox.py#L267-L283
[describe]: ../src/easyicu/pi_engine/tools_methods.py#L463-L516
[launch]: ../tools/pi_engine/launch_pi.py#L171-L189
[synthetic]: ../tools/pi_engine/stage_pi.py#L75-L90
[override]: ../tools/pi_engine/launch_pi.py#L104-L110
[compute]: ../src/easyicu/pi_engine/sandbox.py#L75-L122
[privacy-config]: ../src/easyicu/pi_engine/config.py#L11-L24
[evo]: ../src/easyicu/pi_engine/evo.py#L577-L579
[launch-config]: ../tools/pi_engine/launch_pi.py#L96-L101
[ci]: ../.github/workflows/ci.yml#L128-L202
[ci-pi]: ../.github/workflows/pi_workspace_security_ci.yml#L94-L115
[Relay canary]: ../tests/pi_engine/test_provider_payload_canary.py
[Codex bridge test]: ../tests/pi_engine/test_c202_sent_system.py
[Data tool tests]: ../tests/pi_engine/test_pm1a_data.py
[Output guard tests]: ../tests/pi_engine/test_m5_guard.py
[Egress guard tests]: ../tests/pi_engine/test_bku2_privacy_egress.py
[Subagent guard tests]: ../tests/pi_engine/test_pmr_subagent_guard.py
[Sandbox tests]: ../tests/pi_engine/test_m5_sandbox.py
[Secret guard tests]: ../tests/pi_engine/test_n147_secret_guard.py
[Results tool tests]: ../tests/pi_engine/test_m1c_results.py
