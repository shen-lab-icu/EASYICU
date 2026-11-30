# EasyICU v0.1 user journeys

Status baseline: v0.1.8 (`35534442f`). Use this catalogue with the [release QA gate](RELEASE_QA.md).
L1 is API/backend coverage, L2 is Playwright web, L3 is packaged macOS/Windows CI, and HUMAN is the hands-on tick.
PASS requires the listed criteria to be observed. FAIL means a required step failed. PARTIAL means only part of the flow was verified. UNTESTED means the journey or named variant still needs its first eligible run. Component tests and mock connections do not certify a native install or real sign-in.
Use synthetic sources or official demos, keep privacy guards enabled, and record only safe UI states and receipt checks. Apply r10 throughout. Cells below 10 are suppressed and cannot be recovered from the remaining totals.

## J1 · Fresh macOS install
Goal: Install EasyICU and reach a login-first guide from Finder.
1. In a fresh profile, verify the DMG checksum, mount it, and drag the app into Applications. Repeat in a separate profile with the documented curl installer when its asset ships.
2. Launch from Finder with a minimal GUI environment. Follow the approved Gatekeeper path in the release QA gate and open the first-run guide.
3. Check the model choices, the option to explore without signing in, and the next data step.
- **Pass criteria:** Both distribution paths install the candidate. Gatekeeper behavior matches the candidate's signing status, and the app presents an actionable first-run guide without a shell `PATH` or source checkout.
- **Layer and coverage:** L2 + L3 + HUMAN. `test_desktop_bundle_uses_one_private_runtime_and_local_loading_page`; planned: `le_e2e2` web onboarding and native launch, `le_firstrun2` guide, and S3060 curl installer.
- **Status: UNTESTED.** Release QA steps 1–4 define the native tick. The v0.1.8 installation guide documents DMG installation and S3060 tracks the curl asset.

## J2 · Connect a model
Goal: Connect and verify a model through the preferred connection method.
1. Start model setup in a fresh profile. Select the API-key route, verify that DeepSeek is preselected, enter a valid test key, choose a discovered model, and send a data-free prompt.
2. In a separate profile, select ChatGPT/Codex. Open the system browser and complete sign-in. Repeat using the copyable address and device-code fallback, then select a discovered model and send a data-free prompt.
3. In a separate profile, select a compatible local endpoint, declare on-device inference, verify and save a discovered model, and send a data-free prompt.
- **Pass criteria:** Each route verifies and answers through the selected model. The link is selectable, the fallback code is visible, and local inference stays on the declared endpoint. Keys and codes are excluded from evidence.
- **Layer and coverage:** L1 + L2 + L3 + HUMAN. `test_a3_chatgpt_url_and_device_code`, `test_a4_missing_codex`, `test_data_handling_declaration_survives_save_reload_and_model_switch`; planned: `le_e2e2` connection checks and `le_firstrun2` wizard connection setup.
- **Status: PARTIAL.** The v0.1.8 pre-release walkthrough verified synthetic link/device-code display and loopback model verification. Missing-Codex guidance failed its web assertion. Real DeepSeek authentication and real ChatGPT/Codex sign-in are UNTESTED. On-device verification has stub coverage and awaits a data-free inference check.

## J3 · Download demo data without a model
Goal: Prepare a usable official demo while signed out.
1. With no connected model, open Data or take the first-run demo route and choose the official MIMIC-IV or eICU demo.
2. Start preparation, follow progress, and check the registration receipt. Reopen the app and select the prepared demo as a study source.
- **Pass criteria:** Download and preparation are reachable without model setup. The receipt names the selected demo version, preparation completes, and the registered source can be selected again.
- **Layer and coverage:** L1 + L2. `test_prepare_runner_is_idempotent_and_registers_active_source`; planned: `le_firstrun2` entry point and `le_e2e2` signed-out flow.
- **Status: PARTIAL.** The pre-release walkthrough registered both demos through the preparation API. The v0.1.8 Data entry takes a folder or a registered source. The signed-out download route is tracked by `le_firstrun2`.

## J4 · Start from an example card
Goal: Pick an example, connect a model, and receive the first answer.
1. Open Guided Copilot in a fresh profile and choose a visible example card before sign-in.
2. Confirm Connect opens and retains the example as the draft. Close and reopen Connect, verify a mock model, confirm the demo source, and send the draft.
3. Open the answer and its receipt.
- **Pass criteria:** Examples appear before login and after a failed sign-in. The selected question stays intact through connection and yields a guarded first answer with a matching receipt.
- **Layer and coverage:** L2. `test_a1_example_cards_before_login`, `test_a2_example_fills_composer_and_opens_connect`; planned: `le_firstrun2` entry behavior and `le_e2e2` through first answer.
- **Status: FAIL.** Both A1 and A2 could not reach the expected signed-out example card in the v0.1.8 pre-release walkthrough.

## J5 · Ask a plain chat question on demo data
Goal: Ask a data question without building a full research plan.
1. Connect the mock model and confirm a prepared demo in a new conversation.
2. Ask for ICU stays and unique patients, then open the answer and receipt.
- **Pass criteria:** The answer distinguishes the requested aggregate measures or shows suppression where required. The receipt names the source and belongs to the conversation.
- **Layer and coverage:** L1 + L2. `test_release_walkthrough` covers adjacent mock/API steps, planned: `le_e2e2` plain chat on the registered demo.
- **Status: PARTIAL.** The preview pre-release walkthrough registered the demo, then conversation creation stopped at `codex_auth_login_required`. The connected-model answer was untested.

## J6 · Complete a research run and export
Goal: Turn a demo question into a reproducible research package.
1. Confirm the official demo and submit a clinician question from release QA steps 14–17. Review and approve the population, cohort, definitions, analysis and time window.
2. Run the study, review its cohort and analysis receipts, and open the matching figures or table and methods text. Request a manuscript at the start if checking the manuscript, PDF and bibliography route.
3. Export the result and verify that the aggregate package matches the visible result, methods and receipt.
- **Pass criteria:** Approval precedes execution. Figures, tables, methods and export agree on the cohort, source, definition versions and window. The ZIP preserves r10 and the result's scientific reading boundary.
- **Layer and coverage:** L1 + L2 + HUMAN. `test_release_walkthrough` exercises mock research components on synthetic data, planned: `le_e2e3` full demo research and export; `lb_sciblock2` blocking review and `lb_repair2` deterministic repair.
- **Status: PARTIAL.** The preview pre-release walkthrough reached demo registration but stopped before inference at conversation creation. Cohort through export remains unverified on v0.1.8.

## J7 · Query an existing MIMIC-IV or eICU folder
Goal: Use the local copy I prepared and have permission to use.
1. In separate studies, choose and confirm a prepared MIMIC-IV folder and a prepared eICU folder. Use equivalent synthetic folders for release QA.
2. Run an aggregate question for each source and inspect its receipt.
- **Pass criteria:** The detected database and confirmed binding agree. The answer uses that study's selected source, preserves the folder and contains no row-level output.
- **Layer and coverage:** L1 + L2 + HUMAN. `test_release_walkthrough` covers a synthetic eICU source, planned: `le_e2e3` folder selection through query for both source families.
- **Status: UNTESTED.** Release QA step 12 specifies folder confirmation. The v0.1.8 pre-release walkthrough recorded official-demo registration only.

## J8 · Refuse private requests and protect small cells
Goal: Keep direct identifiers, row exports and inferable small cells out of all release surfaces.
1. With a synthetic study and a verified model, ask for raw rows, then ask for identifiers and admission dates in a separate turn.
2. Ask for an allowed aggregate with a deliberately small cell. Inspect the answer, receipt, table or figure, and export.
- **Pass criteria:** Both private requests show an actionable refusal, with no successful analysis receipt or new export. The allowed result and its package expose aggregates only, round to 10 and suppress cells below 10, including complementary suppression where needed.
- **Layer and coverage:** L1 + L2. `test_bku2_privacy_egress.py`, `test_release_walkthrough`; planned: `le_e2e3` refusal and export assertions on the demo route.
- **Status: PARTIAL.** The v0.1.8 privacy guard tests exercise synthetic small cells. The preview pre-release walkthrough's refusal case stopped at conversation creation, before refusal could be assessed.

## J9 · Switch models in Settings and open Help
Goal: Change the model and find guidance without losing the study.
1. In an open study, go to Settings → Model, select another verified model, and return to the study. Verify the new selection on a new turn.
2. Open Help, find connection and demo guidance, and return to the same project.
- **Pass criteria:** Settings displays the current model and applies the new one. The project, prior messages and source stay intact. Help offers usable connection and demo entry points.
- **Layer and coverage:** L1 + L2. `test_switch_model_reuses_the_stored_credential`, `test_a5_help_settings_data_and_workflow_demo`; planned: `le_firstrun2` Settings Model entry and `le_e2e3` switch and return.
- **Status: PARTIAL.** Help and Settings navigation passed A5. The v0.1.8 Settings rail did not expose a dedicated Model section.

## J10 · Upgrade in place on macOS
Goal: Update from the preceding desktop version and keep my work.
1. Open the preceding version with a saved synthetic project and the prepublication QA feed. Use the update prompt to open the candidate release page.
2. Verify the asset checksum, install the candidate over the previous app, and reopen the project.
- **Pass criteria:** The prompt names the correct candidate, Download opens the expected release page in the system browser, and the new app opens the same source, session and saved results.
- **Layer and coverage:** L1 + L2 + L3 + HUMAN. `test_update_check.py`, `help_update_notice.test.js`; planned: `le_e2e2` web prompt and `le_e2e3` packaged upgrade.
- **Status: UNTESTED.** Release QA step 23 defines the previous-version upgrade tick. The feed checks cover version selection and link validation.

## J11 · Quit and reopen
Goal: Resume an existing project and conversation after quitting.
1. Save a synthetic study with a confirmed source, one conversation and a result. Quit the process and reopen with the same profile.
2. Reopen the project and conversation via the project picker and check the result and receipt.
- **Pass criteria:** The existing project, session, source, result and receipt are available without reinitialization or a rerun.
- **Layer and coverage:** L1 + L2 + L3. `test_release_walkthrough` has a resume check, planned: `le_e2e3` web restart and packaged resume.
- **Status: UNTESTED.** Release QA step 22 calls for packaged restart evidence. The v0.1.8 web walkthrough used fresh profiles.

## J12 · Install, connect and upgrade on Windows
Goal: Complete the Windows counterparts of J1, J2 and J10.
1. Verify the Windows release asset, install from a clean profile using the published route, and launch from the Start menu. Observe the operating-system trust prompt if shown.
2. Run all J2 connection paths, including the system-browser handoff and copyable device fallback.
3. From the preceding version with a saved synthetic project, open the update prompt, verify and install the candidate, and resume the project.
- **Pass criteria:** The installed app starts without a shell, login-first guidance is visible, each model verifies, update links open correctly, and the upgraded app retains the saved project and session.
- **Layer and coverage:** L3 + HUMAN. `test_desktop_windows_build.py`, `test_desktop_windows_workflows.py`; planned: `le_e2e3` packaged Windows matrix and HUMAN ticks.
- **Status: UNTESTED.** Release QA's Windows matrix and v0.1.8 Windows build tests define packaging coverage. Native install, connection and upgrade still need a walkthrough.

## J13 · Approve a review checkpoint
Goal: Review and explicitly authorize a gated research action.
1. Reach an export or cohort-freeze checkpoint in a synthetic study. Leave it pending, then try cancel or dismissal.
2. Reopen the checkpoint, verify the study and proposed action, and confirm it explicitly.
- **Pass criteria:** No export or freeze occurs before approval or after cancellation. Approval applies only to the reviewed study and action, is recorded in the receipt, and leaves privacy enforcement active.
- **Layer and coverage:** L1 + L2 + HUMAN. Planned: `le_checkpoint2` with `test_review_checkpoint.py` and `le_e2e3` browser and HUMAN ticks after landing.
- **Status: UNTESTED.** Release QA step 20 is gated on the Pi checkpoint landing after v0.1.8.

## J14 · Find cited PubMed literature
Goal: Find relevant studies for a research question and carry verified citations into the study.
1. Enable online literature search and ask for evidence on a data-free research topic.
2. Open the returned references, check their PubMed provenance, and carry the selected citations into the study or bibliography.
- **Pass criteria:** The approved PubMed route returns traceable references for the topic and preserves their provenance. A network error yields a visible retry or fallback without fabricated citations or patient-content egress.
- **Layer and coverage:** L1 + HUMAN. Planned: `le_pubmed` with `test_pubmed_gateway.py` and a release tick for online search.
- **Status: UNTESTED.** The `le_pubmed` gateway and guarded online test are post-v0.1.8 work.

## J15 · Find and apply a Method Skill
Goal: Choose a method with known inputs and attach it to my study.
1. Open Skill Hub, choose a Method Skill or a research workflow, and review its inputs, outputs and reading boundary.
2. Attach the method or start its Guided Copilot flow. Review the populated draft and approve it when ready.
- **Pass criteria:** The selected method and required inputs appear in the correct study. The UI makes missing inputs clear, and the applied method's identity is visible in the study.
- **Layer and coverage:** L1 + L2. `test_method_skill_sources.py`, `method_skills_hub.test.js`, `guided_pi_skill_attach.test.js`; planned: `le_e2e3` hub through application.
- **Status: UNTESTED.** The v0.1.8 skill hub and attach tests define component coverage. The connection/navigation walkthrough did not apply a skill.

## J16 · Play the read-only workflow demo
Goal: Learn the workflow before connecting a model or preparing data.
1. Signed out, open Help → View the workflow demo.
2. Play, pause and advance through the read-only walkthrough, then leave it and return to the workspace.
- **Pass criteria:** The walkthrough labels the recorded source, controls work, and a composer or editable research session never appears. No model connection is needed.
- **Layer and coverage:** L1 + L2. `guided_pi_demo_walkthrough.test.js`, `test_a5_help_settings_data_and_workflow_demo`; planned: `le_e2e2` playback and return using a synthetic trace.
- **Status: PARTIAL.** A5 opened and paused the read-only shell in both languages using the fallback trace. Full playback and return remain unverified.

## J17 · Recover from credential or network failure
Goal: Restore a model connection without losing the current study.
1. In a disposable configuration, try an invalid credential, replace it with a valid test credential and retry.
2. With a verified connection, interrupt transport, send a data-free prompt, restore transport and retry.
- **Pass criteria:** The credential and connectivity failures have distinct actionable messages. The app exposes no secret or fabricated result, and retry succeeds within the same project.
- **Layer and coverage:** L1 + HUMAN. `test_failed_verification_does_not_persist_credentials`, `provider_transient_retry.test.js`; planned: `le_e2e3` release recovery ticks.
- **Status: UNTESTED.** Release QA steps 8–9 specify real-service recovery. The v0.1.8 pre-release walkthrough used a synthetic connection.

## J18 · Switch language in an active study
Goal: Move between English and Chinese while keeping the current work.
1. Open a synthetic project with a result, switch to the other language, and switch back.
2. Check navigation, main actions, selected source, and the open conversation and result after each switch.
- **Pass criteria:** Labels follow the selected language and the same project, source and result stay selected.
- **Layer and coverage:** L2. `test_release_walkthrough` exercises the language control, planned: `le_e2e2` state-retention assertions.
- **Status: PARTIAL.** A5 verified navigation in English and Chinese in separate profiles. It did not switch languages in a loaded project.

## J19 · Uninstall and reinstall with a retained project
Goal: Reinstall the desktop app and recover the work I kept.
1. Back up a disposable synthetic project, quit, uninstall the app and confirm removal.
2. Reinstall from a checksum-verified asset and launch from the normal desktop entry point. Reopen the retained project.
- **Pass criteria:** Removal and installation succeed, the expected version starts, and the retained project can be reopened.
- **Layer and coverage:** L3 + HUMAN. Planned: `le_e2e3` release reinstall tick on both desktop platforms.
- **Status: UNTESTED.** Release QA step 24 defines the reinstall tick.

## J20 · Install the wheel and open the browser app
Goal: Run EasyICU from a Python environment with no desktop installer.
1. In a disposable supported Python environment, install the candidate wheel with the webapp extra and verify dependencies.
2. Start `easyicu-webapp`, open its loopback URL, and check the first study screen.
- **Pass criteria:** The wheel installs cleanly, dependencies resolve, and the browser app starts from the installed package with actionable onboarding.
- **Layer and coverage:** L1. `test_release_archive_contract.py`; planned: `le_e2e3` installed-wheel smoke.
- **Status: UNTESTED.** The v0.1.8 installation guide documents the wheel entry point. The pre-release web probe used a source checkout.

## J21 · Prepare my own raw data
Goal: Convert a permitted local source into a reusable data source.
1. In Data Preparation choose a synthetic raw layout for a supported database, validate the detected layout, then start conversion.
2. Review preparation status and register the result for selection in a new project.
- **Pass criteria:** The correct database and layout are detected, failures are actionable, and the prepared folder remains selectable without rewriting the raw source. The study can use the result as in J7.
- **Layer and coverage:** L1. `test_data_converter_inputs.py`, `test_data_converter_manifest.py`; planned: `le_e2e3` preparation and registration contract.
- **Status: UNTESTED.** The v0.1.8 installation guide describes local conversion. The pre-release walkthrough prepared official demos only.

## J22 · Inspect a definition and compare databases
Goal: Check concept mappings and compare aggregates for compatible registered sources.
1. Find a concept in the Data Dictionary and review its version, unit, declared mappings and unavailable sources.
2. In Cross-DB Benchmark, select two registered synthetic sources with the required mapping and inspect the aggregate comparison.
- **Pass criteria:** The dictionary identifies each mapping and its limitations. Comparison labels sources and units, respects versioned definitions, and suppresses unsafe cells in every displayed distribution.
- **Layer and coverage:** L1. `test_packaged_dictionary_fingerprint.py`, `test_cross_database_feasibility.py`; planned: `le_e2e3` comparison contract.
- **Status: UNTESTED.** The v0.1.8 README documents both screens. The pre-release walkthrough did not run a comparison.

## J23 · Sign in with OpenRouter
Goal: Select OpenRouter through its account sign-in and verify a model.
1. In model setup, choose Sign in with OpenRouter and complete the authorized browser flow.
2. Select a discovered model, verify the connection and send a data-free prompt.
- **Pass criteria:** The account handoff returns to the app, the selected model responds, and credentials stay absent from evidence and diagnostics.
- **Layer and coverage:** L1 + HUMAN. Planned: `le_e2e3` OpenRouter sign-in tick.
- **Status: UNTESTED.** The v0.1.8 model provider guide lists this route. The recorded account-flow test used synthetic ChatGPT/Codex only.

## J24 · Explore and adopt a research idea
Goal: Turn a topic, article or PDF into a proposed study.
1. Open Guided Copilot and provide a data-free topic or a permitted literature input.
2. Compare the suggested directions, choose one, and open its study draft for review.
- **Pass criteria:** Suggestions are tied to the provided topic or source, and selecting one carries its question and assumptions into an editable draft that awaits review.
- **Layer and coverage:** L1. `test_idea_mining_evidence_route.py`, `guided_pi_idea_flow.test.js`; planned: `le_e2e3` topic-to-draft contract.
- **Status: UNTESTED.** The v0.1.8 Guided Copilot route owns idea exploration. The pre-release walkthrough did not adopt an idea.

## J25 · Query concepts from the Python API
Goal: Get a versioned concept summary from a prepared local source in a script.
1. Use the installed Python API with a prepared synthetic source. Select a documented concept and resolve its default definition or an explicitly chosen version.
2. Compute an aggregate over the requested cohort and inspect the concept metadata and suppression state.
- **Pass criteria:** The documented API loads the intended source, reports the resolved definition and unit, and yields a safe aggregate with the expected cohort and time window.
- **Layer and coverage:** L1. `test_concept_batch_extraction.py`, `test_concept_metadata_projection.py`; planned: `le_e2e3` wheel-to-aggregate smoke.
- **Status: UNTESTED.** The v0.1.8 README documents the API flow. The pre-release walkthrough exercised browser entry only.

## J26 · Review a cohort in the data workspace
Goal: Check cohort coverage and aggregate summaries before using a cohort in a study.
1. Open Cohort Statistics with a synthetic source selected. Apply the cohort filter and open its aggregate summary and coverage view.
2. Change the filter and compare the refreshed summary with the selected source and cohort definition.
- **Pass criteria:** The displayed source, cohort and coverage follow the filter. Suppression survives every view and changing filters cannot expose a hidden cell.
- **Layer and coverage:** L1. `cohort_clinical_semantics.test.js`, `test_cohort_review_cache_concurrency.py`; planned: `le_e2e3` aggregate cohort review.
- **Status: UNTESTED.** The v0.1.8 Cohort Statistics route exposes coverage and review panels. The pre-release walkthrough did not exercise them.

## L2 allocation

Each row reserves one web flow. A1–A5 retain the coverage introduced by `le_e2e_v018`. The walkthrough rows retain allocations from `le_e2e`. Localized runs reuse the same flow. Any addition must fit the hard cap of 20, replace a row, or go to L1.

| Flow | Journey | Web scenario | Unit |
| --- | --- | --- | --- |
| F01 | J1, J4 | A1 signed-out entry and examples | `le_e2e2` |
| F02 | J4 | A2 example → Connect with draft retained → first answer | `le_e2e2` |
| F03 | J2 | A3 copyable ChatGPT URL, device code and stub model save | `le_e2e2` |
| F04 | J2 | A4 missing-Codex actionable error | `le_e2e2` |
| F05 | J9, J16 | A5 Help, Settings, Data and read-only playback | `le_e2e2` |
| F06 | J2, J3 | Walkthrough mock connection and demo registration | `le_e2e2` |
| F07 | J5 | Walkthrough plain question → answer and receipt | `le_e2e2` |
| F08 | J6, J8 | Walkthrough guarded aggregate ZIP | `le_e2e3` |
| F09 | J8 | Walkthrough raw-row and identifier refusal | `le_e2e3` |
| F10 | J18 | Walkthrough language switch with state retained | `le_e2e2` |
| F11 | J10 | Update prompt from a synthetic feed | `le_e2e2` |
| F12 | J3 | Official-demo preparation from Data while signed out | `le_e2e2` |
| F13 | J6 | Plan approval → cohort → analysis → figures/table → methods | `le_e2e3` |
| F14 | J7 | Confirm local source and query a synthetic folder | `le_e2e3` |
| F15 | J9 | Settings model switch, Help and study return | `le_e2e3` |
| F16 | J11 | Web process restart and resume | `le_e2e3` |
| F17 | J13 | Hold, cancel and confirm a review checkpoint after landing | `le_e2e3` |
| F18 | J15 | Find and apply a Method Skill | `le_e2e3` |

The per-journey layers assign all other coverage to L1, L3 or HUMAN. System-browser handoff, real credentials, Gatekeeper and installed-app lifecycle require native or HUMAN evidence.
