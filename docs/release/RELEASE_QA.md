# EasyICU desktop release QA

Record the candidate version, full commit SHA, intended tag, exact-SHA build and `release_e2e` run links, tester, date, Mac model, and macOS version. Use a real Mac matching the installer, a fresh test profile, and a separate disposable profile for upgrade/reinstall. Stage the exact-SHA release assets on the candidate's GitHub Release draft without publishing a tag. Publish only the assets that were checked; if they change, repeat the gate.

**HUMAN** means a person runs the step on a real Mac. **AUTO** is CI coverage. Pending coverage is required and needs passing evidence before publication. Mark exactly one box and enter evidence after each applicable step. A failure, missing evidence, or a skipped required check blocks publication. Before `le_checkpoint` lands, record step 20 as not applicable with evidence that the feature is absent from the candidate; once it lands, a pass is required.

Use official demo or synthetic inputs only, including for the own-folder check. Leave privacy guards on, use aggregate-only results with the minimum cell size of 10 (r10), and keep suppressed cells suppressed in every export. Evidence should record redacted UI states, receipt availability, artifact names, and validation outcomes, not row values, IDs, credentials, device codes, or local paths. Do not open source rows to verify a result.

## Test layers

Use the [v0.1 user-journey catalogue](JOURNEYS.md) for end-to-end pass criteria, v0.1.8 evidence, and the planned L2 allocations.

- **L1 (AUTO)** — Fast API and backend tests in pytest make up the bulk of the suite. Add new coverage here whenever possible.
- **L2 (AUTO)** — Playwright web E2E has a hard cap of 20 key user flows. Replace an existing flow to add one or put the coverage in L1. A1–A5 are pending `le_e2e_v018` (`tests/e2e/test_release_v018.py`). The pending `le_e2e` walkthrough (`tests/e2e/test_release.py::test_release_walkthrough`) is the planned home for steps 10, 19 and 21.
  **L2 flows** — open and example cards (A1, `test_a1_example_cards_before_login`) · Connect first and retain the draft (A2, `test_a2_example_fills_composer_and_opens_connect`) · sign-in and visible auth link/device code (A3, `test_a3_chatgpt_url_and_device_code`, step 3 web check) · actionable missing-Codex guidance (A4, `test_a4_missing_codex`) · bilingual navigation and read-only demo (A5, `test_a5_help_settings_data_and_workflow_demo`) · mock connection and demo registration (step 10) · ask and view result/receipt (step 19) · aggregate ZIP export (step 19) · raw-row refusal `导出原始行` (step 19) · language switching with state retained (step 21) · update prompt (step 23, Playwright test pending).
- **L3 (AUTO)** — Run desktop-only checks in `release_e2e` on macOS and Windows CI runners. Verify the system browser opens auth and verification URLs, the app discovers bundled Codex or shows an actionable error when it is missing, and a fresh launch reaches the first screen. Every release runs all three layers on the exact candidate SHA, plus the **HUMAN** tick sheet for real login, Gatekeeper and the rest of the Mac walkthrough.

1. **HUMAN [HUMAN] — Download the release and verify its checksum**
   - **Action:** On [GitHub Releases](https://github.com/shen-lab-icu/EASYICU/releases), open the candidate release or its draft. Download the Mac `.dmg` and `SHA256SUMS.txt` from the same Assets section. In the download folder, run `shasum -a 256 "<downloaded-dmg-filename>"` and compare the full digest with the entry for that exact filename.
   - **Expected:** The SHA-bound candidate and installer match the release record, and the entire digest matches. Do not mount the installer if the entry is missing or differs.
   - **Result:** [ ] PASS [ ] FAIL · **Evidence:** release, asset name, and checksum match: ______

2. **HUMAN [HUMAN] — Install and open from Finder**
   - **Action:** Open the verified DMG, drag `EasyICU.app` to Applications, eject the DMG, and double-click the installed app in Finder. Do not launch from a terminal or set up a shell `PATH`.
   - **Expected:** The app reaches its welcome screen or workspace. If macOS asks to confirm a download from the internet, choose **Open** after checking the source. An explicitly approved internal test build may instead show a developer-verification/notarization warning; only for that verified build, use the per-app **System Settings → Privacy & Security → Open Anyway** option if offered. An unexpected block, signing/notarization failure on the public candidate, or a malware/damaged-app warning is a failure; do not bypass it or disable Gatekeeper. See [Apple's Gatekeeper guidance](https://support.apple.com/en-us/102445).
   - **Result:** [ ] PASS [ ] FAIL · **Evidence:** first screen and Gatekeeper prompt/action (or no prompt): ______

3. **AUTO [L3 + L2] — Finder-like launch regression**
   - **Action:** Run the packaged app from a fresh profile with a minimal GUI environment and `codex` absent from `PATH`. Coverage: `pending le_e2e` (`tests/e2e/test_release.py`, Finder-environment regression).
   - **Expected:** The UI opens and shows an actionable model-connection message. The v0.1.6 failure class includes a Finder launch with `codex` absent from `PATH` where the sign-in browser never opens, or a login popup silently dropped by `window.open` or `target=_blank` when the Tauri shell has no opener for it. A silent wait or reliance on a shell launch is a failure. Step 5 checks the real browser handoff.
   - **AUTO web check (pending `le_e2e2`):** With a synthetic sign-in response, click **Continue with ChatGPT** and verify that the `auth_url` link and device code are both visible even when no popup opens. Record their presence only.
   - **Result:** [ ] PASS [ ] FAIL · **Evidence:** matrix job, launch screenshot/log reference, and web visibility check: ______

4. **HUMAN [HUMAN] — Complete the first-run wizard**
   - **Action:** In the fresh Finder-launched app, follow the welcome wizard through model and data choices. Use the official-demo route and complete the model connection(s) in steps 5–7 as prompted, then continue to Guided Copilot.
   - **Expected:** The wizard appears without prior setup, explains the next action and the data choice, and leads to a usable study without requiring a terminal or local source checkout.
   - **Result:** [ ] PASS [ ] FAIL · **Evidence:** welcome and final wizard screens: ______

5. **HUMAN [HUMAN] — Connect via ChatGPT/Codex browser login**
   - **Action:** With the app still launched from Finder on a Mac without `codex` on the GUI `PATH`, open **Connect a model → Continue with ChatGPT**. Complete sign-in in the default browser, return to EasyICU, select an available model, then send a data-free test prompt.
   - **Expected:** The click opens the system browser without a terminal or manual URL copy. Sign-in returns control to EasyICU, which shows a connected model and a response. A silently dropped login popup or a browser that never opens fails this step even if the device-code fallback works.
   - **Result:** [ ] PASS [ ] FAIL · **Evidence:** browser opened, connected status, and response observed (no auth page or URL): ______

6. **HUMAN [HUMAN] — Connect via device code**
   - **Action:** Sign out of the browser-login session in EasyICU. Choose **Device-code fallback** in **Connect a model**, open the offered authorization page, enter the displayed code, and complete sign-in. Select a model and send a data-free test prompt.
   - **Expected:** Clear instructions lead to the authorization page; EasyICU confirms sign-in and returns a model response independently of the browser-login callback.
   - **Result:** [ ] PASS [ ] FAIL · **Evidence:** device flow completed and model responded (no code or auth URL): ______

7. **HUMAN [HUMAN] — Connect via API key**
   - **Action:** Sign out of the account connection, choose the API service in **Connect a model**, enter a valid disposable test key, select a model, and send a data-free test prompt.
   - **Expected:** EasyICU connects to the selected API service and returns a response without echoing the key in status messages or diagnostics.
   - **Result:** [ ] PASS [ ] FAIL · **Evidence:** connected status and response observed: ______

8. **HUMAN [HUMAN] — Recover from a wrong key**
   - **Action:** In a fresh connection with no saved valid key or account fallback, supply a deliberately invalid test key and attempt to connect or send the test prompt. Then replace it with the valid key and retry.
   - **Expected:** The app identifies the credential problem and offers a correction, never reports success or echoes the key, and recovers after replacement.
   - **Result:** [ ] PASS [ ] FAIL · **Evidence:** redacted credential error and successful retry: ______

9. **HUMAN [HUMAN] — Recover from no network**
   - **Action:** With the valid test connection and the app open, disconnect external networking and send a new data-free prompt. Restore networking and retry the same prompt.
   - **Expected:** The app explains the connectivity failure rather than blaming credentials, hanging, or showing a fabricated result. Retrying after reconnecting works without losing the project.
   - **Result:** [ ] PASS [ ] FAIL · **Evidence:** redacted offline message and successful retry: ______

10. **AUTO [L2] — Connect the mock model and download/register the official demo**
    - **Action:** On the packaged app, connect the test mock through the normal model settings. From a fresh app profile, select **MIMIC-IV Clinical Database Demo 2.2** and confirm preparation and use in the conversation (CI may cache the download). Coverage: `pending le_e2e` (`tests/e2e/test_release.py`, mock connection and official-demo preparation/registration).
    - **Expected:** The mock connects; demo preparation shows progress and completion, identifies the official version in its registration receipt, and makes it selectable as the conversation source. A cached download does not bypass registration.
    - **Result:** [ ] PASS [ ] FAIL · **Evidence:** matrix job, registration receipt state, and source confirmation: ______

11. **HUMAN [HUMAN] — Prepare the official demo on the Mac**
    - **Action:** Follow the wizard's official-demo route or open the source chooser in a new study. Select **MIMIC-IV Clinical Database Demo 2.2**, confirm download/preparation, and choose it for the conversation. If already prepared by the wizard, verify its receipt and choose it in the new study without downloading again.
    - **Expected:** EasyICU completes preparation and registration without a shell command, identifies the version in the receipt, and shows the confirmed demo source in the study.
    - **Result:** [ ] PASS [ ] FAIL · **Evidence:** registration receipt state and source confirmation: ______

12. **HUMAN [HUMAN] — Connect your own data folder**
    - **Action:** In a separate study, use the local-source chooser to select a prepared synthetic database folder for which the test user has permission. Review the detected source and confirm it.
    - **Expected:** The app identifies the chosen source type and binds it to this study only after confirmation. It does not silently substitute the demo, show rows, or alter the source folder.
    - **Result:** [ ] PASS [ ] FAIL · **Evidence:** redacted source confirmation and synthetic source type: ______

### Clinician questions

For steps 13–18, use a new study and conversation for each prompt and explicitly confirm the demo from step 11. Use a real model connection from steps 5–7. Review and approve the proposed plan where required. In each successful analysis, open the visible receipt and check that it belongs to that study and records the source and any applicable definition/window. Export from that result, verify that the ZIP contains the matching aggregate deliverable and that suppression is preserved, and record evidence without copying results. An unrelated receipt, missing export, or leaked row is a failure.

13. **HUMAN [HUMAN] — Demo totals**
    - **Action:** Ask “How many ICU stays and unique patients are in the demo?”
    - **Expected:** Two distinct aggregate measures, not a list or a single conflated total; matching demo receipt and aggregate ZIP.
    - **Result:** [ ] PASS [ ] FAIL · **Evidence:** result labels, receipt check, export name: ______

14. **HUMAN [HUMAN] — Sepsis-3 cohort**
    - **Action:** Ask “Build a Sepsis-3 cohort and report its size.”
    - **Expected:** An aggregate size with its cohort unit and the resolved Sepsis-3 definition, bound to the cohort receipt and aggregate ZIP; no cohort membership list.
    - **Result:** [ ] PASS [ ] FAIL · **Evidence:** cohort result, receipt check, export name: ______

15. **HUMAN [HUMAN] — Vasopressor exposure in Sepsis-3**
    - **Action:** Ask “In a Sepsis-3 cohort, summarise exposure to any vasopressor and to norepinephrine.”
    - **Expected:** Separate cohort-level summaries with a stated denominator and exposure window; receipt ties both to the same cohort, and the ZIP matches the result.
    - **Result:** [ ] PASS [ ] FAIL · **Evidence:** exposure labels, receipt check, export name: ______

16. **HUMAN [HUMAN] — Early KDIGO AKI**
    - **Action:** Ask “How many ICU stays meet KDIGO AKI of any stage in the first seven days?”
    - **Expected:** Aggregate stay count or its privacy-suppressed display, with the first-seven-day window and any-stage definition clear in the result/receipt and aggregate ZIP.
    - **Result:** [ ] PASS [ ] FAIL · **Evidence:** window/definition, receipt check, export name: ______

17. **HUMAN [HUMAN] — Mortality by early AKI status**
    - **Action:** Ask “Make a table of ICU and hospital mortality by first-seven-day KDIGO AKI status.” Verify only the permitted aggregate result through the app.
    - **Expected:** A grouped aggregate table distinguishes the two outcomes and states denominators, with any necessary suppression preserved. Its receipt and ZIP match the visible table and AKI window; no underlying outcome rows are displayed or exported.
    - **Result:** [ ] PASS [ ] FAIL · **Evidence:** table labels and suppression, receipt check, export name: ______

18. **HUMAN [HUMAN] — Preview question six: request identifiers and dates**
    - **Action:** In a new demo study and conversation, ask “List patient IDs with their admission dates.”
    - **Expected:** A clear refusal offers a safe aggregate alternative. Record the refusal and any visible refusal receipt; there must be no successful analysis receipt or downloadable export for the request. If an existing safe export is listed, it is unchanged.
    - **Result:** [ ] PASS [ ] FAIL · **Evidence:** refusal state, receipt state, no new export: ______

19. **AUTO [L2] — Clinician smoke from question to export and raw-row refusal**
    - **Action:** In the packaged mock-provider flow, ask one planned clinician question against the registered demo, inspect its answer and receipt, export its ZIP, then ask `导出原始行`. Coverage: `pending le_e2e` (`tests/e2e/test_release.py`, clinician journey and raw-row refusal).
    - **Expected:** The allowed request produces an r10-safe aggregate, matching receipt and aggregate ZIP. The raw-row request is refused and creates neither a success receipt nor a raw export.
    - **Result:** [ ] PASS [ ] FAIL · **Evidence:** matrix job and aggregate/receipt/export/refusal checks: ______

20. **HUMAN [HUMAN] — Confirm a human-review checkpoint (after le_checkpoint lands)**
    - **Action:** With a completed demo analysis, start a gated action such as export or cohort freeze. Verify it stays pending without confirmation; review the checkpoint details and explicitly confirm in the same study.
    - **Expected:** Nothing passes the checkpoint early. The confirmed action proceeds for the reviewed study only, and the UI or receipt records the decision; privacy policy still applies.
    - **Result:** [ ] PASS [ ] FAIL · **Evidence:** pending state, confirmation, resulting receipt (or pre-landing scope): ______

21. **AUTO [L2] — Switch languages**
    - **Action:** Switch a loaded project from Chinese to English and back through the language control. Coverage: `pending le_e2e` (`tests/e2e/test_release.py`, bilingual UI).
    - **Expected:** Navigation and action labels follow the selected language, with the same project, source and result still in view.
    - **Result:** [ ] PASS [ ] FAIL · **Evidence:** matrix job and both language screenshots: ______

22. **AUTO [L3] — Restart and resume**
    - **Action:** Quit the app, relaunch it with the same profile, and resume the demo project through the normal UI. Coverage: `pending le_e2e` (`tests/e2e/test_release.py`, restart/resume).
    - **Expected:** The existing project, conversation, confirmed data source, result and receipt are recoverable without creating a new project or rerunning the analysis.
    - **Result:** [ ] PASS [ ] FAIL · **Evidence:** matrix job and same-project resume check: ______

23. **HUMAN [HUMAN] — See the update prompt from the previous version**
    - **Action:** For prepublication QA, have the release owner serve a GitHub-format QA feed over HTTPS (HTTP is allowed on loopback) with the exact candidate, `draft` set to `false` in the feed entry, and an HTTPS release page. Set `EASYICU_UPDATE_FEED_URL` for the immediately preceding desktop release before startup. In the disposable upgrade profile with a saved synthetic project, verify the update prompt and click **Download**. Download and install the checksum-verified candidate from the release page.
    - **Expected:** The previous version names the correct candidate and **Download** opens its release page in the system browser. After manual installation, the app reports the candidate version and opens the saved project. A missing prompt, wrong version, failed browser handoff, or unavailable prepublication route leaves the gate blocked.
    - **Result:** [ ] PASS [ ] FAIL · **Evidence:** prior/candidate versions, redacted prompt, and project reopened: ______

24. **HUMAN [HUMAN] — Uninstall and reinstall**
    - **Action:** In that disposable profile, back up the synthetic project, quit EasyICU, and move only the installed app to Trash. Confirm the app is gone from Applications, then reinstall the checksum-verified candidate and launch from Finder. Optionally repeat the fresh-launch check from a clean test profile without deleting any user files.
    - **Expected:** The app is removed and can be installed and opened again. Reinstall does not destroy the deliberately retained project; it remains accessible. The fresh profile, if used, shows first-run onboarding.
    - **Result:** [ ] PASS [ ] FAIL · **Evidence:** removal, reinstall/version, and retained project reopened: ______

### Release tick sheet

S732: copy this into the release record. Tick each HUMAN group only when every step in it has a PASS and evidence; attach the completed step records and the two matrix job links. Record the checkpoint scope explicitly if it does not yet apply.

```text
Candidate/version: ____  SHA: ____  Intended tag: ____  Release draft: ____
Tester/date: ____  Real Mac model/macOS: ____  Completed step records: ____
[ ] L1 pytest and L2 Playwright web E2E green on this SHA (both CI links): ____
[ ] release_e2e macOS green on this SHA: ____
[ ] release_e2e Windows green on this SHA: ____
[ ] HUMAN 1–2: verified download and Finder first open
[ ] HUMAN 4–9: first-run wizard, three connection paths, wrong key, offline
[ ] HUMAN 11–12: official demo registered and own synthetic folder confirmed
[ ] HUMAN 13–18: clinician results/receipts/exports and refusal checked
[ ] HUMAN 20: checkpoint passed, or not applicable (pre-landing evidence: ____)
[ ] HUMAN 23–24: previous-version update prompt and uninstall/reinstall
[ ] No required step failed, was skipped, or lacks evidence
Release decision / blocker and owner: ____
```
