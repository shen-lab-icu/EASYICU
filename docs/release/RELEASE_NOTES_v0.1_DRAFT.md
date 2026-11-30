# DRAFT — EasyICU v0.1 release notes

## Research runs on the pi engine

- Guided Copilot can run studies with `engine=pi`. In **Settings → Research engine**,
  choose pi to use the registered research tools and task skills. The run view
  shows progress, tool calls, guard status, and available deliverables.
  [Engine routing](../../src/easyicu/pi_engine/INTERFACES.md#L52) ·
  [Settings](../../src/easyicu/webserver/static/js/screens-settings.js#L618) ·
  [Run view](../../src/easyicu/webserver/static/js/screens-guided-pi-engine.js#L1) ·
  `3cf8d00b0`, `4839affde`
- A source checkout also has a headless pi launcher. The existing Copilot session
  and its legacy engine path remain available. Pi reuses EasyICU's concept and
  cohort APIs, analysis methods, and manuscript writers. The Python API,
  `easyicu-webapp`, and `easyicu-research-agent` remain documented entry points.
  [Headless launcher](../../tools/pi_engine/run_engine_pi.sh) ·
  [Library reuse](../../src/easyicu/pi_engine/INTERFACES.md#L58) ·
  [Entry points](../../README.md#L105) · `fc50c1e37`

## Disclosure — v0.1.4 error-path leak

In v0.1.4 (`aa660efab`) and at the current development tip, some errors in the
on-device repair and Copilot job-status paths could put table text into requests
sent to the user's configured model provider. Both paths remain affected
pending the fix (`fixed in TODO(source: le_legacyfix train)`).

The pre-release synthetic error-path audit measured the same counts at both
revisions for the legacy repair and Copilot job-status paths.

- On-device repair (L), with `engine=legacy` (default), showed the behavior in
  **10 of 11 applicable error types**. The path is used by the
  `easyicu-research-agent` CLI and in on-device web/desktop analysis.
- Web/desktop Copilot job status (W) showed the behavior in **1 of 6 applicable
  error types**.
- External-policy repair (E) had **0 affected error types** in both revisions.
- The `engine=pi` gateway control (P) had **0 affected error types** at the
  development tip.

The train21 fix covers only the `engine=pi` gateway and the headless pi
launcher. On those paths, the model receives fixed error labels and schema
hints in place of raw exception text. **Upgrade to a build that includes the
train21 fix.** Then select `engine=pi` in web/desktop Copilot or use that
build's headless pi launcher. S3027 landed in train21 at `a87a94385`
(`le_e3ern` `6e2389d6b`, pi-engine train tip `6ebd15939`).
[Error-label implementation](../../src/easyicu/pi_engine/errors.py) ·
[Provider-payload checks](../../tests/pi_engine/test_provider_payload_canary_review.py) ·
`3a4942917`, `3f06b48ea`

## Egress gateway scope

See [What the pi engine sends to a model provider](../DATA_FLOW.md) (S3046,
`afc2309c9`, updated in `010f1ff43`) for the scope and limits of the headless
pi engine gateway.

## In-place definition fixes since v0.1.4

The reports describe implementation and registration corrections. Database
entries give the affected or audited scope documented for each fix. The
inventory is based on reports added after `aa660efab` and present at `8b66f486b`.

| Concept | What changed | Affected databases | DEF_DIFF |
| --- | --- | --- | --- |
| `nsaid@v2` | Excludes aspirin from the MIMIC-IV eMAR selector for systemic NSAIDs. | MIMIC-IV | [DEF_DIFF_LDNSAIDSEL.md](../../DEF_DIFF_LDNSAIDSEL.md) |
| Urine windows and rates | Retains collection rows when mixed requests lack usable weight, measures gaps between retained urine buckets, and uses the weight valid at the rate anchor. `f2810bf11`, `60e543fc6` | Shared resolver (MIMIC-IV and eICU audited) | [DEF_DIFF_LDUOFIX3.md](../../DEF_DIFF_LDUOFIX3.md) |
| `vaso_ind@v2` | Keeps the longest duration for each drug when records share a start. [Changelog](../../CHANGELOG.md#L73) | eICU | [DEF_DIFF_LDVASOMERGE.md](../../DEF_DIFF_LDVASOMERGE.md) |
| `vaso_ind@v2` and legacy infusion durations/rates | Handles both numeric and unit-bearing durations. The duration callback gives stops precedence at tied source points. The legacy rate converter takes the largest numeric setting at a tied start. | eICU | [DEF_DIFF_LDVASOMERGE2.md](../../DEF_DIFF_LDVASOMERGE2.md) |
| `norepi_equiv@v2` | Enforces the registered inclusive bound on the recursive output after combining drug contributions. | Shared resolver. Output changes verified in MIMIC-IV, eICU, HiRID, and AUMC. | [DEF_DIFF_LDNOREPIFIX.md](../../DEF_DIFF_LDNOREPIFIX.md) |
| Static `weight` | Applies the registered inclusive bounds to converted observations before choosing a source and taking the stay median. | Shared static resolver. Full-cohort changes verified in MIMIC-IV, eICU, and SICdb. | [DEF_DIFF_LDWTFIX.md](../../DEF_DIFF_LDWTFIX.md) |
| `fluid_balance_cumulative@v2` registration and other reviewed bounds | Removes the cumulative minimum and maximum with equal hourly output digests in the audit. Enforces registered bounds for age, APACHE IV outputs, height, and weight, and removes extraneous bound metadata from driving-pressure concepts, urine windows, and daily urine (`urine24`, `urine24_est`). | MIMIC-IV, eICU (audited) | [DEF_DIFF_LDBNDREV.md](../../DEF_DIFF_LDBNDREV.md) |
| Vasopressin rates and infusion durations | Reads the final nonempty parenthesized vasopressin unit. Checks the inclusive duration gap before converting offsets to hours. | eICU, eICU Demo | [DEF_DIFF_LDEICUVPFIX.md](../../DEF_DIFF_LDEICUVPFIX.md) |
| Vasopressor episode ties and dose windows | Orders same-minute settings by source entry and computes exact minute endpoints for duration-based dose windows. | eICU, eICU Demo | [DEF_DIFF_LDEICUVPFIX2.md](../../DEF_DIFF_LDEICUVPFIX2.md) |
| `samp@v1` | Publishes callback timestamps for unaligned unbinned requests and exact elapsed hours for aligned unbinned requests. | MIMIC-III | [DEF_DIFF_LDSAMPFIX.md](../../DEF_DIFF_LDSAMPFIX.md) |
| `kdigo_creatinine_input` | Requires a known ICU stay and a finite clock for the published alias and records exclusions in its availability receipt. | MIMIC-III | [DEF_DIFF_LDCREFIX.md](../../DEF_DIFF_LDCREFIX.md) |
| Native `urine` | Nets signed volumes at full timestamp precision before publishing ICU-relative minutes. | MIMIC-III | [DEF_DIFF_LDMIIIUOFIX.md](../../DEF_DIFF_LDMIIIUOFIX.md) |
| Native `susp_inf@v2` | Pairs antibiotic and culture events on their native clocks for explicit native requests. Supplied intervals still use the requested grid. | MIMIC-IV, MIMIC-IV Demo | [DEF_DIFF_LDSUSPFIX.md](../../DEF_DIFF_LDSUSPFIX.md) |
| Native row bounds | Applies registered inclusive bounds after unit conversion and before native source selection. | Mapped native sources using the shared filter. Full-cohort comparison in MIMIC-IV. | [DEF_DIFF_NATBND.md](../../DEF_DIFF_NATBND.md) |
| Finalized native medication rates | Enforces registered bounds on finalized native vasopressin, dobutamine, epinephrine, milrinone, norepinephrine, and propofol rates. | eICU, HiRID | [DEF_DIFF_LDGAPRATE.md](../../DEF_DIFF_LDGAPRATE.md) |
| Native medication-rate bounds accounting | Records finalized native drops separately from source-table hourly bounds counts. | eICU, HiRID | [DEF_DIFF_LDGAPRATE2.md](../../DEF_DIFF_LDGAPRATE2.md) |

## S2941 versioned corrections

The S2941 reseal (`abedca82a`) registered the following corrections and
inherited version changes. [Definition registry](../../src/easyicu/data/concept-digests.LOCK.json) ·
[Version transitions](../../CHANGELOG.md#L82)

| Area | Corrected definitions |
| --- | --- |
| Medication and dose calculations | `dobu_rate@v2`, `dobu_rate_max@v2`, `dobu60@v2`, `epi_rate@v2`, `epi_rate_max@v2`, `epi60@v2`, `norepi_rate@v2`, `norepi_rate_max@v2`, `norepi60@v2`, `norepi_equiv@v2`, `phn_rate@v2`, `phn_rate_max@v2`, `propofol_rate@v2`, `nsaid@v2` |
| Circulation and organ-failure scores | `vaso_ind@v2`, `circ_event@v2`, `circ_failure@v2`, `sofa_cardio@v2`, `sofa@v2`, `sofa2_cardio@2025-v2`, `sofa2@2025-v2` |
| Laboratory and other measurements | `anion_gap@v2`, `ca@v2`, `corrected_calcium@v2`, `bmi@v2`, `cvp_raw@v2`, `cvp@v2`, `cvp_qc@v2`, `egfr@v2`, `driving_pres_controlled@v2` |
| Infection and Sepsis-3 inputs and scores | `death@v2`, `susp_inf@v2`, `sep3@2016-v2`, `sep3_sofa2@2025-sensitivity-v2` |
| Fluid accounting | `fluid_balance@v2`, `fluid_balance_cumulative@v2` |

Results produced with the old definitions can be reproduced with EasyICU
**0.1.5 or earlier** using the build that still contains the original `@v1`
definitions (or the original year-based versions for SOFA-2 and Sepsis-3).
[Reproduction notes in the changelog](../../CHANGELOG.md#L82) ·
[Definition identity and current limits](../DEFINITION_CHANGE_PROCESS.md#L8)

## Install, upgrade, or reproduce

- Back up your research directory and application state before upgrading. For
  desktop, install the platform package that includes the train21 fix using
  the desktop instructions. For the Python or browser interface, activate your
  environment and run `python -m pip install --upgrade "./<fixed-wheel>.whl[webapp]"`
  with the filename of the fixed wheel, then `python -m pip check`. Start the
  browser interface with `easyicu-webapp`. For Python API use, omit `[webapp]`.
  [Installation steps](../installation.md) · `a87a94385`
- To pin `@v1` for reproduction, install the exact earlier wheel or Git commit
  that contains it in a separate environment. Use
  `python -m pip install "./<archived-wheel>.whl"` with the archived filename,
  or append the recorded commit to the Git installation URL with `@<commit>`.
  Keep the original dependency versions and verify the resolved definition
  identity before rerunning. The resolver selects the installed build's
  current version.
  [Pinned source installation](../installation.md#L44-L51) ·
  [Definition resolver](../../src/easyicu/concept/definition_identity.py#L218) ·
  [Definition-change process](../DEFINITION_CHANGE_PROCESS.md)
- Review [provider data flow](../DATA_FLOW.md) and the
  [definition-change process](../DEFINITION_CHANGE_PROCESS.md) when preparing
  an upgrade or reviewing a definition change.

TODO(source) — Confirm the public release tag and artifact filenames that
contain the train21 fix before publishing these notes.
