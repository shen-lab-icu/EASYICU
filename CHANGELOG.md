# Changelog

## 0.1.5 — unreleased

- opt-in variants (S3001), defaults unchanged
- Figure 2 canonical9 benchmark retired from the live suite (not used by the current manuscript); v3/v4 verified from their seals only.

- Default change — positive-only concepts in windowed builds now assessable-negative.

- Known issue: in an export of selected modules, longitudinal modules need `outcome`
  in the same export, and eICU `ventilator` also needs `demographics`. Without them,
  publication fails after extraction has finished: a missing `outcome` stops with
  `native_export_time_bounds_dependency_missing`, and a missing `demographics` stops
  eICU `ventilator` with a `ValueError`. The default module selection includes both.
  See `docs/extraction_resource_strategy.md`, item 12.

### Fixes
- Preserve absolute source clocks for MIMIC-IV eGFR and MIMIC-III P/F and ventilation windows, and clip MIMIC-IV ventilation durations by ICU overlap on unaligned requests (#742).

- Unbinned shock indices and pulse pressure pair their component measurements at native timestamps on admission-relative and unaligned clocks.

- vancomycin_piperacillin_tazobactam is opt-in, as documented; it was erroneously in the default medications group (released v0.1.4 kept it in the opt-in diuretic_nephrotoxin module, so no public release exported it by default).

- Nephrotoxin co-exposure (`vancomycin_piperacillin_tazobactam`) returns a typed `not_evaluable` result when a required component is missing. Valid results are unchanged (S2968).

### Definition changes / implementation fixes

- Count finalized native medication-rate bounds drops at the output stage and attribute legacy hourly bounds counts to their source tables (S3017). [Definition diff](DEF_DIFF_LDGAPRATE2.md)

- Enforce the registered inclusive bounds on finalized native medication rates for eICU vasopressin and HiRID dobutamine, epinephrine, milrinone, norepinephrine, and propofol (S2995). The existing hourly rate validation and aggregation are preserved. [Definition diff](DEF_DIFF_LDGAPRATE.md)
- MIMIC-III `samp` publishes the callback timestamp on unaligned unbinned requests and uses exact elapsed hours on aligned unbinned requests. [DEF_DIFF_LDSAMPFIX.md](DEF_DIFF_LDSAMPFIX.md)
- Explicit native MIMIC-IV `susp_inf` requests pair antibiotic and culture events on their native clocks (S3017). Requests with a supplied interval continue to use that grid. [DEF_DIFF_LDSUSPFIX.md](DEF_DIFF_LDSUSPFIX.md)

- Static `weight` applies the registered 1–500 kg bounds to converted observations before source selection and the stay median. In both hourly and static scalar comparisons, weight changes across 20 MIMIC-IV stays, 40 eICU stays, and 30 stays in each of the two local SICdb releases (r10). The MIMIC-IV conformance recheck is DD. [DEF_DIFF_LDWTFIX.md](DEF_DIFF_LDWTFIX.md)

- S3020 output enforcement. The resolver applies the registered inclusive bounds to `age`, `apache_iv`, `apache_iv_pred_hosp_mort`, `height`, and `weight`. The default hourly run removes 50 height rows across 50 stays and 10 weight rows across 10 stays in MIMIC-IV, and 30 weight rows across 30 stays in eICU (r10). Other mapped hourly cells have zero removals. Weight enforcement also removes 400 rows across 10 stays in MIMIC-IV and 310 rows across 20 stays in eICU from each hourly urine-rate window (r10). [DEF_DIFF_LDBNDREV.md](DEF_DIFF_LDBNDREV.md)

- S3020 registration corrections. Removed unsupported output limits from `driving_pres`, `driving_pres_controlled`, `uo_6h`, `uo_12h`, `uo_24h`, `urine24`, and `urine24_est`. The metadata edits contribute zero output changes. [BOUND_REVIEW.md](BOUND_REVIEW.md) · [DEF_DIFF_LDBNDREV.md](DEF_DIFF_LDBNDREV.md)

- S3029 registration correction. Removed the unsupported min and max for `fluid_balance_cumulative`. MIMIC-IV and eICU hourly output digests are unchanged. [BOUND_REVIEW.md](BOUND_REVIEW.md) · [DEF_DIFF_LDBNDREV.md](DEF_DIFF_LDBNDREV.md)

- MIMIC-III `kdigo_creatinine_input` now requires a known ICU stay and a finite clock (S3036a). The alias availability receipt reports the rows retained and the rows rejected. [DEF_DIFF_LDCREFIX.md](DEF_DIFF_LDCREFIX.md)

- MIMIC-III native `urine` now nets signed volumes at their original timestamp precision before publishing ICU-relative minutes. Default hourly output matches the previous implementation across MIMIC-III, MIMIC-IV, and eICU. [DEF_DIFF_LDMIIIUOFIX.md](DEF_DIFF_LDMIIIUOFIX.md)

- eICU vasopressor durations order same-minute settings by source entry and use exact minute endpoints for `*60` windows. The [DEF_DIFF](DEF_DIFF_LDEICUVPFIX2.md) records the two S2970 duration exceptions and the downstream comparisons.
- eICU `adh_rate` and `adh_rate_max` now parse the final nonempty parenthesized unit on vasopressin labels. [DEF_DIFF_LDEICUVPFIX.md](DEF_DIFF_LDEICUVPFIX.md)
- eICU `dobu_dur`, `dopa_dur`, `epi_dur`, and `norepi_dur` now compare infusion gaps before converting offsets to hours, preserving the inclusive five-hour boundary. [DEF_DIFF_LDEICUVPFIX.md](DEF_DIFF_LDEICUVPFIX.md)

- `nsaid@v2` excludes aspirin from MIMIC-IV eMAR administration in place (S3025). Aspirin was wrongly included; the selector now matches the stated definition (non-aspirin COX inhibitors) and mimic-code `medication/nsaid.sql`. MIMIC-IV `nsaid_24h` positive stays: 16,190 → 2,430 (r10). The default hourly output changes 62,110 rows across 17,930 stays. Each `nsaid_24h` replay layer loses 13,760 positive stays (r10, `INHERITOR_FLAG`). [DEF_DIFF_LDNSAIDSEL.md](DEF_DIFF_LDNSAIDSEL.md)
- `norepi_equiv` now enforces its registered inclusive 0–5 output bound after recursive dose calculation (S3017 ③). The default hourly fix removes 10 rows across fewer than 10 stays in MIMIC-IV and 60 rows across 10 stays in eICU (r10). The native counts match in MIMIC-IV and eICU. Hourly comparisons also remove 10 rows across 10 stays in HiRID and 20 rows across fewer than 10 stays in AUMC (r10). SICdb, MIMIC-IV Demo, and eICU Demo each have fewer than 10 rows and stays affected (zero verified removals). MIMIC-III is outside the CSV guard's comparison scope, and the MIMIC-III Demo has no local columnar install. [DEF_DIFF_LDNOREPIFIX.md](DEF_DIFF_LDNOREPIFIX.md)
- **Urine request-composition dependence (A, S3017).** The hourly `uo_6h`,
  `uo_12h`, `uo_24h` and their coverage and partial-window outputs preserve keys for
  stays without an eligible weight. The crossed replay assigns 19,820 rows across
  1,380 MIMIC-IV stays and 37,940 rows across 4,640 eICU stays exclusively to A
  for each of the nine rate-family outputs.
- **Urine gap predecessor (B, S3020).** Measure gaps between retained urine
  buckets after applying the registered volume bounds. B exclusively changes 760
  MIMIC-IV `urine` rows across 290 stays, fewer than 10 rows in each rate-family
  output, and 10–50 rows in each `urine24` output. Each affected derived output
  changes in fewer than 10 stays. The eICU digests are equal for B, and the A/B
  interaction class is empty on both cohorts.
- **Timed urine weight linkage (C).** Accept losslessly matched mixed-dtype keys
  and honor a proven unkeyed singleton's explicit stop at the rate anchor. The
  reviewed and repaired default digests match for all 17 urine outputs on both
  cohorts. Counts are for the default 1 h outputs and are floored to ten.
  See [DEF_DIFF_LDUOFIX3.md](DEF_DIFF_LDUOFIX3.md) for per-concept counts.
- **Inherited coverage change from A (S3028).** With the urine windows now
  independent of request composition, eICU `rrt_criteria` and `sofa2_renal`
  gain non-missing hourly coverage: 4,576,970 to 4,612,090 rows (+0.76 pp,
  +0.77% relative; `INHERITOR_FLAG`). This is the expected effect of removing
  the defect; both score rules are unchanged.

- eICU `vaso_ind` now keeps the longest duration for each drug at a shared start. At the default 1-hour interval, the fix restores 1,830 rows across 40 stays (counts floored to 10), changing the output digest without changing the definition version ([DEF_DIFF_LDVASOMERGE.md](DEF_DIFF_LDVASOMERGE.md)).

- eICU now honors unit-bearing durations alongside numeric hours in `vaso_ind`, resolves tied duration source points with stops first, and carries the largest numeric setting at a tied start in legacy infusion rates.
  The default 1-hour change covers 180 `vaso_ind` rows across 30 stays, 580 `norepi_dur` rows across 80 stays, 30 `dobu_dur` rows across fewer than 10 stays, and fewer than 10 rows and stays each for `dopa_dur` and `epi_dur` ([DEF_DIFF_LDVASOMERGE2.md](DEF_DIFF_LDVASOMERGE2.md), r10 counts).
  Inherited changes cover 560 `norepi60` rows across 80 stays, 30 `dobu60` rows across fewer than 10 stays, and fewer than 10 rows and stays each for `dopa60` and `epi60`. The hourly and maximum-rate digests match the base.
  The dose changes propagate to 550 `sofa_cardio` and 550 `sofa2_cardio` rows across 60 stays each, 600 `sofa` rows across 20 stays, and 700 `sofa2` rows across 20 stays. Both Sepsis-3 variants and the circulatory event and failure outputs match the base digest.

- Enforce registered per-row bounds after unit conversion on native loads (S2995). Earlier behavior remains reproducible with EasyICU 0.1.5.

- `circ_event@v1 → @v2`: inherits `norepi_rate@v2` (input correction); own rule unchanged. Results computed with @v1 are reproducible with EasyICU 0.1.5 (or earlier)
- `circ_failure@v1 → @v2`: inherits `norepi_rate@v2` (input correction); own rule unchanged. Results computed with @v1 are reproducible with EasyICU 0.1.5 (or earlier)
- `dobu60@v1 → @v2`: inherits `dobu_rate@v2` (input correction); own rule unchanged. Results computed with @v1 are reproducible with EasyICU 0.1.5 (or earlier)
- `dobu_rate@v1 → @v2`: scale literal eICU and eICU Demo mg/kg/min to mcg/kg/min before hourly reduction, [ricu unit conversion](https://github.com/eth-mds/ricu/blob/c0efac720dbe72caaf63b361b6978a24383835bf/R/callback-itm.R#L440-L469). Results computed with @v1 are reproducible with EasyICU 0.1.5 (or earlier)
- `dobu_rate_max@v1 → @v2`: scale literal eICU and eICU Demo mg/kg/min to mcg/kg/min before hourly reduction, [ricu unit conversion](https://github.com/eth-mds/ricu/blob/c0efac720dbe72caaf63b361b6978a24383835bf/R/callback-itm.R#L440-L469). Results computed with @v1 are reproducible with EasyICU 0.1.5 (or earlier)
- `epi60@v1 → @v2`: inherits `epi_rate@v2` (input correction); own rule unchanged. Results computed with @v1 are reproducible with EasyICU 0.1.5 (or earlier)
- `epi_rate@v1 → @v2`: scale literal eICU and eICU Demo mg/kg/min to mcg/kg/min before hourly reduction, [ricu unit conversion](https://github.com/eth-mds/ricu/blob/c0efac720dbe72caaf63b361b6978a24383835bf/R/callback-itm.R#L440-L469). Results computed with @v1 are reproducible with EasyICU 0.1.5 (or earlier)
- `epi_rate_max@v1 → @v2`: scale literal eICU and eICU Demo mg/kg/min to mcg/kg/min before hourly reduction, [ricu unit conversion](https://github.com/eth-mds/ricu/blob/c0efac720dbe72caaf63b361b6978a24383835bf/R/callback-itm.R#L440-L469). Results computed with @v1 are reproducible with EasyICU 0.1.5 (or earlier)
- `norepi60@v1 → @v2`: inherits `norepi_rate@v2` (input correction); own rule unchanged. Results computed with @v1 are reproducible with EasyICU 0.1.5 (or earlier)
- `norepi_equiv@v1 → @v2`: inherits `norepi_rate@v2` (input correction); own rule unchanged. Results computed with @v1 are reproducible with EasyICU 0.1.5 (or earlier)
- `norepi_rate@v1 → @v2`: scale literal eICU and eICU Demo mg/kg/min to mcg/kg/min before hourly reduction, [ricu unit conversion](https://github.com/eth-mds/ricu/blob/c0efac720dbe72caaf63b361b6978a24383835bf/R/callback-itm.R#L440-L469). Results computed with @v1 are reproducible with EasyICU 0.1.5 (or earlier)
- `norepi_rate_max@v1 → @v2`: scale literal eICU and eICU Demo mg/kg/min to mcg/kg/min before hourly reduction, [ricu unit conversion](https://github.com/eth-mds/ricu/blob/c0efac720dbe72caaf63b361b6978a24383835bf/R/callback-itm.R#L440-L469). Results computed with @v1 are reproducible with EasyICU 0.1.5 (or earlier)
- `phn_rate@v1 → @v2`: scale literal eICU and eICU Demo mg/kg/min to mcg/kg/min before hourly reduction, [ricu unit conversion](https://github.com/eth-mds/ricu/blob/c0efac720dbe72caaf63b361b6978a24383835bf/R/callback-itm.R#L440-L469). Results computed with @v1 are reproducible with EasyICU 0.1.5 (or earlier)
- `phn_rate_max@v1 → @v2`: scale literal eICU and eICU Demo mg/kg/min to mcg/kg/min before hourly reduction, [ricu unit conversion](https://github.com/eth-mds/ricu/blob/c0efac720dbe72caaf63b361b6978a24383835bf/R/callback-itm.R#L440-L469). Results computed with @v1 are reproducible with EasyICU 0.1.5 (or earlier)
- `propofol_rate@v1 → @v2`: scale literal eICU and eICU Demo mg/kg/min to mcg/kg/min before hourly reduction, [ricu unit conversion](https://github.com/eth-mds/ricu/blob/c0efac720dbe72caaf63b361b6978a24383835bf/R/callback-itm.R#L440-L469). Results computed with @v1 are reproducible with EasyICU 0.1.5 (or earlier)
- `sep3@2016 → @2016-v2`: inherits `norepi_rate@v2` (input correction); own rule unchanged. Results computed with @2016 are reproducible with EasyICU 0.1.5 (or earlier)
- `sep3_sofa2@2025-sensitivity-v1 → @2025-sensitivity-v2`: inherits `norepi_rate@v2` (input correction); own rule unchanged. Results computed with @2025-sensitivity-v1 are reproducible with EasyICU 0.1.5 (or earlier)
- `sofa@v1 → @v2`: inherits `norepi_rate@v2` (input correction); own rule unchanged. Results computed with @v1 are reproducible with EasyICU 0.1.5 (or earlier)
- `sofa2@2025 → @2025-v2`: inherits `norepi_rate@v2` (input correction); own rule unchanged. Results computed with @2025 are reproducible with EasyICU 0.1.5 (or earlier)
- `sofa2_cardio@2025 → @2025-v2`: inherits `norepi_rate@v2` (input correction); own rule unchanged. Results computed with @2025 are reproducible with EasyICU 0.1.5 (or earlier)
- `sofa_cardio@v1 → @v2`: inherits `norepi_rate@v2` (input correction); own rule unchanged. Results computed with @v1 are reproducible with EasyICU 0.1.5 (or earlier)
- `vaso_ind@v1 → @v2`: inherits `norepi_rate@v2` (input correction); own rule unchanged. Results computed with @v1 are reproducible with EasyICU 0.1.5 (or earlier)

- `nsaid@v1 → @v2`: MIMIC-IV adds dose-confirmed systemic eMAR NSAID administration alongside ICU ketorolac, MIMIC-IV eMAR and mimic-code NSAID vocabulary (c7e07560). Results computed with @v1 are reproducible with EasyICU 0.1.5 (or earlier).

- `anion_gap@v1 → @v2`: uses measured MIMIC-IV chemistry and complete native-draw panels for MIMIC-III and eICU, [mimic-code chemistry](https://github.com/MIT-LCP/mimic-code/blob/c7e07560/mimic-iv/concepts_postgres/measurement/chemistry.sql) and [eICU lab](https://eicu.mit.edu/eicutables/lab/). SICdb pairs blood-gas analyzer sodium, chloride and bicarbonate at the exact offset without potassium. HiRID pairs sodium, chloride and arterial bicarbonate at the exact observation offset, rejecting conflicts before applying component bounds. Both keep the hourly maximum potassium-free gap from eligible samples (user S2994). Results computed with @v1 are reproducible with EasyICU 0.1.5 (or earlier)
- `ca@v1 → @v2`: normalizes eICU total calcium to mg/dL before bounds, [eICU lab units](https://eicu.mit.edu/eicutables/lab/) and ricu 0.6.3. Results computed with @v1 are reproducible with EasyICU 0.1.5 (or earlier)
- `corrected_calcium@v1 → @v2`: inherits `ca@v2` (input correction); own rule unchanged. Results computed with @v1 are reproducible with EasyICU 0.1.5 (or earlier)

- `bmi@v1 → @v2`: Align dictionary limits with the inclusive 10–100 BMI callback and keep published data byte-identical (zero data changes), ricu 0.6.3 BMI callback. Results computed with @v1 are reproducible with EasyICU 0.1.5 (or earlier)
- `cvp_raw@v1 → @v2`: Apply the inclusive −5 mmHg lower bound to the AUMC linked CVP channel, AmsterdamUMCdb item dictionary and lane D Part A replay. Results computed with @v1 are reproducible with EasyICU 0.1.5 (or earlier)
- `cvp@v1 → @v2`: inherits `cvp_raw@v2` (input correction); own rule unchanged. Results computed with @v1 are reproducible with EasyICU 0.1.5 (or earlier)
- `cvp_qc@v1 → @v2`: inherits `cvp_raw@v2` (input correction); own rule unchanged. Results computed with @v1 are reproducible with EasyICU 0.1.5 (or earlier)
- `death@v1 → @v2`: Use the eICU Demo hospital-discharge offset for the hospital outcome clock, matching the full eICU selector. Results computed with @v1 are reproducible with EasyICU 0.1.5 (or earlier)
- `susp_inf@v1 → @v2`: inherits `death@v2` (opt-in antibiotic-continuity path only; input correction); own rule unchanged. Results computed with @v1 are reproducible with EasyICU 0.1.5 (or earlier)
- `sep3@2016 → @2016-v2`: inherits `death@v2` via `susp_inf` (opt-in antibiotic-continuity path only; input correction); own rule unchanged. Results computed with `sep3@2016` are reproducible with EasyICU 0.1.5 (or earlier)
- `sep3_sofa2@2025-sensitivity-v1 → @2025-sensitivity-v2`: inherits `death@v2` via `susp_inf` (opt-in antibiotic-continuity path only; input correction); own rule unchanged. Results computed with `sep3_sofa2@2025-sensitivity-v1` are reproducible with EasyICU 0.1.5 (or earlier)

- `egfr@v1 → @v2`: requires explicit F/Female or M/Male for the 2021 CKD-EPI creatinine equation, Inker et al. (2021), Table 2, DOI 10.1056/NEJMoa2102953. Results computed with @v1 are reproducible with EasyICU 0.1.5 (or earlier)

- `driving_pres_controlled@v1 → @v2`: MIMIC-IV pairs native plateau and preceding PEEP in a fresh controlled episode before hourly aggregation, breaks pressure carry at equal-time PEEP or PIP conflicts, and applies the shared 1 cmH₂O PIP tolerance. eICU and eICU Demo retain their controlled-sequence mapping because the verification found no controlled-sequence evidence. See S2941 D3 and [MIMIC-IV ventilator settings](https://github.com/MIT-LCP/mimic-code/blob/main/mimic-iv/concepts_postgres/measurement/ventilator_setting.sql). Results computed with @v1 are reproducible with EasyICU 0.1.5 (or earlier)

- `fluid_balance@v1 → @v2`: preserves eligible intake and other-output intervals when the mapped urine source was evaluated with no qualifying events, S2941 D4. Results computed with @v1 are reproducible with EasyICU 0.1.5 (or earlier)
- `fluid_balance_cumulative@v1 → @v2`: inherits `fluid_balance@v2` (input correction); own rule unchanged. Results computed with @v1 are reproducible with EasyICU 0.1.5 (or earlier)

## 0.1.4 — 2026-11-21 — pre-release

A patch on 0.1.3; nothing else changed.

- A model-request slot is reclaimed on its own after the app was quit or restarted
  during a request (also normally), crashed or lost power, once the earlier worker has
  verifiably ended and the request's timeout has passed. Before, every later request was
  refused until `~/.easyicu/metadata-provider-slots.sqlite3` was moved aside.
- The capacity stop says how to continue when the slot cannot be proven free.
- The 0.1.3 known issues still apply.

## 0.1.3 — 2026-11-20 — pre-release

The full list of changes since 0.1.0 is in the v0.1.3 release notes. Recorded here:

- Known limit: in 0.1.3, "Extend to a full article" on a first result adds paper-level
  analyses only; it writes no manuscript, PDF or references. For a paper, ask for one in
  your question. A paper needs the container runtime (Docker with the EasyICU runner
  image); without Docker, 0.1.3 gives first-round tables and figures only, and a requested
  paper stops with a card that names Docker and the runner image. The addition's result card now says this instead of describing a
  manuscript draft that was never written.
- Known limit: a simple descriptive question may be planned as a full study and stop
  because a manuscript figure needs at least two data-backed panels; ask it as one direct
  numerical question about the selected data, which EasyICU answers with a quick-answer
  card (planned for 0.1.5). Right after a page load, "Use this data" may fail with an
  "Authority changed" banner; click "Rebind current state", then choose "Use this data" again.

- On the official demo's raw data with a first-ICU-stay cohort, the next run after you
  confirm the demo source again no longer stops at once because "the first-stay
  restriction cannot be verified" (B14). The run's own working copy of the study now
  asks the registered official export through the study it was launched from.
- When a run adds its launch timing and re-signs the confirmed demo choice, the data
  the run prepares now carries the re-signed choice. Before, it kept the earlier one,
  so the run's source checks could refuse a valid study.
- When a study planned from the database dictionary uses a reviewed candidate whose
  exposure is summarized per stay (for example its maximum), preparing the data no
  longer stops because that summarized exposure "is not in the catalog" (B15). The
  summarized column is a coordinate the study carries; its base concept is still
  checked against the catalog.
- On the official demo's raw data, starting a run no longer undoes a demo choice you
  just confirmed (B16). The default for repeated ICU stays is no longer written into a
  study whose signed choice it would void, so the run does not ask you to confirm the
  demo source again.
- Behavior change since 0.1.2: the BibTeX file (`manuscript_scaffold.bib`) is a plan
  deliverable ("references"). A run writes it when the plan's confirmed deliverables
  include references, for example when the question asks for a bibliography. Otherwise
  the LaTeX manuscript keeps an inline bibliography and no separate `.bib` is written.
  This came in with 8165c4913 ("Honor reviewed article deliverables and explain tier
  omissions"); a `.bib` by default when the manuscript has citations is planned for
  0.1.5.
- A plan no longer stops with no way forward when a study's cohort note (for example
  "first-stay handling remains for the formal plan") was read as a first-stay rule of
  the other scope than the study's setting (B17). When the words do not themselves name
  that scope (a note, or a plain "first ICU stay"), the plan goes back to the Planner,
  which omits the note or follows the study's own scope. Words that do name the other
  scope ("first ICU stay per hospitalization") are never retyped: the plan card states
  the conflict and points to "Request changes".
- A population condition counts as stated by the study only when its words are in the
  research question. Wording found only in the study's cohort notes (which can hold
  the assistant's own remarks) is shown as a system proposal, never as the study's
  own words.
- A plan review card that no automatic revision can resolve (review findings only an
  owner can close, or an automatic revision that has stopped) no longer shows no
  buttons at all. It says why in one sentence and offers "Request changes (back to
  the conversation)".
- On a raw database source with no extracted analysis package, a candidate plan no
  longer offers "Confirm plan and prepare data" (B18). Preparing from raw files read no
  data, so the run only planned again on metadata and the same card came back. The card
  now says the study's data must be extracted first and offers to ask for that
  extraction in the conversation; a direct submission of that preparation is refused
  with `research_pipeline_prepare_requires_extracted_package`.
  A data preparation that ends asking for preparation again (it ran on metadata only and
  built no cohort) never counts as done: the card states that the last preparation read
  no data, and offers extraction or, when the source now has a package, preparing again
  from it. B18 does not come from the B15 candidate change; it is the budget a raw
  source resolves to.
- A data preparation that stopped before it wrote a run (for example a brief model-service
  sign-in failure) no longer leaves the same "Confirm plan and prepare data" card with no
  failure line. The card says the last preparation did not finish, gives the reason, and
  offers "Prepare data again" (or extraction on a source with no package). A preparation
  that wrote a run keeps that run's own failure message.
- A first-stay cohort setting is never applied silently (S1639). When the study keeps
  each patient's first ICU stay (or the first stay within each hospitalization) and the
  plan's population conditions do not list it, the plan card names it as "Keep each
  patient's first ICU stay only · Study setting (system default)" with "Change in the
  conversation". The plan review now reads the same scope: on a metadata-only plan
  (for example the raw official demo) it no longer asks to retain all ICU stays while
  the extraction keeps one stay per patient.
- On a study planned from the official Demo's raw data, asking in the conversation for
  this study's extraction now starts it (B19). The card's drafted request confirms the
  extraction for the study's current cohort, so sending it grants the extraction; the
  study's extraction uses the Demo's full module scope when the study names no modules;
  preparing the same Demo again is redirected to the study's extraction instead of
  re-registering the generic Demo export; and a generic Demo export is never described
  as the study's own data package. When you send that request on the raw-data plan
  card, EasyICU starts the study's extraction itself, once, before the assistant
  replies, and the assistant reports the result. A request that does not confirm the
  extraction, or one sent in any other state, is left to the assistant as before.
- Extracting a MIMIC-IV or MIMIC-III study that keeps each patient's first ICU stay no
  longer fails with "criterion 'first_icu_stay' is unavailable" (B20). Extraction now
  selects the first ICU stay within the database's record (icustays ordered by intime
  within each patient, MIMIC has no outside or earlier stay history), the same host rule
  planning and the run apply, and the export's cohort report names that rule with
  aggregate counts. A tied or missing admission time, or a missing stay table, still
  stops the extraction with a typed reason. On MIMIC the plan card's first-stay row
  names the same scope.

- Preparing the data of a reviewed plan no longer fails with
  "caller_bound_population_mode_conflict" when the study's own extraction already kept
  only adults and the plan read age within the first hours of the ICU stay (B22). Age is
  one value per stay, so the extraction's age step proves the criterion and the prepared
  plan keeps every input row.
- Switching the model connection in setup (for example from a saved API connection to
  the ChatGPT account) while a conversation is open now starts a conversation on the
  chosen connection. Before, the open conversation stayed on the connection it was
  created with, so the next messages went to the model and account you had just left.
  The earlier conversation stays in the project.
- When the model, asked how the study groups its exposure, names something that is not
  a measured value (for example the grouping's own id) as the grouping's concept, the
  plan no longer stops at once telling you to change the grouping in your question
  (B24). The model is asked once more with the reason and the values the data hold. If
  it names no known value again, planning stops as a planning error, says it is not a
  problem with your question, and points to "Generate a fresh plan". A concept the data
  lack but Data Extraction defines still reports the extraction it needs. The message
  for a grouping that cannot be formed on the data no longer assumes the question is at
  fault.
- A plan no longer silently studies every input row when the question names a narrower
  population (for example "septic patients") and the plan neither reads nor selects on
  it. Such a plan is not approvable: it goes back to the model to state the population
  as a condition, and a condition that cannot be applied is shown on the plan card as
  not applied.
- When the question both groups stays by a measured value and names that value in its
  wording (for example "maximum lactate on the first ICU day above 2 mmol/L"), the plan
  no longer also turns the same words into an inclusion condition that cannot be
  applied and asks you to accept it as a limitation (B25). The model is asked again; if
  it repeats the error, planning stops as a planning error that points to "Generate a
  fresh plan".
- "Extend to a full article" on a first-result card now prepares this study's article
  extension for review, the same as the matching follow-up suggestion (B26). Before, it
  only drafted a request into the conversation that started nothing, and the reply said
  no article run had begun. The button appears only when the study's result can take an
  article extension.
- When EasyICU was restarted between preparing a study's data and approving its plan,
  the approved analysis no longer stops at its first modelled step because "the
  landmark spline authority has not sealed its Planner-selected adjustment roster"
  (B27). The restored review now seals the plan's adjustment variables again before the
  analysis runs, as an uninterrupted run does.
- On a first-result card, a deliverable held back for an article no longer says it
  "requires a separate article run", which nothing on the card could start. It says that
  "Extend to a full article" appears on the card when the study's design supports it, and
  that landmark and other current-case designs cannot yet be extended to an article in the
  desktop app (planned for 0.1.5).
- A question that restricts its patients to a condition EasyICU records (for example
  「在脓毒症 ICU 患者中…」, "among patients with sepsis", "septic patients", AKI or
  mechanical ventilation) now names that population to the plan. The plan's requirement
  list must account for it, and a plan that neither reads nor selects on it goes back to
  the model to state the population as a condition. Before, the condition was not read
  as something the plan must answer, so the plan could study every input row without
  saying so.
- When the plan review asks which of the question's exposures to analyse and you choose
  one arrangement (for example "Analyse only the primary exposure"), the revised plan no
  longer comes back with the same question (B29). EasyICU records your choice for those
  exposures, carries it into the revised plan and its later revisions, and judges the plan
  on it: it is covered once the plan analyses the exposures you chose. A plan that names
  other exposures is asked again.
- "Generate candidate plan" on a landmark association study whose exposure the researcher
  verified in the conversation no longer starts nothing with
  "study_concept_selection_authority_server_owned" (B30). The launch staged the host's
  24-hour landmark together with the researcher's verified exposure receipt it had just
  read, and then refused that unchanged receipt. An unchanged receipt is now accepted
  on that path as it is everywhere else; a receipt a client creates or changes is still
  refused.
- When the question states how its exposure is summarized (for example 「暴露只取入科时的首次
  乳酸，不使用 24 小时峰值」 or "the first lactate at ICU admission"), the study can no
  longer store a different summary such as the 24-hour maximum (B31). Such a write is
  refused with both readings, so the assistant must correct it instead of only saying it
  did; a summary that a new question supersedes is dropped, and the question's own words
  decide. A population condition (「Sepsis-3 脓毒症成人 ICU 患者中」) is no longer read as the
  study's exposure.
- A question that restricts its patients to a population EasyICU has no condition for
  (for example 「在心衰患者中」, "among patients with heart failure", 「ARDS 患者的」,
  "trauma patients") is no longer silent when the plan does not list it: the plan card
  says 「问题限定了人群“心衰”，方案未包含对应的人群条件，请确认」 and offers to add it in the
  conversation. Sepsis, AKI and mechanical ventilation are the conditions EasyICU selects
  on itself.
- A study bound directly to the official demo's raw folder (for example through 「从它的原数据
  重定义新队列 → 继续使用已转换数据」) no longer reaches a card whose only action cannot
  start (B32). With no earlier choice for that study, the card now offers the first data
  source choice from the current verified export of that same official folder, with the
  same checks as before; nothing is signed until you click 确认数据源并继续. A folder
  whose export or raw receipts do not verify, or a folder that is not the official one,
  is still refused with no offer.
- A question that restricts its patients to sepsis, AKI or mechanical ventilation (for
  example 「在脓毒症 ICU 患者中」) can now be planned on a prepared export (B33). Before,
  a study whose saved cohort stated no criterion made every plan take all input rows,
  which left the plan no way to select on the condition, so every plan went back
  unanswered. The plan now states the condition itself. A plan that selects on such a
  condition nowhere (for example on an export without its column) is named on the
  plan card, and a recorded decision to take every patient that contradicts the
  question is shown on the card with both statements, for you to resolve.
- "Extend to a full article" appears again on a finished baseline association study
  (B34). Recording a finished run as the source for additions read its research context
  with an older format and failed on every executed run, so no result could be extended,
  and the failure was dropped silently. It now reads every context version. If the
  source still cannot be recorded, the result card says why, the run's recovery record
  is kept, and the source is recorded again the next time the result opens. The
  multi-database review and the candidate population check read run contexts the same way.
- A population restriction you accepted as not applied (for example 「成人 ICU 患者」 that
  the plan could not apply as written) is no longer lost when the analysis runs. The run
  no longer binds the executed plan to every input row, so the plan states the
  restriction again: applied when the prepared data can apply it, otherwise shown as not
  applied. If the new plan neither applies nor lists it, EasyICU adds the accepted wording
  to the plan's not-applied criteria, so the approval card, report and paper state it.
  A plan card also names an adult population that the plan neither applies nor
  lists, unless the study's saved cohort already bounds age.
- 扩展成完整论文 (and a subgroup addition) works for results whose run recorded a typed
  research context; it was refused with 「这次结果还不能追加分析」. The multi-database and
  replication readers read those contexts the same way, and a refused addition now logs
  its cause.
- A study restricted to a recorded condition (for example sepsis) no longer stops at
  确认方案并准备数据 when the plan names the condition by the export's columns for it
  (maximum, count, measured flag, first time): each now reads as the condition itself.
  If the executed plan's population still differs from the approved plan, the stop says
  so in one line and offers 修改人群.
- A question that restricts its patients to sepsis, AKI or mechanical ventilation no
  longer yields a plan that studies every patient when the model leaves the condition
  out (about one plan in five). The plan goes back to the model with the reason; if it
  still leaves the condition out, the system states it from the question: the recorded
  condition present in ICU hours 0–24 (Sepsis-3 by its SOFA-1 definition when recorded),
  unknown values excluded. The plan card says 「人群条件由系统按题面补入」 with the
  condition and window, and 修改人群 changes it; approving the plan is the consent.
- When a plan does not answer something the question asks, the plan card offers
  "Generate fresh plan" beside "Request changes" again. Before, when an edit was offered,
  the only enabled action was "Request changes", which could save the population as a
  label only.
- A question that compares a recorded condition with its absence (for example ventilated
  patients against 「未通气的患者」, or septic against non-septic patients) reads the
  condition as the exposure again. Since the population reading of B31 it was taken as a
  restriction of the population, so the exposure lost the condition; the new population
  guard would then have kept only the patients with the condition.
- A plan that only names a recorded condition from the question (for example 「脓毒症」
  written as a criterion no variable expresses) no longer counts as selecting on it: it
  goes back to the model, and if the condition is still not applied the system states it
  in that criterion's place. Before, such a plan studied every patient and its card asked
  you to accept the omission.
- 确认方案并准备数据 no longer stops with "needs a sandbox" at the cohort step when the
  plan selects on a condition column the run prepared (for example the Sepsis-3 flag).
  The check before review now reads the cohort with the run's own concept list, as the
  analysis does.
- A plan no longer quotes the conversation's note about the study (the cohort review) as
  your population: only the question and your own wording state it. Before, a note that
  left first-stay handling to the plan became a "first ICU stay per hospitalization"
  restriction the data could not verify, and every later plan stopped at prepare. Such a
  restriction, when no wording of yours states it and the data cannot verify it, is now
  taken off before the next plan and the plan card says so. Asking in 提出修改 to remove a
  first-stay restriction now removes it.
- The analysis runner image uses duckdb 1.5.6, the version the release tests ran under
  (both runner locks are pinned to it).

## 0.1.0 — 2026-11-11 — first public pre-release

### Highlights

- Standardized concept extraction across the supported public ICU databases
  (MIMIC-IV, MIMIC-III, eICU-CRD, AmsterdamUMCdb, HiRID, SICdb), plus mapping-only
  support for four community sources (NWICU, Zhejiang eICU, Jinhua, Zigong).
- Local web app and desktop packages with a guided Copilot conversation for
  study setup, plan review and governed execution.
- Evidence-bound research agent (Plan, Build, Analyze, Gate) that drafts a
  manuscript only after the evidence gate passes, with number tracing,
  a scientific-review list and downloadable study replay.
- Analysis methods including cross-database external validation, REML pooling,
  g-methods, mixed models and GEE, and multiple imputation pooled by Rubin's rules.
- Model request records, a no-data problem report, and counts of 1 to 10
  withheld from what is sent to the writing model.

The full list of user-visible changes is in
`src/easyicu/data/release_notes.json`.

### Hardware

Default extraction, 4 workers, minimum 4 CPU cores.

- MIMIC-IV-scale databases: 16 GB RAM recommended, about 66–70 minutes on
  4 cores. Under a 14 GB cap the peak was 12.45 GiB and the run took 65.6
  minutes, completing after one automatic halve-on-out-of-memory retry.
- eICU needs a high-memory server: about 88 GiB peak with 4 workers and no
  cap; under a 32 GB cap it completes with 3 automatic retries.
- Peak memory with 4 workers and no cap: MIMIC-IV 19.4, AUMC 17.4, HiRID 17.6,
  eICU 87.7, SICdb 7.4, MIMIC-III 14.5 GiB.

See [docs/local_run_guide.md](docs/local_run_guide.md).

### Known limits

- Fitting extraction within 14 GB without retries is planned for 0.1.1.
- Manuscript number binding is heuristic. It may reject ambiguous but correct
  sentences, and it does not catch values swapped within multi-group list
  sentences.
- Small-cell suppression applies to what is sent to the model. The manuscript
  keeps exact counts behind the publication sign-off; automatic suppression of
  published text is planned for 0.1.1.
- Python 3.11 and 3.12 are tested; 3.13 is not yet.

### Repository history

The repository history was rewritten to remove files that should not have been
published. Earlier 0.1.x pre-releases were withdrawn; this release replaces them.

### Earlier note

- Formal receipts now bind an optional dictionary overlay; main runs are unchanged.
