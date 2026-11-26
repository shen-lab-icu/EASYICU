# Extraction changelog

Changes that move extracted values between versions, for anyone comparing an
export with an earlier one. Each entry names its commit; the audit item it
answers is in brackets.

## 2026-11-26 — sixteenth dictionary reseal: opt-in MIMIC-IV ventilation definition [S732, #742]

The sealed `vent_ind` definition now supports an explicit MIMIC-IV `vent_definition` option.
The default remains in use when an override is omitted. The AUDIT16 profiles and public-demo
acceptance ref bind the resealed dictionary. AUDIT15 refs remain registered for historical runs.

+38 B planner (M3 vent_ind description), charged to t1trim.

lead-r13 (0.1.0) is validated on SICdb 1.0.8, the default release, and
remains compatible with SICdb 1.0.6 (the release is detected from the schema).

## 2026-11-18 — fifteenth dictionary reseal: opt-in FiO₂ settings and C565 renal history [S732, #742]

**What changed.** Under the user's consent ("同意 reseal 15") `tools/reseal_concept_dict.py` moved
`concept-dict.LOCK.json` and the current research profiles to AUDIT15; AUDIT14 stays registered as history.
The sealed dictionary (423 concepts, was 417) adds six concepts. The 417 existing entries, including `fio2`, are
byte-identical. Both new modules are opt-in, so the default extraction and every existing module are unchanged.

- `fio2_set` (module `vent_settings`) is the hourly ventilator FiO₂ *setting* in percent. It takes one pooled
  median of all in-range (21–100 %) records per stay and ICU hour; fractions ≤ 1 are scaled by 100, and measured
  FiO₂ items (AUMC 12279) are excluded. Sources: MIIV 223835; AUMC 12282/12329/12369/6699; HiRID 2010;
  SICdb 2283; eICU respiratory charting `FiO2`/`respFlowSettings`; MIMIC-III CareVue 190/7570, through the CareVue
  view only.
- `esrd_dialysis`, `kidney_tx`, `ph_dialysis`, `ph_kidney_tx` and `renal_excl` (module `c565_renal_history`) are
  per-stay prior-history exclusion flags from the frozen C565 V2 code lists:
  - MIIV uses ICD-9/10 by version, from all admissions through the index admission.
  - eICU uses diagnosis codes and past history across the sibling unit stays of one hospitalization.
  - MIMIC-III CareVue uses ICD-9 within the view's admissions (an extension beyond frozen C565). Each row carries
    `prior_window = view_admissions_only` and the note "prior_window CareVue-era not guaranteed".
  - AUMC and HiRID are typed absent (`no_icd_diagnosis_source`). SICdb is typed absent ("no prior-history
    diagnosis source"). MIMIC-III outside the CareVue view is refused (`carevue_view_required`).
- A native export now publishes these typed absence reasons in `unavailable_modules` /
  `unavailable_concepts`, instead of the generic `producer_returned_no_physical_output`.

## 2026-11-17 — fourteenth dictionary reseal [S732]

**What changed.** Under the user's consent ("同意，全部封存") `tools/reseal_concept_dict.py` moved
`concept-dict.LOCK.json` and the current research profiles to AUDIT14 (SICdb overlay v16); AUDIT13 stays
registered as history. The sealed dictionary (417 concepts, was 408) now carries the four "reseal 14" entries
below: the MIMIC-IV pre-ICU creatinine baseline, `sofa_resp` without P/F or ventilation, MIMIC microbiology
attribution and the active-time hourly dose rates with their hidden `_max` companions (S732TW), plus the
declared Sepsis-3 definition options (defaults unchanged). Against R ricu 0.6.3 gold the MIMIC-IV SOFA total is
unchanged; the dose-rate change moves vasopressor-rate agreement as recorded in DEV-RICUC-10 of
[ricu deviations](ricu_deviations.md).

## Unreleased (reseal 14) — MIMIC-IV pre-ICU creatinine reaches the KDIGO baseline [S732, mimic-code parity B1]

**What changed.** MIMIC-IV only. Laboratory rows without an admission ID that
lie outside every ICU window but at most 168 h before the subject's next ICU
admission (`LAB_PRE_ICU_LOOKBACK_HOURS`, the largest declared concept
lookback) are attributed to that stay, with basis `subject_id_pre_icu_lookback`
and the audit count `pre_icu_lookback_null_hadm_rows`. A row inside another
admission's interval still never moves. The concept episode clip keeps these
rows only for a declared lookback: `kdigo_creatinine_input` (168 h) now sees ED
and outpatient creatinine; generic `crea` and every 24 h concept do not move.
On the 26,220 ventilated thesis stays (21f703c48 basis) 16.1 % gain pre-ICU
creatinine rows, the baseline changes in 7.2 %, the maximum KDIGO stage in
0.23 % (all upward) and `kdigo48` in 0.08 % (all 0→1). MIMIC-III still drops
such rows (declared in [aki-source-contract.md](aki-source-contract.md)).

## Unreleased (reseal 14) — `sofa_resp` scores no hour without a P/F ratio or ventilation [S732, B1]

**What changed.** An hour whose P/F ratio is missing or non-numeric no longer
publishes a respiratory score of 0. MIMIC-IV/eICU demos: −664 / −9,678 zero
rows, no score value changes; SOFA total loses edge cells only (maxima
unchanged).

## Unreleased (reseal 14) — MIMIC microbiology keeps chartdate-only and just-after-discharge specimens [S732, R1]

**What changed.** Multi-stay admissions roll specimens on `charttime`, falling
back to `chartdate`; a specimen just after one stay's discharge stays with that
stay when its +24 h allowance covers it and the next stay's −24 h window does
not. MIMIC-III demo `samp` +5 / −0 rows.

## Unreleased (reseal 14) — declared active-time hourly dose rates [S732TW]

Thirteen infusion dose-rate concepts now share one hourly estimator across
sources: sum concurrent infusions, integrate their active dose, and divide by
the union of active time in the hour. This replaces CareVue's charted median,
eICU's maximum-active pooling, and unweighted interval pooling elsewhere.
HiRID retains preceding-interval amount attribution, converting to an exact
interval rate before integration. Terminal positive CareVue/eICU settings
retain one hour of active rate from their exact charttime, matching ricu
0.6.3's overhang. A gap greater than five hours ends an episode with the same
one-hour tail. Existing episode/stay end rules truncate it; zero, stop and
invalid settings add no time. Singleton duration remains NULL, and all duration
and `*60` definitions remain unchanged. The S732TW follow-up restores this
overhang after its initial implementation incorrectly removed terminal cells.

SICdb propofol replaces the opaque 3057 hourly summary with verified continuous
medication 1499/1549 rate intervals, excluding single-dose rows. This necessary
source/weight change uses the existing SIC case-weight kg-rate owner.

Correction: SICdb `propofol_rate` retains the `data_float_h` DataID 3057 hourly summary; 1499/1549 are not used.

Nine hidden maximum companions preserve the worst active doses separately.
SOFA-1/2 cardiovascular use the four standard maxima with their existing
`*60` duration gates. Hourly `norepi_equiv` inherits the component means;
its factors, including dopamine, are untouched. Insulin remains a mixed
administered-dose concept. See the complete inventory and boundary rules in
[the duration/rate contract](vasopressor_duration_contract.md#hourly-dose-rate-summary-s732tw)
and DEV-RICUC-07 through DEV-RICUC-10 in [ricu deviations](ricu_deviations.md).
No default export module is added. The changed dictionary is intentionally
not resealed; reseal 14 belongs to the engineering session.

## 2026-11-16 — MIMIC-III demo reads CareVue ETT verbal item 723 [S732, ricu demo parity]

**What changed.** MIMIC-III demo only; full MIMIC-III does not move. The demo's
value-to-itemid mapping listed only MetaVision 223900, so CareVue verbal
"1.0 ET/Trach" / "No Response-ETT" rows (itemid 723) never reached `ett_gcs`.
The demo now reads the full MIMIC-III mapping. `gcs`, `sofa_cns` and `sofa`
follow on the demo: the ricu demo parity traced all 1,057 differing GCS cells to
this (EasyICU median 14, p05 3 versus ricu 15, 9 before the fix).

## 2026-11-16 — thirteenth dictionary reseal [S732]

**What changed.** Default values do not move. Under the user's consent ("同意重新封存，并继续 TB2")
`tools/reseal_concept_dict.py` moved `concept-dict.LOCK.json` and the current research profiles to AUDIT13
(SICdb overlay v15); AUDIT12 stays registered as history. The sealed dictionary (408 concepts, was 317) now
includes the entries below that waited for this reseal: S907 urine sodium/creatinine for AUMCdb and SICdb with
FENa/FEUrea, thesis batch 1 (S732, TB1), and the opt-in one-minute modules `subhour_signals` (S853),
`vent_native` (S2RECR) and `haemo_native` (S2HN, with the arterial-line/cuff `sbp_*`/`dbp_*` channels), plus
the `fluid_events` module and minute-grid AUMC/MIIV interval rates (S732FE). Opt-in modules have one owner,
`concept.catalog.OPT_IN_MODULE_CONCEPTS`; without sealed columns the Planner's concept menu lists what a
default export carries and leaves out concepts that only an opt-in module exports (an export that carries
them still lists them).

## Unreleased — native fluid administrations and scoped interval rates [S732FE]

Explicit minute loads now expand AUMC `aumc_rate_kg` and MetaVision
`mimic_rate_mv` intervals on the scoped rate grid. Non-hour starts, changes
and half-open stops retain their minute positions in `haemo_native`.
Without the minute opt-in the same callbacks retain their hourly output.

`extract_database(..., modules=["outcome", "fluid_events"], native_export_v2=True)`
adds a native event table for AUMC, MIMIC-IV and SICdb. This module is outside
the default order and scalar concept catalog. Its typed columns are `stay_id`,
`event_index` (a stable per-stay record ordinal), `start`, `end` (ICU-relative
hours floored to minutes after origin subtraction), `volume_ml`, `fluid_class`,
`mode`, and `mode_evidence`. The primary key is `(stay_id, event_index)`;
identical administrations at the same minute remain separate rows through
batching and native-v2 publication. The manifest binds the event row grain,
both time coordinates, property metadata and a source/mode receipt.

The typed fluid-source accessor reuses the exact `fluid_io` source objects,
including their item membership and declared exclusions. No second item list
or new dictionary concepts are added. AUMC also excludes coded Flush/not-IV
rows. Amounts use AUMC `fluidin` mL, unit-gated MIMIC-IV `amount`, and SICdb
`Amount` in the selected references' verified mL units. Positive finite amounts
and usable source clocks are required. Enteral feeding is never selected;
parenteral feeding is included only through its existing `fluid_io` sources.

Mode uses a closed coded vocabulary. MIMIC-IV `Continuous IV`/`Continuous Med`
are continuous; `Bolus`/`Drug Push` are bolus. AUMC `iscontinuous=1` establishes
continuous mode; zero does not establish a bolus and remains unknown. SICdb
`IsSingleDose=0/1` establishes continuous/bolus mode; its artificial single-dose
end is replaced by the start. Timed MIMIC-IV boluses retain their recorded end.
Missing or unrecognized mode evidence stays unknown, without duration-based
inference or copying an unrecognized source label into the output.

HiRID publishes a typed empty event table with a `NOT_AVAILABLE` receipt:
fluid counters cannot establish native administration records. SICdb FFP
events remain unavailable because `fluid_io` has no validated FFP source.
All default module membership, dictionary counts and default exports are
unchanged. Validation uses synthetic sources; real-data checks are aggregate
source scans only, with the MIMIC-IV allowed-stay join.

## Unreleased — thesis batch 1 opt-in measures and reviewed source extensions [S732]

Implementation completion: `6a1f24af5`.

Batch 1 adds explicit opt-in `fluid_io`, `sedation_analgesia`,
`diuretic_nephrotoxin`, `vis_inputs`, `vent_mechanics`, `haemo_advanced`,
`rrt_detail`, `gas_specimen`, `inflam_detail`, `cardiac_markers` and
`renal_detail` measures. Default catalog groups, module order and physical
column contracts stay fixed. The `gas_specimen` module currently exports
site-specific numeric gases only; the specimen-category concept is deferred.

The accepted default source extensions are `(alb, aumc)`, `(bnp, miiv)`,
`(co, aumc)`, `(inr_pt, aumc)`, `(inr_pt, sic)`, `(pct, aumc)`,
`(urine_crea, aumc)`, `(urine_crea, hirid)`, `(urine_na, aumc)`,
`(urine_na, hirid)`, `(urine_na, sic)`, `(urine_osm, aumc)`,
`(urine_osm, eicu)`, `(urine_osm, sic)`, `(urine_urea, aumc)`,
`(urine_urea, hirid)` and `(urine_urea, sic)`. Urine concentrations retain
S907's time pairing and look-back rules; FENa/FEUrea availability can increase
where the accepted inputs become available. Physical-data parity has not
been tested in this synthetic-only implementation.

CAM-ICU, Ramsay, SAS, CRRT modality, prescribed dilution mode and ECMO type use
opt-in strict maps: an unrecognized label becomes missing. Existing map users
retain their behavior. Weight-normalized rate declarations follow the
working table defaults without changing rate dispatch.

Fluid components are delivered volumes, never automatic additions to a fluid
balance or to total input. AUMC gates the converted logical non-additive flag
and exact IV categories; MIMIC-IV allocates mL interval amounts and excludes
rejected statuses and non-ICU locations; SIC retains documented single doses
and conserves continuous amounts; HiRID uses counter increments; eICU uses
only the accepted exact cellpaths. Missing evidence stays missing.

Assay-specific markers, absolute counts, urine concentrations, charted/set
CRRT flows and abdominal-circumference proxies remain distinct. No arterial
PiCCO additions to MAP/SBP/DBP, ambiguous specimen-panel timing, flagged SIC
rate states, mixed-unit SIC ECMO flow, unvalidated medication orders or broad
fluid aliases were admitted. Sparse or unavailable source coverage is not
filled or extrapolated. The community registry records the new dictionary
keys without adding community evidence. The v4 scorer binds the final source
tree; the existing dictionary lock/seal is intentionally unchanged pending
a separately authorized release.

## Unreleased (0.1.1, pending the user's dictionary reseal) — urine sodium and creatinine for AUMCdb and SICdb, FENa and FEUrea [S907]

**What changed.** `renal_urine_chem` gains values; no other module moves.

- `urine_na` adds AUMCdb `numericitems` 7848 and 10269 (urine sodium,
  mmol/l, unit gated per row).
- `urine_crea` adds AUMCdb 10279 (mmol/l, converted at 113.12 g/mol: 1 mmol/L
  = 11.312 mg/dL) and SICdb laboratory 370 (spot urine, mg/dl, unchanged).
  SICdb's reference LOINC for 370 names a 24-hour excretion rate. The spot-urine
  name, the mg/dl unit and the value distribution contradict it, so they decide.
- New derived concepts `fena` and `feurea` (owner
  `concept/fractional_excretion.py`) compute 100 · (U_x · P_cr) / (P_x · U_cr):
  - The urine solute and urine creatinine come from the same hour.
  - Plasma `na`/`bun` and `crea` are the latest values in the same or an
    earlier hour, at most 24 h old.
  - Nothing is imputed.
  - Bounds are 0–100 %, inclusive.
- In SICdb the module now publishes timed urine-creatinine rows plus the
  untimed id-level `sic_precondition_renal_dysfunction` rows. The two grains are
  loaded separately because one merge axis cannot hold both.
- AUMCdb rows publish their hourly time as `charttime`.

`concept-dict.json` changed, so this needs the user's reseal before it can land.

## 2026-11-12 — twelfth dictionary reseal for the v0.1.0 re-release [S732]

**What changed.** Values do not move. The dictionary bytes that earlier commits
changed while "pending the user's reseal" (exact SI factors `c747d1900`, SICdb
1.0.8 RASS and O2 flow `ec2f10a6f`, the S740 `weight_admit_strict*` concepts)
are now the sealed identity: `concept-dict.LOCK.json` records concept-dict
`cba28bf1…` (317 concepts) and data-sources `534288ee…`, and the AUDIT12
research profiles (SICdb overlay v14) pin them. The AUDIT11 generation stays
registered as history. Before this, every research launch on 0.1.0 was refused
with `research_pipeline_profile_dictionary_mismatch`.

## 2026-11-06 — sharing one resolver across threads needs `copy_context` [lead-r13, B-STAY-SCOPE `0feee4fed`, B18-REENTRY-DEADLOCK `723edab14`, resolver pool `3802ddf70`, delta27s, delta35t, delta38t]

**What changed.** Values do not move. A `ConceptResolver` runs one top-level
`load_concepts` call at a time. A call from another context while one is
running is refused at once with `ResolverBusyError` (`resolver_busy`, a typed
value failure) instead of waiting, so a plain thread-pool worker that
re-enters a running call can no longer deadlock it. Work that re-enters the
running call joins it when run with `contextvars.copy_context().run` (the
built-in concept workers already do this). Concurrent callers use one
resolver each.

`easyicu.load_concepts` shares one cached loader per database across threads,
so each call checks out one resolver from that loader's bounded pool and
returns it on exit; overlapping requests on one database both load. With all
N resolvers out, a further call waits on the pool until one returns. N
defaults to 4 (`EASYICU_RESOLVER_POOL_SIZE`) and is recorded in the export's
`runtime_provenance.resolver_pool_size`. Each pooled resolver keeps its own
bounded caches, so the pool can hold up to N times the per-resolver cache cap.
Chunked loads keep their per-chunk resolvers and never use a pool member.

A call's lifetime covers the workers that joined it (`copy_context`): the
call returns, and its resolver's guard and pool lease are released, only
after every joined worker has left. A copied context that outlives its call
and tries to load through it is refused with `ResolverCallClosed`. A pool wait
is bounded by `EASYICU_RESOLVER_POOL_WAIT_SECONDS` (default 600, recorded as
`runtime_provenance.resolver_pool_wait_seconds`) and then raises
`ResolverPoolExhausted`. An interrupt right after a lease or a guard is taken
leaves neither held. A call waits for its joined workers at most that same
wait, then raises `ResolverJoinTimeout`; the resolver stays in use, and its
depth, unit and caches untouched, until the last worker leaves and finishes
the call. An interrupted release of a call's pooled resolvers is resumed by
the pool. The pool size and wait are frozen per process at first use and
handed to every extraction worker, which adopts them, so
`runtime_provenance` names the values every worker used; a forked worker gets
a fresh configuration lock. `keep_cache` only marks the loader's own resolver; under
concurrent calls a context may be lent another pooled resolver between two
calls and then misses those cached tables (values are unchanged). The cache
cap bounds cached data, not process memory.
## 2026-11-07 — one physical derived-source anchor and complete source-root closure [B64-SOURCE-ROOT]

Readers and publication gates resolve bucket provenance at the physical bucket
installation, honoring absolute, relative and linked `source_root` bindings.
The start gate visits the actual source root and its conversion manifest,
refusing PENDING/REFUSED roots and input-contained configuration before opening
their metadata. Bucket source-set, stat and inventory checks remain strict.
Clinical values and row selection are unchanged.

## 2026-11-07 — restore strict MIMIC-III CSV dispatch [lead-r13, B-D56-STRICT-CSV]

- Correct an **unreleased regression** introduced by `7f72fd643`: the shared owner selected `CHARTEVENTS.csv` but bypassed its strict parser. The owner still determines CSV eligibility; a selected MIMIC-III chartevents CSV with an item selector now uses the strict reader, preserving item filtering, declared-schema validation of unselected columns, and numeric-looking VALUE as text.

## 2026-11-07 — resolve bucket lineage at its physical install [lead-r13, B57-CV-LINEAGE-ANCHOR]

- A bucket linked into a bucket-only CareVue farm now resolves its default `derived_from` paths beside the physical bucket installation. The farm needs no flat chartevents entry. Source-set and size/mtime checks, physical inode pairing, and bucket inventory validation remain in force; missing physical sources and missing parts still refuse.

## 2026-11-07 — special-reader Parquet inventory agreement [lead-r13, NB-D56-HELPER-PARQUET-GLOB]

- eICU I/O reads the resolver's validated files, and MIMIC directory schema inspection uses the selected backend's resolved files. Auxiliary flat/directory enumerators recognize `.pq` and mixed-case Parquet suffixes as the owner does. Consumption still checks file identity. Reusing the owner decision across an entire cold read remains deferred.
- MIMIC optional quality columns are retained before backend dispatch; the validated file tuple is forwarded through DuckDB/Arrow fallbacks so a fallback adapter cannot lose the table context needed to retain ERROR/ISERROR.

Deviations from ricu 0.6.3, and the rules this release aligned with ricu, are
listed in [ricu_deviations.md](ricu_deviations.md). Counts of 1–9 are written
as "<10". "Sample" means the 3,000-stay server sample of a database used for
the lead-r13 gates. "Formal `RUN_RECEIPT`" means the errata block of the
receipt that the post-seal extraction (internal receipt name "0.2.0") writes for each database. Counts
deferred to it are compared against `2786ea872` there.

## lead-r13 — entries pending merge

- `0da65e721` [B52E-LEGAL-ZIP, NB52E-PATH]: web exports now write README
  and definition files before sealing, recording their real SHA-256 and byte
  size for strict downloads; refusal coordinates omit absolute host paths.
  Pre-0.1.0 web exports without these digests retain the existing
  "integrity unrecorded · re-export to verify" refusal and must be re-exported;
  no compatibility path is provided. Extracted values are unchanged.
- [r13-sealtool8, delta58s B58-FARM-PASSTHROUGH; increment on `4a5c8acd3`]
  Bind existing pass-through and rebuilt farm buckets in one planned receipt set, recording their
  kind, source and verified contract. Recheck physical source paths, identities and recorded hashes
  through publication and standalone acceptance; refuse unplanned bucket links and changed contracts.
  Retain pass-through links during materialisation and create only the rebuilt links.
- [r13-sealtool7, delta57s B57-CV-LINEAGE-ANCHOR; increment on `70c247850`]
  Resolve comparator lineage at the verified physical bucket installation. Check every farm bucket's
  relative source paths, size, mtime and recorded SHA256 before freeze, after rename and at acceptance;
  refuse traversal or missing/changed sources. Preserve typed `SealError` diagnostics in CareVue
  origin queries. The EasyICU reader fix belongs to the d5fixB lane.
- [r13-sealtool6, supervisor ruling 2026-11-07; increment on `2835f702e`]
  Publish CareVue as `mimic_cv_bkt_s<sha9>` with bucket-only chartevents;
  retain `mimic_cv_bucket_s<sha9>` and the build2 suffix. Exclude flat
  chartevents paths and manifest table entries, record bucket-only provenance,
  and refuse flat entries or old `mimic_cv_dir_s<sha9>` collisions at publication
  and acceptance. Build CareVue from the explicitly pinned `mimic_cv_flat_r13`
  input even with a bucket-only reference farm, retaining retired conversion
  lineage as provenance only for that pinned plan. Seal and recheck aggregate
  `carevue_origin` evidence in external and farm receipts. Refuse missing,
  temporary, or unwritable launch roots without fallback; derive the extraction
  root from trusted `work_root` when no explicit launch root is supplied.
- TODO(r13bounds): out-of-bounds values. The `bounds_unit_suspect` refusal
  introduced by `0aa5a8185` is being withdrawn; the line follows when that
  branch merges.
- TODO(r13prov): runtime provenance (`easyicu_git_commit`, `git_dirty`,
  `git_diff_sha256`) and the build-time commit stamp.
- TODO(mpfixAKI): eICU AKI bundle with a zero-row `renal_urine_chem`, and the
  MIMIC chart batch event clock.
- TODO(d5fixB): bucket source-set and source-root checks
  (B-SOURCE-SET, B-ROOT).

## 2026-11-07 — retain provenance contexts and exclude run outputs [r13_slgate5, D61-PROVENANCE-CONTEXT, D61-OUTPUT-CLOSURE]

Publication checks parse hard-linked metadata once per inode but expand source
bindings at every bucket anchor through `resolve_derived_from_source`. Metadata
and bound-source files contribute their own identities and ancestor marker
checks without recursively hashing their parent directories. Configured and
data-linked installs retain their full scans, including sibling subroots.
Launcher and stream digests exclude their configured output trees (including
ledgers/parts) and active extraction logs; explicit inputs inside an output
tree are refused before reading. Normal output writes and unrelated files in
shared provenance directories no longer prevent resume; changed source
identities and PENDING/REFUSED installs still refuse it. Digest schema `/3`
refuses older identities. No clinical computation changes.
Regression spies check both JSON parses and metadata reads once per inode.

## 2026-11-07 — bind publication resume to files and provenance [r13_slgate4, D60-RESUME-FILE, D60-RELATIVE-OVERREACH, D60-PROVENANCE-NAME]

The closure digest now includes configured roots, every link edge and per-hop
target, every reached file's device/inode/size/mtime_ns, and provenance edges.
Launcher reuse and stream resume compare the complete digest, refusing old
directory-only identities or changed files/links with a typed error. File
identity uses stat/readlink only; tables are never opened by the gate.
`storage_layout.resolve_derived_from_source` owns provenance anchoring for
both readers and the gate, preserving this base's cwd-relative conversion
binding and install-relative bucket-file binding. There is no guessed second
location. Metadata reached by `derived_from.path` is parsed regardless of its
basename, with real-file identity deduplication; `derived_from.files` remains
path-only. Deliberate same-user tampering and the older low-level API backlog
remain outside this change.

## 2026-11-07 — primary seal publication gate at run start [r13_slgate]

Every configured data root must pass a full publication-closure walk before
cohort discovery, raw web cohort reads, datasource construction or stream
ledger acceptance. Base-loader path/schema discovery and reused API loaders
also gate their supplied or bound roots before reading. The walk follows
every symlink hop (including intermediate farms), all subroots and table
directories/files, and `derived_from` and `bucket_links` targets. It uses
directory metadata and provenance JSON only. Relative recorded paths use the
reader's cwd binding (`derived_from.files` retain their install-relative binding).
It never opens table contents or schemas. A dangling marker link counts.
Either marker raises `SealPublicationError` before the first data read. The
existing read-time checks remain as defense in depth, and the function-level
`formal=True` receipt APIs retain their signatures and acceptance rules.
Read-time ancestor checks also reach the true install above `icu/`, `hosp/`
or any deeper table directory, even for legacy installs without a manifest.
Bootstrap ID selection and schema detection gate their roots independently,
since callers can invoke them before constructing a loader. The reviewed
concept, special-score and KDIGO exception handlers preserve
`StorageIntegrityError` rather than translating it into an ordinary failure.

The start identity is the SHA-256 of canonical JSON containing configured roots,
sorted directory realpaths and their PENDING/REFUSED booleans, link/provenance
edges, and final file stat identities (extended by r13_slgate4). Every directory encountered,
including path ancestors, is treated as an install candidate so that install
boundaries are never inferred from naming conventions. Native manifest
`runtime_provenance.seal_publication_closure` records the digest and walk
counts. Each stream ledger records `seal_publication_closure_sha256` at its
original start. Resume reruns the gate before reading order/part files and
refuses a missing or different original digest with
`SealPublicationError(reason="bucket_install_unaccepted")`; it preserves the
ledger and parts rather than silently restarting with different inputs.
The full native-v2 launcher gates all sources before accepting completed
exports or dispatching workers, preserving source symlink spellings for that
walk. Its run manifest records the same closure facts in `runtime_provenance`;
launcher resume reruns the walk and rejects a missing or different start digest.

**Seal-flow invariant (B41-CACHE).** An accepted install is read-only and never
returns to PENDING. A REFUSED marker is written only on a NEW install before
acceptance. Installs are never modified in place. Thus mid-run marker changes,
including a late REFUSED after a cache was filled, are non-blocking review
items under this protocol. The CACHE regression documents this invariant and
the existing read-time defense; it does not introduce cache invalidation.
Healthy unmarked roots retain their existing reading behavior.
A formal run executes only staged copies of the sealed tool set
(`tools/formal/FORMAL_TOOLS.json`: the wrapper `bench7v3f.sh`, the boot
`formal_boot.py`, the drivers `v2_bench_local.py` and `inputs_bench_local.py`,
`memgate.py`, the receipt tool and its allowlist). The wrapper copies each by
content from the sealed commit into the run's read-only `.formal_tools`,
checks it against the manifest before anything runs, and runs every Python
step under the boot (`python -I -S -P`, the import path cut to stdlib first,
then the staged tools, the clone's src and the named site-packages; any
module from elsewhere is exit 97). The receipt refuses unless the staged set
equals the seal and is unchanged (`formal_tool_script_mismatch`,
`formal_tools_dir_unexpected`) and every step's import origins are clean
(`formal_import_origin_mismatch`); a refused receipt makes the run invalid
(`RUN_INVALID`, non-zero exit). `REQUIRED_LAYOUT.json` and the
approved allowlist refuse a duplicate key at any level
(`receipt_input_duplicate_key`), and their db/table names are deduplicated by
casefold.

The receipt first validates the native manifest's complete `storage_reads`
set (`formal_read_set_unknown` for an unresolved root, table or layout;
`storage_reads_missing` for the absent key). Every distinct `bucket_*`
layout path must pass `assert_seal_published(..., formal=True)` and is
recorded in `seal_checks`; a flat/CSV-only set (HiRID) passes with no seal
calls. CareVue farm links require the real installation's matching receipt.
Publication failures retain their `SealPublicationError.reason` refusal code.

The new sealed extraction driver `v2_bench_local.py` runs memgate under the
boot too, and records a raised extraction exception's root type, reason and
cause/context chain for the receipt. Its spawned workers verify their own
EasyICU source and actual isolated/no-site flags before work, writing origin
records that the receipt checks along with memgate's record. The original
`bench_local.py` stays byte-identical and leaves the formal tool set.
Exceptions already converted to strings by extraction remain untyped.

The delta43p/delta46p follow-up pins `tempfile.tempdir` and probes the
private directory in the boot and every spawned worker (failure exits 97).
Receipt artifacts and temporary paths use canonical component containment.
The boot reads its tool allowlist from the sealed `FORMAL_TOOLS.json`;
`__mp_main__` is accepted only as the exact name with a string source path
matching the verified script, retaining the staged `.py` rule. Each worker
runs the full module-origin check before and after its target, and the
receipt binds the completed record's SHA-256, flags, HEAD and source roots.

The delta51p follow-up binds isolated worker origins to the existing stream
ledger's batch and attempt identities. A startup-only record is accepted as
`aborted_retried` (counted in the receipt) only for a certified memory
termination whose uncommitted part was discarded and whose same-batch
successor has a complete origin postcheck. Unmatched, uncertified,
undiscarded or unrecovered attempts still refuse the formal receipt.

## 2026-11-07 — readers refuse a bucket installation the seal tool has not published [lead-r13, branch `r13slpub`]

**Rule.** The seal tool writes `.<install>.seal_PENDING` beside an installation
before it renames the root into place, and removes it only after the external
PASS receipt is durable. An installation whose verification failed after the
rename keeps `.<install>.seal_REFUSED`. A reader now refuses an installation
with either marker beside it: `bucket_install_unpublished` or
`bucket_install_refused` (`SealPublicationError`, a `StorageIntegrityError`).
It checks the installation as given and as its realpath, and the realpath of a
symlinked bucket, so a CareVue farm link into a pending root is refused too. The
check runs on every bucket open (`read_bucket_contract`) and on every table read
(`resolve_table_files`, on the source root), so flat tables of a marked
installation are refused as well. It is not a bucket layout error, so a marked
bucket never falls back to the flat files of the same installation.
The same check runs in every flat reader that bypasses those two entry points:
the flat-scan validator (`verify_flat_scan`, so a table absent from a marked
installation raises instead of reading as empty), the CSV admission
(`csv_table_scan`, with or without a conversion manifest or the
unregistered-scan override) and plain directory listings
(`enumerate_parquet_files`). A table cached in memory is not served once a
marker appears, and the ID-map table search re-raises typed failures instead
of skipping the table.

The formal half (`formal=True`, `bucket_install_unaccepted`) is in
`easyicu.storage_seal_publication` for the formal run receipt to call. It
requires the in-root `_SEAL_BUILD_RECEIPT.json` with verdict `PASS`, no
failure, and each read bucket's `_BUCKET_MANIFEST.json` sha256 equal to the
receipt's `tables[<table>].manifest_sha256`. A farm's own receipt is never
accepted alone: its bucket links are bound through the receipt of the realpath
installation. The reader itself has no formal switch.

**Impact.** No value change. An unmarked installation reads as before; a
marked one now stops the read instead of being read.

## 2026-11-07 — `vent_ind` window durations take their declared unit [lead-r13, branch `r13srccfg_vent`]

Fail-closed tightening; no value change. In `_callback_vent_ind`, a numeric
WinTbl duration went through a unit-less `pd.to_timedelta`, which reads numbers
as nanoseconds. That result is non-null, so the hours fallback never ran, and a
3-hour window would have covered only its start hour. A numeric duration now
takes the WinTbl's declared `dur_var` unit
(`table.duration.duration_series_to_timedelta`). An undeclared numeric duration
raises `DurationUnitUndeclaredError` (reason `duration_unit_undeclared`).
Timedelta durations are unchanged.

A trace of `load_concepts(["vent_ind"])` on `827ef57a6` (300 stays per database)
found 0 calls to `_coerce_duration` on all six databases, so no extracted value
moves. The trace confirmed it imported that tree, and a synthetic positive
control did register the unit-less call.
- MIIV, MIMIC-III CareVue and HiRID pass `mech_vent` as a WinTbl with a float
  `dur_var` declared in hours. These windows take the WinTbl path
  (`_windows_from_mech_as_wintbl`), or HiRID's bridge.
- SICdb, AUMCdb and eICU pass hourly or point evidence: an ICUTable with no
  duration column.

A numeric duration is converted with its declared unit directly
(`pd.to_timedelta(values, unit="s"|"min"|"h"|"D")`), not through a float hours
factor. The hours factor is inexact for seconds and minutes: on `4f3e36191`,
2,418 of 3,600 integer seconds (0..3599) and 2,880 of 4,320 integer minutes
came out nanoseconds off direct conversion, and 800 of the 3,600 seconds cases
changed half-open occupancy (review D27-PRECISION). An unknown declared unit
raises `DurationUnitError`. Hours and days are unchanged.

## 2026-11-06 — the raw-concept cache answers only on the grid an entry was loaded on, and callbacks read one input [lead-r13, `49418a0b7`, `bdddfc863`, `4d7fb8748`, `ddfd55bce`]

- `49418a0b7` (D4-NATIVE-CACHE): an ungridded cache entry never answers an
  hourly request. eICU `ett_gcs` forwards `rass` ungridded; the neurological
  module then asked for hourly `rass` and got the raw rows (one chart per hour)
  instead of the hourly aggregate.
- `4d7fb8748` (B-CACHE-REVERSE): the reverse is refused too; an ungridded
  request (`get_raw_concept`, `interval=None`, a forwarded load) never takes a
  gridded entry.
- `ddfd55bce` (B-CACHE-WARMTH): `vaso_ind` uses the durations on the requested
  interval (ricu 0.6.3 `vaso_ind`); `urine24` (ricu 0.6.3 `urine24`) and the
  `uo_6h`/`uo_12h`/`uo_24h` windows load any missing input as the recursive
  loader does, gridded at the requested interval, the path a standalone
  single-module run takes. The grid of each cache entry is a field of the
  entry; an entry of unknown grid is a miss. `get_raw_concept` returns the raw
  table or raises `RawConceptLoadError`, never None.
- NB16-GRID-LIFECYCLE (follow-up to `ddfd55bce`): an entry's grid record is
  dropped when the entry is evicted (per key or LRU) or the raw cache is
  cleared, and is recorded only when the store succeeds. Memory only.

**Rationale.** The cache key carries no grid, so a warm cache could answer a
request with rows from another grid: the result depended on which concepts or
modules had run earlier in the same call or keep-cache group.

**Affected databases.** eICU (`rass` through `ett_gcs`); every database for
the guard.

**Impact.**
- `49418a0b7`, eICU sample: `neurological.rass` 507 cells in 185 stays
  (|Δ| 0.5–5; hours with two or more RASS charts now hold the hourly
  aggregate, as a cold load); every other eICU module is byte-identical. eICU
  demo: 204 cells in 89 stays. MIIV demo byte-identical. Full eICU: formal
  `RUN_RECEIPT`.
- `4d7fb8748` vs `372d563a1`: eICU, AUMC and MIIV samples and the eICU and
  MIIV demos byte-identical (20/20 module files each).
- `ddfd55bce`: a counts-only tracer on the eICU, MIIV, AUMC and MIMIC-III
  CareVue samples found 0 calls of `vaso_ind`, `urine24` or the uo windows
  that read a warm cache entry, so no published value changes.
- NB16-GRID-LIFECYCLE: no value change; readers already treated a record
  whose table was gone as unknown.

## 2026-11-06 — empty batch slices, merge receipts and batched `concept_status` [r13mergeidx, `c4429b6f7`, `0339af69c`, `9d637841d`, delta22m follow-up]

**Rule.** A module's published values do not depend on the patient batch
size. Values are equal after key alignment (identifier and time columns), not
in physical row order. Its `concept_status` map is the same at every batch
size: a concept the loader never returned is
`structurally_unavailable_placeholder`, and one it returned without a value in
every batch is `produced_all_null`.

- `c4429b6f7`: a concept with no rows in a patient batch can come back without
  a declared time index (raw datetime `charttime` plus `valueuom`). The
  resolver merge now gives it the batch's index name and dtype from a populated
  table. Before, `renal_urine_chem` stopped at batch 50 on the MIMIC-III
  CareVue sample ("All concepts must share identical index column to merge"),
  and publication was refused. With the empty concept listed first, the merge
  kept the raw datetime column silently. Default (unbatched) values are
  unchanged on all five sample databases.
- `0339af69c`: every (batch, concept) pair filled this way is recorded as
  `merge_empty_index_filled`: per batch in `stream_batches`, per module as
  `[{batch_id, concept}]` (`batch_id` null for a whole-module load), and on the
  module's `_manifest.json` files entry. An empty list means no fill.
- `9d637841d`: a streamed module counted every column of a part schema as
  produced, including the null column Arrow adds for each requested concept.
  So unmapped or unsupported concepts were `produced_all_null` when batched
  and `structurally_unavailable_placeholder` by default. On the samples that
  affected 31 entries: CareVue 3, MIIV 2, eICU 14, AUMC 4, SIC 8 (mostly
  outcome columns). Produced is now the union of the loader's own columns over
  batches; default statuses are unchanged.
- delta22m follow-up:
  - an all-empty batch takes its axis from the load's contract (the declared
    numeric index, or admission-relative float64 hours on the time column all
    slices declare), with no duplicate raw time column;
  - a populated table without the time index is refused before merging,
    whatever its position (before, it was accepted when listed first);
  - a whole-module memory retry drops the failed attempt's fills and bounds
    counts;
  - a missing isolated-batch receipt is a typed `stream_failure`
    (`batch_receipt_missing`, with the batch and sidecar kind).

## 2026-11-06 — AUMC per-kg rates do not depend on the batch; weight-load failures raise [lead-r13, `6aec07c8a`, `9c585941d` and the fail-closed legacy-loader pass]

- Rule: an AUMC row with no `admittedat` of its own takes its admission origin
  from the admissions table. AUMC `weight` is the only concept that
  concatenates admissions rows (weightgroup, which carry `admittedat`) with
  rows from another table (measured `numericitems` weights, which do not). An
  empty input aligns to an empty frame. A frame where no row has an origin
  still raises.
- Rationale: the origin used to come from the frame. A stay with measured
  weights but no weightgroup had no origin when it was the only stay of its
  per-kg rate frame. The weight load then raised, `aumc_rate_kg` swallowed the
  error, and every absolute-dose rate of that stay was NA. This happened only
  when a stream batch's only stay with a given drug was such a stay.
- Failure handling (AUMC): a failed weight load for `aumc_rate_kg` now
  raises `aumc_rate_kg_weight_load_failed` with its cause, as
  `hirid_rate_kg`, `mimic_kg_rate` and `sic_rate_kg` already did.
- Failure handling (deprecated `ConceptLoader`, every database): the loader
  fails closed.
  - One source per loader, bound at construction. Preload, the declared
    check, the cache, every read and the ICU start times used to place
    datetime columns on the ICU-hour axis use that one source object. Each
    cache entry records the source that produced it.
  - The ICU start times used to place a datetime column on the ICU-hour axis
    are read from the bound source. The ID table is the bound configuration's
    own (`easyicu.table.id_table_name`, the rule `load_id_tbl` uses), read in
    full. The alignment itself (which start column, which ID column, the join)
    is unchanged. Before, the table was re-loaded by database name with the
    packaged configuration. With a source passed to the constructor, that
    could take start times from a different root (a same-name attached source
    gave wrong hours) or find none at all, which left the column unconverted.
  - Disclosed behaviour change: when no usable ID or start time can align a
    datetime column, the legacy loader now raises `TimeAxisUnitError`
    `legacy_time_axis_unaligned`. Before, it returned the absolute datetime
    from a relative-hour exit. Example: a patient-level table with no start
    column.
  - A selection by name after binding raises `legacy_loader_source_reselect`.
    `tests/governance/test_legacy_loader_fail_closed.py` statically rejects
    direct calls and imports of the source resolvers outside the listed
    sites. That includes module aliases, qualified names, string `getattr`
    and dynamic imports. It checks the module's text; it does not prove that
    no runtime path can reach a resolver some other way.
  - Root selection:
    - An `ICUDataSource` passed to the constructor uses its own root and
      registrations. It is never re-selected by name.
    - A `DataSourceConfig` is read with that configuration, from `data_path`
      only. It inherits no environment root and no attached source; with
      `data_path=None` it has no root. Before, its tables were read with the
      packaged configuration.
    - A database name binds the source `load_table` selects
      (`easyicu.table.select_table_source`). That is an attached source
      first, then `data_path`, then `EASYICU_<SRC>_PATH`, then
      `EASYICU_DATA_PATH`.
  - A loader bound to an `ICUDataSource` holds that source's lock and cannot
    be pickled. A process started by fork inherits a copy of the bound
    source; its caches and lock are not shared state synchronised across
    processes. Spawn is not certified.
  - An empty read comes only from a table the bound source does not declare.
    That is decided before the read.
  - A declared table without a file raises `declared_table_source_missing`, a
    `StorageIntegrityError`, on every database. This includes MIIV, where the
    datasource itself returns an empty frame. A table the conversion manifest
    lists keeps `table_scan_files_missing`. Presence is decided by the loader
    the reader will use: a table configured as several files is a Parquet
    directory, present only when the storage owner's file set
    (`resolve_target_files`) is not empty. A CSV next to it does not count
    (HiRID `pharma_records/csv/` with CSV only used to read as empty). The
    MIMIC-III `chartevents` CSV counts only as a candidate physical source.
- Public API change: `easyicu.table.load_table` on an attached source now
  accepts a `path` equal to the source's base path (or `None`) and raises
  `ValueError` for a different one. It used to raise `TypeError` for any
  `path`. Its read half is also available as `easyicu.table.read_table_from`,
  and `load_id_tbl`'s ID-table rule as `easyicu.table.id_table_name`.
  - Any other read, ID-lookup, time-conversion, unit-conversion, preload or
    sub-concept failure propagates. A recursive concept is never built or
    cached from a healthy subset of its sub-concepts.
  - Its per-kg weight load raises `kg_rate_weight_load_failed`.
  - The parallel collector raises the earliest requested failure, as serial
    loading does.
  - `tests/governance/test_legacy_loader_fail_closed.py` keeps every
    `except` in the module raising.
- Affected: values change for AUMC only (the origin rule). The failure
  handling of the deprecated `ConceptLoader` applies to every database.
- Impact:
  - At batch 50 on the AUMC sample, `epi_rate` and `epi60` regain 115 hourly
    cells in <10 stays and `dobu_rate` and `dobu60` regain 14. That restores the
    knock-on `norepi_equiv` and SOFA cardiovascular cells (sofa1 63, sofa2 133).
    These modules at batch 50 now equal the default byte for byte.
  - Default output is unchanged: 20/20 module files are byte-identical with
    `8999b6728` on the AUMC sample.
  - In the raw `weight` concept, before its per-stay aggregation, the time
    column of measured-weight rows changes from NA to hours since ICU
    admission. Weight values, static weight, BMI and per-kg values are
    unchanged.

## 2026-11-06 — a concept's value kind is declared, never sampled from the batch [lead-r13, r13vgcs: `27e369bde`, `18203ef3a` and its follow-up]

**Rule.** Whether a concept's values are numeric, logical or text comes from
its declared class (`num_cncpt`/`unt_cncpt`, `lgl_cncpt`, `fct_cncpt`/
`chr_cncpt`), its numeric bounds, or, for a `rec_cncpt`, its declared unit or
recipe; ricu's default aggregate follows from that kind (numeric median,
logical any, text first). The rule that coerced a column to numbers when more
than half of its first 100 non-missing values parsed is removed, together with
the 100-row boolean sniff in the concept merge and the `infer_dtype` check in
the requested-column materializer. Before, a batch whose first rows were text
kept a numeric concept as text and aggregated it with `first` instead of the
median, so the value depended on which stays shared the batch.

- AUMC `vgcs`: co-hour verbal scores were averaged in one batch and the first
  one kept in another; now always the median.
- eICU `tgcs`: the nursecharting text "Unable to score…" made a batch keep
  `tgcs` as text; it is now NaN and the co-hour median is taken.
- Export: a declared numeric or logical concept column is written as numbers;
  a declared text concept stays text whatever its values look like.
- Counted conversion (B-IMPLICIT-GATE): every source value of a declared
  numeric concept that is not a number becomes NaN and is counted per concept
  and source, at each conversion point (raw resolver, single/multi/wide SQL,
  module export), in the manifest's `source_bounds_drops` records
  (`non_numeric_values`, `stays_with_non_numeric`, `stays_with_values`), with
  the QC warning `source_values_not_numeric` at the bounds thresholds. The
  12 formerly classless raw measurements (`bnd`, `bun_raw`, `crea_raw`,
  `etco2_raw`, `hct_raw`, `hgb_raw`, `inr_pt`, `minute_vol_raw`,
  `myoglobin_raw`, `na_raw`, `ph_raw`, `temp_raw`) declare `num_cncpt`; on
  the six G1 samples none of their source values is non-numeric.
- **Migration.** Custom concepts must declare `class` for logical/categorical
  values; a classless concept is numeric and refuses non-numeric values
  (`ConceptValueKindUndeclared`, naming the concept and the count; an
  extraction that meets one is not published). An explicitly declared
  `num_cncpt` keeps turning non-numeric values into NaN, counted. A
  `rec_cncpt` with no unit and no registered recipe kind raises the same
  error. The community overlay's `adv_resp` now declares `lgl_cncpt`.
- Demos (eICU, MIIV, MIMIC-III, default mode, 20 modules): identical to the
  base; no cell that held a value became NaN.
- **Multi-concept SQL now casts a VARCHAR value column (disclosed change).**
  When the long-table batch (one query, several concepts) reads a VARCHAR
  value column, its value is `TRY_CAST(value AS DOUBLE)` in the bounds test,
  the aggregate and the bounds counts; a value that does not cast is NULL
  (counted as non-numeric) instead of being compared and aggregated as text.
  A DOUBLE value column produces the same SQL as before. Default values are
  unchanged on the G1 3,000-stay samples (server, 2026-11-07, base
  `372d563a1` vs this round, import origin asserted per run): eICU
  (`eicu_var`, string temperature/etCO2 channels) all 20 published module
  parquets byte-identical; MIIV, AUMC, SIC and MIMIC-III CareVue on the
  modules that read long tables through the multi-concept SQL (outcome,
  vitals, blood_gas, chemistry, hematology, ventilator, respiratory) 7/7
  byte-identical each. Manifests differ only by the added count fields.
- One publication gate (round 3, delta23v): the native publisher, the web
  export and the flat (`native_export_v2=False`) grouped export share one
  pre-commit gate and count fields (`source_bounds_drops`,
  `source_values_not_numeric`, `source_bounds_audit`, `qc_warnings`); a
  refusal leaves no root manifest (flat: no module manifest). The gate judges
  a concept by the run's effective per-source dictionary (SIC overlay
  included) and checks every module's counts before any aggregation.
- Run-level non-numeric counts are the union of the reading modules keyed by
  stay (a private per-stay ledger that is never published): disjoint readers
  add up and a clean reader cannot mask an anomalous one. Published counts
  1-9 read `"<10"`. Republication (EX-A02) and staging recovery (EX-A03)
  pass every module's published counts through one path; a module manifest
  without counts is `audit_unknown`, never zero, and a source read by several
  modules without ledgers is a lower bound marked `audit_unknown`.
- A callback's first parse of raw values (e.g. eICU temperature
  `fahr_between`) counts text before it becomes NaN and refuses it for a
  classless concept; a callback that parses outside the shared helper is
  counted at the callback boundary.
- Boundary net (round 4): it judges the column the callback parses, as the
  callback's owner declares it (eICU `iv_exposure` reads `dosage`, so a
  drugname-valued source no longer counts drug names), and leaves out rows
  the callback leaves missing on purpose (an unknown route). A categorical map
  that leaves a value unmapped loses it even when it parses as a number (the
  eICU ICDSC scores 0-8 in `delirium_positive`). A value that names an
  assessment instrument (eICU 'Delirium Scale' rows: `CAM-ICU`, `ICDSC`) is
  not a result: it is counted as `non_result_instrument_rows` (QC category of
  that name), never as a loss. Counts and QC only; no value changes.
- Boundary net (round 4, N31 review): values a parse grammar leaves missing
  on purpose are marked where they are parsed and counted as
  `intentional_missing_rows` (own QC category, never losses): eICU GCS
  charting that says the item was not scored ("Unable to score ...", "not
  assessed", a verbal `T`/`1T`), a paused/held/stopped/off infusion rate,
  an order with an unknown route. A callback output that cannot be matched
  to its raw values (duplicate row index or output column) is no longer
  skipped: the read is `boundary_reads_audit_unknown` and its union
  `audit_unknown`. A subset parse matches stays by position (a
  duplicate-index frame parses as before instead of raising). Two records of
  one read (a clean pass, then an anomalous one) are merged before
  de-duplication, so the anomaly is kept. `extract_database()` returns the
  counts without the private per-stay ledger. Counts and QC only; no value
  changes.

## 2026-11-06 — bucket layouts keep every source float bit, checked record by record [lead-r13, `c89eb992d` and its delta21b follow-up; r13bitexact]

**Rule.** A bucket returns, for every row, the same IEEE bit pattern the flat
reader returns for that row: the sign of zero, NaN payloads and nulls
included. In detail:

- Tables with a float column are written without parquet dictionary encoding
  (`DICTIONARY_SIZE_LIMIT 0`). DuckDB's dictionary keys floats by equality, so
  -0.0 and +0.0 shared one entry and the bucket kept whichever sign came
  first. AUMCdb `numericitems` is the only formal source with -0.0 (461
  values); the 11-05 bucket held 209,428 and a 45cf984de rebuild 36,052. The
  formal AUMCdb run read the flat source, so no published value changed.
  Other tables keep the default encoding. Without dictionary pages, parquet
  `distinct_count` statistics are no longer written for those tables.
- Every build compares each float value with its source row (bound by the
  source ordinal), after the same type unification the flat reader applies:
  FLOAT and DOUBLE shards, or integer and DOUBLE shards, are read as the
  unified type (DOUBLE also accepts DECIMAL). A difference fails the build
  with `bucket_float_fidelity_mismatch` before anything is installed. Other
  typed refusals: `bucket_float_source_type_unsupported`,
  `bucket_ordinal_binding_mismatch`, `bucket_float_row_count_mismatch`, and
  `unsupported_nested_float` for a float inside a LIST/STRUCT/MAP column.
- `--adopt` of a legacy cache runs the same gate, bound to the whole record
  per bucket (NaN payloads not distinguished there), writes it to
  `_BUCKET_ADOPTION_RECEIPT.json`, and refuses on a mismatch. A legacy cache
  has no source ordinal, so when its source holds records that are equal
  apart from the sign of a zero, adoption is refused with
  `adopt_sign_ambiguous_rebuild_required`: a sign swap between such records
  would keep the row multiset yet change `FIRST()`. Rebuild it instead.
- Fidelity is to the flat reader's value, after its type unification, not to
  the shard's stored value. A shard read into DOUBLE from int64 loses the low
  bits above 2^53 exactly as the flat reader does; the bucket matches flat.
- The manifest and the build receipt record `float_fidelity` (per column:
  values, nulls, -0.0, +0.0, NaN and a sha256 over ordinal and bits); the
  receipt also records the check's wall time, batch size and peak RSS.
- Before reading any data, the builder (build and `--adopt`) asserts that
  `easyicu`, `easyicu.storage_layout` and `easyicu.runtime.duckdb_spill`
  were imported from its own checkout's `src`, and records their paths as
  `import_origin` in the build or adoption receipt. An editable install
  elsewhere fails with `builder_import_origin_mismatch`; run the builder with
  `PYTHONPATH=<checkout>/src`.
- The manifest and the build (or adoption) receipt record the same
  `builder_code` (`{"source": "git", "commit": <full SHA>, "dirty": <bool>}`)
  taken from the script's own checkout at the start of the build, so a seal
  can require the seal SHA and a clean checkout. Outside a git checkout the
  commit is null, which a seal refuses.

## 2026-11-06 — eICU GCS sedation windows and the published `ett_gcs` grid [lead-r13, `432ddaf3c`, `80b1cb964`, `e70102c94`, `f9b45386c`, `b7509c080`, `e1d73cd7b`, `2c0579bd5`, `942bfcbfb`, `3e23c65d4`, `06f30f7b0`]

**Rule.** GCS marks an hour as sedated (and imputes 15, ricu `sed_impute`)
when it lies on ricu's inclusive hourly grid of a TRUE `ett_gcs` window, read
in the window's declared unit. `ett_gcs` is published as one hourly boolean
column, for the public API and module exports alike: every window, TRUE or
FALSE, covers its start hour through `floor(start + dur)` inclusive (ricu
`expand(aggregate = "any")`); TRUE wins a shared hour. In detail:

- `80b1cb964`: GCS reads the window in its declared unit. The old callback
  read `dur_var` as hours whatever its unit, so eICU's 360-minute windows
  marked GCS rows up to 15 days later as sedated.
- `432ddaf3c`: the eICU `fwd_concept` + `ts_to_win_tbl` branch declares its
  `dur_var` unit (minutes). Loading `ett_gcs` alone through the public API
  raised `DurationUnitError` before; extraction never took that path.
- `e70102c94`: FALSE windows keep their duration (the 2025-02 zero duration is
  reverted), and exports publish the inclusive grid instead of start hours.
- `f9b45386c`: a window that closes before admission is extended to hour 0, as
  ricu `expand()` does (`end < 0` → 0).
- `b7509c080`: a window concept loaded alone keeps the table's declared time
  index. SICdb `Offset` was dropped from the public single-concept output;
  module exports kept it.
- `e1d73cd7b`: pins the eICU RASS sources to ricu's value name plus EasyICU's
  two declared label extensions ([ricu_deviations.md](ricu_deviations.md)).
- `2c0579bd5`: a streamed batch with no `ett_gcs` window marks no hour. Before,
  every GCS-dependent streamed eICU module failed ("Cannot cast DatetimeArray
  to dtype float64"); a non-empty clock mismatch raises
  `gcs_ett_clock_mismatch`. Regression from `80b1cb964`, never in a release.
- `942bfcbfb` (D4G-POINT): `ett_gcs` from a point table without a duration
  (SICdb `data_range` airway, AUMC listitems/processitems) keeps each point in
  its own floored hour, merged with `any`. ricu expands the airway table only
  when it is a window table.
- `3e23c65d4` (D4G-MISSING-DURATION): a window with a missing duration is
  dropped (ricu `rm_na`); an explicit zero-length window is still one cell.
- `06f30f7b0` (D4-POINT-TIME): on the MIMIC episode-window path only a real
  interval is clipped; a point row keeps its time, as on the ordinary point
  path.

**Rationale.** The old GCS callback imputed GCS 15 over far too many eICU
hours. On the eICU demo against ricu 0.6.3 (22,486 shared cells), differing
cells fell from 1,860 to 176; the fix removed exactly the 1,684 wrongly
imputed cells. Of the remaining 176, 170 come from the declared eICU RASS
label extension and 6 from the pre-admission data-layer bound (deviation
table).

**Affected databases.** GCS values: eICU only, because only eICU passes a
minutes-valued window table into GCS (MIIV and MIMIC-III windows are in hours;
HiRID 4–6 h; AUMC and SICdb are expanded hourly). The `ett_gcs` grid: every
database with `ett_gcs`. Concepts: `gcs`, `avpu`, SOFA-1 and SOFA-2 CNS and
totals, qSOFA, MEWS, NEWS, Sepsis-3, `ett_gcs`.

**Impact.**
- eICU demo: GCS 1,684 cells in 73 stays (15 → measured); SOFA totals +6,938
  cells, SOFA-2 totals +6,952 cells, all upward through the 24 h worst CNS
  score; Sepsis-3 224 → 225 rows. Export `ett_gcs` TRUE/FALSE hours
  1,808/10,944 → 4,485/27,675 (export and public API now byte-identical);
  `f9b45386c` adds 118 FALSE cells in 15 stays and changes no GCS, SOFA or
  Sepsis-3 cell.
- eICU sample (vs `586a93a29`): GCS 3,899 cells in 135 stays, every one 15 →
  below 15; AVPU 2,573; SOFA-1 13,404 and SOFA-2 13,440 rows in 134 stays
  (CNS only); qSOFA 7,544, MEWS 7,548, NEWS 7,565 cells; Sepsis-3 <10 rows
  each way; `ett_gcs` 5,549 respiratory rows added and 27,038 cells changed
  (TRUE hours 2,682 → 6,527, FALSE 21,316 → 49,175).
- MIIV sample: `ett_gcs` only, TRUE hours 25,335 → 24,753 (−582 in 102 stays);
  GCS, SOFA and Sepsis-3 unchanged. MIIV demo TRUE hours 1,333 → 1,332.
- MIMIC-III sample: `ett_gcs` +117 TRUE hours in 97 stays, all at hour 0 or
  earlier; GCS, SOFA and Sepsis-3 unchanged.
- CareVue sample: `ett_gcs` +236 TRUE hours in 192 stays (hour 0 or earlier);
  GCS <10 cells (below 15 → 15 at hour 0, newly sedated); SOFA-1 and SOFA-2
  28 rows each (CNS); qSOFA, MEWS, NEWS <10 each; Sepsis-3 <10 rows each way.
- AUMC sample: `ett_gcs` 54 cells (52 FALSE, <10 TRUE added at hour 0) from
  `f9b45386c`; `942bfcbfb` then returns 54 cells to NA (52 FALSE → NA,
  2 TRUE → NA; 53 stays). GCS, SOFA and Sepsis-3 unchanged.
- SICdb sample: `ett_gcs` <10 cells NA → TRUE at hour 0 from `e70102c94` and
  `f9b45386c`; `942bfcbfb` returns 3 cells TRUE → NA (3 stays).
- HiRID: `ett_gcs` only; counts on the sample: formal `RUN_RECEIPT` (the
  seal-tip gate reruns HiRID).
- `3e23c65d4` and `06f30f7b0`: no change on the eICU, MIIV and MIMIC-III demos.
- Full cohorts against `2786ea872`: formal `RUN_RECEIPT`, per database.

## 2026-11-06 — units and time axes are declared, never inferred from the values [lead-r13, `be2009611`, `d9424b274`, `e45f5595e`, `0aa5a8185`, `0be9c32a4`, `ef7804d6a`, `49418a0b7`]

**Rule.** A unit (seconds, minutes or hours; fraction or percent) and a time
grid come from a declaration: the source table, the loader, the requested load
interval or an explicit parameter. Where a value's size used to decide it, the
decision is removed; a guessed branch reached without a declaration raises a
typed error instead of guessing.

- `be2009611` (SICdb time units): only the official raw offset columns
  (`ICUOffset`, `Offset`, `OffsetEnd`, `OffsetDrugEnd`) are seconds; both SICdb
  DuckDB loaders declare `charttime` as ICU-relative hours. The rule that read
  any column whose batch maximum exceeded 5,000 as seconds is removed.
- `d9424b274` (time axes): `slide`/`expand` take a declared numeric time unit
  (the inference `_infer_numeric_time_unit` is removed); AUMC's loaded unit is
  the declared constant 60 per hour (the median rule is removed); tables carry
  the load interval they were built for (`meta.interval()` raises
  `IntervalUndeclaredError` without one); the SOFA grid comes from the
  requested interval only (`ScoreGridUndeclaredError`); an undeclared
  `dur_var` unit raises `DurationUnitError` (the environment opt-in is
  retired); a datetime-typed `vaso_ind` duration raises. The eICU dextrose
  infusion duration (`eicu_dex_inf`) is the requested load interval, 60 min by
  default (ricu `interval(x)`), instead of the smallest offset gap pooled
  across the batch.
- `e45f5595e` (Jinhua): a time column that mixes numeric and non-numeric
  tokens raises `SourceTimeFormatError` (`mixed_time_tokens`); before, one
  stray token decided how every row of the batch was read. The per-row unit
  rules of the sweep are pinned by partition-invariance tests.
- `0aa5a8185` (value scale): FiO₂ standardization and the concept
  `pafi`/`safi` no longer multiply a whole frame by 100 when it looks
  fraction-like; they raise `UndeclaredUnitError` unless `fio2_unit` is
  declared. The public `easyicu.callbacks.pafi`/`safi` gain a `fio2_unit`
  parameter: any FiO₂ in (0, 1] without it raises (before, they multiplied by
  100 only when the whole column was ≤ 1, so a mixed column kept its fractions
  and P/F came out 100× high). The eICU tidal-volume litre/mL decision is
  judged within the stay and pinned.
- `0be9c32a4` (eICU unit-dose rates, e.g. `adh_rate`): an all-integer rate
  column is cast to float64 before the ÷60 rescale. Under pandas 3 the
  in-place division failed and surfaced as
  `circ_failure_dependency_load_failed: adh_rate`.
- `ef7804d6a` (D4-AXIS-CATCH): an undeclared or unknown time-axis unit raises
  `TimeAxisUnitError` to the caller. Before, a broad catch published the
  window rows unexpanded.
- `49418a0b7` (D4-NATIVE-CACHE): a cached window table without a grid never
  answers a gridded request; the concept is loaded cold. Before, a warm cache
  (`keep_cache`) returned the raw window rows where a cold load expanded them.

**Rationale.** A unit read from a batch statistic depends on which stays
share the batch. On SICdb 1.0.8, a 3,000-stay batch holding one pre-ICU RASS
record at −166,360 h had lost all in-ICU RASS hours (3,039 instead of 58,133
values) while a 60-stay batch was correct. The general time-unit guess gave
the same sparse stay windows of [3, 2, 1] pooled and [3, 3, 3] alone.

**Affected databases.** SICdb (`be2009611`); eICU (dextrose, unit-dose
rates); AUMC (declared minutes); every database for the time-axis and FiO₂
declarations; Jinhua; users of the public `pafi`/`safi`.

**Impact.**
- Instrumented 6-database sample (default mode and batch 50): the SICdb
  magnitude rule had 0 hits on an unnamed column; the time-unit guess always
  resolved to hours (13 calls on 6 databases); the AUMC rule always 60 (424
  calls); the FiO₂ and P/F guesses, and the bounds escape, never fired. Every
  database's module files are byte-identical to `586a93a29`, except eICU
  `medications`.
- eICU dextrose: on the eICU sample, 1 cell (dex cells 21 → 22, <10 stays: a
  last infusion row now lasts 60 instead of 20 min and reaches the next hour);
  every other eICU module is byte-identical. Full eICU: formal `RUN_RECEIPT`.
- `0be9c32a4`: a failed module becomes a published one; no published value
  changes.
- Public `pafi`/`safi` callers that relied on the automatic ×100 must now pass
  `fio2_unit`.
- The bounds escape (`bounds_unit_suspect`, sweep #14) is TODO(r13bounds).

## 2026-11-06 — research-agent display: percent and proportion columns are named, not guessed [lead-r13, `0aa5a8185`, `c48be478e`]

Not an extraction change. In the research agent's strata figures, rigor
review and publication bundles, whether a rate column is a percent or a
proportion now comes from its name (`_pct`/`percent` suffix); a proportion
column above 1 raises. Before, a percent column of rare rates (every value ≤
1, e.g. a mortality below 1%) was read as a proportion and displayed 100×
high. The phenotype outcome panel also accepts declared percent columns
(`c48be478e`): such a column is plotted at scale 1 and keeps its name in the
exported source data instead of being relabelled `mortality_rate`.
Proportion columns are unchanged. Affected: research-agent reports only.

## 2026-11-06 — exact sums refuse a total beyond float64 and cover nullable columns and wide means [lead-r13, `cc22d3edc`, `1e57701ce`, `15fc847bd`, `691e24f3e`]

**Rule.** Hourly sums and means use one exact, order-independent sum
(`utils/exact_sum`). A finite group whose partial sum overflows is summed as
exact rationals (units of 2⁻¹⁰⁷⁴) and rounded once (`cc22d3edc`). A group
whose exact total lies beyond the largest finite float64 raises
`ExactSumOverflowError` (`exact_sum_overflow`), on every path and group size,
including two-value groups and totals that would round back to the maximum
(`1e57701ce`, `15fc847bd`). Groups with infinite terms follow IEEE directly;
no floating-point fallback remains. Pandas nullable numeric columns (`Int64`,
`Float64`, …) take the same exact path. The wide-table DuckDB route maps
`mean` to the exact `AVG` collapse (`691e24f3e`); it used DuckDB's floating
mean.

**Rationale.** `math.fsum` raises on some orders of the same values only, and
the old fallback could publish `inf` for one order and a finite total for
another; nullable columns were summed by pandas in row order; the wide mean
varied with row order (15 of 18 synthetic cells off by an ulp).

**Affected databases.** All; values only where a group's total is near the
float64 range (none in clinical data), a nullable numeric column is summed,
or a wide single-column mean is taken.

**Impact.** Ordinary float64 input is byte-identical (5,000 rows, 400
groups); the eICU, MIIV, MIMIC-III, AUMC and SICdb samples show no change
attributable to these commits. Full cohorts: formal `RUN_RECEIPT`.

## 2026-11-06 — the ICU episode bound is inclusive with a decimal tolerance, the same in pandas and SQL [lead-r13, `f565a0db9`]

**Rule.** Both ends of the ICU episode window are inclusive and decided with
the threshold helpers: an event within `1e-6 × max(1, |bound|)` hours of a
bound is kept (0.09 s at the 24 h pre-admission bound, 3.6 s at a 1,000 h
upper bound, 31.6 s at the 366-day fallback). One pandas rule
(`utils/icu_window.outside_episode`) serves
`concept._quarantine_rows_outside_icu_episode` and the MIMIC point rows in
`window_expansion.clip_episode_windows`; the SQL (`IcuWindowSql`) compares
the raw hour with limits computed by the same helpers in Python. eGFR and the
row-wise derived indices (`_derive_rowwise`) bound their values with the same
inclusive helpers.

**Rationale.** The event hour and the bound are both derived (an offset ÷ 60
or ÷ 3,600; a discharge hour + 24 h), so an event charted exactly on the
bound could land an ulp past it and be dropped.

**Affected databases.** All.

**Impact.**
- eICU demo: 2 cells (one glucose row at discharge + 1,440 min; one
  nicardipine cell at a bound hour).
- SICdb sample: extra rows exactly at the bound hour in chemistry,
  hematology, other_scores and renal (<10 each, <10 stays); the SOFA grids
  extend to that hour (sofa1 26, sofa2 50 rows). The raw `laboratory` holds
  35 events within 1 s above the bound for these stays.
- eICU sample: vitals and medications <10 rows each at the bound hour; SIRS
  <10 cells.
- Full cohorts: formal `RUN_RECEIPT`.

## 2026-11-06 — storage and resume integrity [lead-r13, `8c9d118f9`, `f625e2dc6`, `dcf7d3f08`, `71cc76eb1`, `78e68a571`, `8cbabd744`, `cde2051ed`]

Guards; no value changes on the samples. They close paths where a value could
have changed silently:

- **One layout per table (`f625e2dc6`, `8c9d118f9`).** The SICdb outcome reader
  and `PatientFilter` read the file set the storage owner resolves: the
  validated bucket installation, otherwise the flat table, checked against the
  conversion manifest, bucket rows in source order. Before, they listed files
  themselves; where a table existed both as `<table>/` and `<table>_bucket/`,
  the outcome reader concatenated both and `PatientFilter` opened the flat
  file. A listed table whose files are gone raises `StorageIntegrityError`
  (`table_scan_files_missing`) instead of reading as "survival unknown".
  Samples: byte-identical.
- **Stream resume (`dcf7d3f08`).** A streamed module resumes only batches whose
  ledger matches this run's load parameters, source files and code. Since
  `2e51a0bb1`, a resume after a code, dictionary, data or parameter change
  could join old batches to new ones.
- **D3-STAY-CACHE (`cde2051ed`).** The per-batch stay-table cache (from
  `01e33eab8`) is keyed by the files the storage owner validates, and each
  lookup stats them. A changed size or mtime raises
  `stay_table_source_changed`; a validated file that has gone raises
  `stay_table_source_missing` (`StorageIntegrityError`). Its lifetime is one
  batch scope. Before, a replaced stay table under the same path could serve
  stale discharge bounds and weights.
- **derived_from (`8cbabd744`).** Opening a bucket layout compares each
  recorded source, relative to the installation root, with the current file's
  size and mtime. Changed: `bucket_derived_from_source_changed`; missing:
  `bucket_derived_from_source_missing`; a path escaping the installation:
  `bucket_derived_from_invalid`. Beside a complete flat source the read falls
  back to it and records `bucket_cache_ignored`; otherwise it refuses.
  Copying an installation must preserve mtimes (`cp -p`, `rsync -t`), or the
  layouts must be rebuilt.
- **Converter source scan (`71cc76eb1`).** The CSV scan skips hidden
  directories (for example `.Trashes` on an external drive), and a converter
  source that cannot be read fails typed.
- **D3-MANIFEST-TYPE (`78e68a571`).** An ill-typed bucket-manifest field raises
  `BucketLayoutError` (`bucket_partition_invalid`,
  `bucket_inventory_mismatch` or `bucket_manifest_invalid`, cause chained)
  instead of `AttributeError`; an ill-typed conversion-manifest entry raises
  `conversion_manifest_unreadable`.

## 2026-11-06 — Sepsis-3 in a grouped streamed run, and empty logical concepts [lead-r13, `a8b24a204`, `bb2390079`]

- **`a8b24a204`.** A grouped run with an explicit batch at or above the cohort
  size streams its group but had not published the score modules yet, so
  Sepsis-3 failed with `sepsis_dependency_output_missing`. It now reads the
  group's outputs through the staging owner. Byte-neutral on every run that
  published before: eICU, MIIV and MIMIC-III demos, 30 of 30 comparable
  module files identical (default and batch 50). Default and smaller-batch
  runs take the same branch as before.
- **`bb2390079`.** A mapped logical concept whose sources match no rows keeps a
  boolean column (it came back as `object`), e.g. MIMIC-III `rocuronium` on the
  demo, which has no rocuronium prescriptions. Pre-existing in `2786ea872`.
  Exported files are unchanged: native export already writes every logical
  column as boolean (schema audit of 10 sample runs: 0 non-boolean logical
  columns).

## 2026-11-06 — MIMIC-III RRT hours do not depend on the batch [lead-r13, `805a50cf2`]

**Rule.** The CareVue RRT procedure callback (`rrt_procedure_hours`, item 582)
concatenates only non-empty parts and returns a typed empty frame with the
source's clock; `other_vaso_points` uses the same helper.

**Rationale.** The callback expands closed dialysis courses and unclosed
starts separately. A batch with only one kind got an untyped empty part, the
time column became `object`, and the MIMIC-III resolver then took a branch
that lost most RRT hours: 230 instead of 761 for one demo stay. Present since
`f4e4a848a` (2026-11-04), also in `2786ea872`.

**Affected databases.** MIMIC-III only (full, flat and the CareVue layout);
eICU, MIIV, AUMC, HiRID and SICdb use other callbacks. Concepts: `rrt` and what
derives from it (`renal` AKI reference columns, `sofa2_renal`, `sofa2`,
`sepsis3_sofa2`).

**Impact.** MIMIC-III demo, batch 50 before the fix vs default: `sofa2_score`
936 cells in 1 stay, `renal` 2,137 cells in 2 stays; after the fix, batch 50,
500 and 1,000 equal default, and default is unchanged on the eICU, MIIV and
MIMIC-III demos. v6 predates the callback; every `2786ea872` and sample
MIMIC-III run found ran these modules as one batch, so no published output is
affected.

## 2026-11-06 — the reseal tool survives a crash during recovery or locking [lead-r13, `f115ce6c3`, `4011bb55e`]

Tooling, no value change. `tools/reseal_concept_dict.py` recovery syncs an
entry already at its original bytes (and its directory) before removing the
journal, and keeps the journal and refuses on any other error
(`f115ce6c3`). A failure after the lock is taken and before the descriptor is
handed over releases the lock (`4011bb55e`).

## 2026-11-06 — out-of-memory retries need evidence; CareVue SOFA and sepsis in default mode [lead-r13, `2e51a0bb1`, `42b757a58`, `dcf7d3f08`]

Execution only; a module that finishes publishes the same values.

- A worker counts as out of memory only on evidence: a cgroup `oom_kill`
  event while it ran, or a `MemoryError` / DuckDB `OutOfMemoryException` in
  its cause chain (`memory_exhausted`). Exit codes 9/137, signals and words in
  a traceback are not evidence; an unexplained kill is
  `worker_killed_unknown` and is not retried smaller (`2e51a0bb1`). The
  native-export driver reads the same typed classification
  (`api.extraction.is_memory_exception`, `worker_failure_is_memory`) instead of
  matching exit codes or text (`42b757a58`).
- A streamed module commits each batch as a part plus a ledger. After a
  memory failure the retry continues after the last committed batch at half
  the size, and the output equals a run that replays those boundaries
  (`stream_resume_events` in the manifest). A ledger resumes only the attempt
  this run would have produced (`dcf7d3f08`, see "storage and resume
  integrity").
- **CareVue SOFA and sepsis.** `2786ea872` could not finish the SOFA and
  Sepsis-3 modules on the CareVue view (37,776 stays) in default mode: it ran
  the cohort as one batch and was killed for memory 4 times at 200 GiB. This
  release runs them streamed in bounded batches; peak and wall time are
  recorded in the CareVue formal `RUN_RECEIPT`. There is no old-vs-new
  comparison against `2786ea872` for these modules. The comparison against v6
  (`97f508c6`) is the paper side's line-by-line check (FLIP_CHECK) and is not
  counted here.

## 2026-11-06 — the DuckDB and pandas load paths publish the same rows [lead-r13, `0d3a03f94`, `691e24f3e`]
## 2026-11-07 — one complete table decision and loader [lead-r13, `7f72fd643`]

- **B-D65-ALIAS-OWNER:** physical alias rebinding accepts only conversion-manifest outputs owned by the requested table or its explicitly configured logical aliases. A wrong-table hardlink can no longer hide a missing registered output; readers and cohort discovery refuse it with `table_scan_unregistered`, while same-table case-variant hardlinks remain readable.
- **B-D47-NESTED / B-D47-CSV:** reader, cohort and resolver use `storage_layout.table_decision`, including recursive nested search and typed listing refusals (also inside a table's inventory); configured CSV is eligible only when Parquet is absent, and a supplied Parquet loader cannot override absence. A healthy HiRID `General/` beside `general_table.csv` now serves Parquet to both readers, and independent root plus nested sources refuse. Bound-source, conversion-manifest, missing-output and declared-view refusals keep their existing priority. Direct flat helpers use the same complete decision, and directory enumeration accepts `.pq` and case variants of `.parquet`. Automatic MIMIC services loading follows Parquet priority; explicit CSV reads retain their admission and binding checks.
- **B-D47-HARDLINK-PAIR:** verified flat/bucket provenance is compared by device and inode, so a hardlink alias cannot change the selected source; an independent copy still refuses. Legacy adoption records its verified source binding in the replacement manifest, keeping the admitted derived pair readable.
- **NB racy CSV aliases:** the unit's racy set and the CSV validation memo both use realpath, preserving the racy refusal to memoize across path aliases.
- **NB B-D47-CACHE:** candidate creation during a run is outside the immutable-data-root contract and remains covered by slpub's start-of-run closure gate; no cache rescan fix is claimed here.
- **NB B-D47-DERIVED-SHA:** runtime provenance checks use the recorded source set, size and mtime, with device/inode identity for pairing and run binding. At inspected `review-r13sealtool` (`4a5c8acd3`), `tools/seal_buckets/bucket_compare.py:179–195` checks source stat values without hashing source bytes. `seal_rebuild.py:1477` does verify a recorded source SHA in the farm acceptance path (`:1508`), but the standalone bucket acceptance path (`:1550–1585`) uses the stat-only validator. Thus the sealtool verifies derived-source SHA for farms, without a general standalone-bucket SHA guarantee.

## 2026-11-06 — stay discovery: one table source in any spelling, in source order [lead-r13, `9999037c3`, `b668b2023`, `c114100d3`]

**What changed.** The stay universe an extraction uses when it is given no
patient IDs (and any cap on it) can differ from earlier exports in these
cases:

- **One source, any spelling.** Stay discovery and the table reader share
  one matcher (`storage_layout.match_table_entries`). It lists the actual
  directory entries, case-insensitively, under the installation and its
  `icu`/`hosp` directories. A table spelled `IcuStays.parquet`,
  `IcuStays/` or `icustays.PARQUET` is now the stay table; before, stay
  discovery could fall back to the stay CSV while the reader used the
  Parquet.
- **Refusals instead of a pick.** Two independent sources of one table
  (case variants, the base and `icu`, two nested folders, links to
  different folders) refuse with `table_source_ambiguous`. A flat table
  beside the bucket whose `derived_from` binds it is one source. A dangling
  link, an empty table folder, or a folder named `.parquet` refuses
  (`table_scan_file_unreadable`, `table_layout_broken`), even beside a valid
  source. The stay CSV is read only when no Parquet entry exists.
- **Source order before the cap.** IDs follow the source order the readers
  restore (bucket parts carry the source ordinal); duplicates keep their
  first occurrence, and `max_patients` is applied last. A capped cohort is
  the same on flat, sharded and bucket installations of one source.
- **Legacy buckets without the source ordinal.** These cannot state their
  source order. Their IDs are now sorted by identifier, and the listing says
  `identifier_order`. The full ID set is unchanged, but a **capped** cohort
  from such a bucket can differ from the one an earlier version took in
  physical file order.

The G1 benchmark cohorts are not affected: they take the full ID set with no
cap, sort it and draw a seeded sample, so discovery order never enters them.
## 2026-11-07 — a formal run never reads an uninstalled declared table as empty unless the root declares it absent [lead-r13, r13prov]

**What changed.** No extracted value changes. The formal-run receipt
(`tools/formal_run_receipt.py`) now copies each database's
`storage_unavailable` list from the native manifest (declared tables read as
empty because no physical source exists, delta17w), an empty list included.
A non-empty list refuses the receipt (`storage_unavailable_in_formal_run`,
naming the tables and their recorded causes) unless every table is excused by
the run's `REQUIRED_LAYOUT.json` `declared_absent` allowlist ({db, table,
reason, evidence, readers: 0}); each excused record carries its entry. A
run's allowlist may hold only entries of the user-approved list sealed with
the tool (`tools/formal_declared_absent.json`: MIIV `demo` and AUMC `vital`,
ricu module-output names declared as tables; CareVue `datetimeevents`, a view
omission; all unread), else `declared_absent_not_approved`. HiRID `ordinal`
and `variables` are present (configured-name lookup) and never allowlisted.
Ordinary (non-formal) extractions still record the list and do not refuse.

A formal run executes only staged copies of the sealed tool set
(`tools/formal/FORMAL_TOOLS.json`: the wrapper `bench7v3f.sh`, the boot
`formal_boot.py`, the drivers `bench_local.py` and `inputs_bench_local.py`,
`memgate.py`, the receipt tool and its allowlist). The wrapper copies each by
content from the sealed commit into the run's read-only `.formal_tools`,
checks it against the manifest before anything runs, and runs every Python
step under the boot (`python -I -S -P`, the import path cut to stdlib first,
then the staged tools, the clone's src and the named site-packages; any
module from elsewhere is exit 97). The receipt refuses unless the staged set
equals the seal and is unchanged (`formal_tool_script_mismatch`,
`formal_tools_dir_unexpected`) and every step's import origins are clean
(`formal_import_origin_mismatch`); a refused receipt makes the run invalid
(`RUN_INVALID`, non-zero exit). `REQUIRED_LAYOUT.json` and the
approved allowlist refuse a duplicate key at any level
(`receipt_input_duplicate_key`), and their db/table names are deduplicated by
casefold.

## 2026-11-06 — the DuckDB and pandas load paths publish the same rows [lead-r13, `f486570e2`]

**What changed.** A concept loaded through DuckDB hourly aggregation now
publishes byte-identical rows, values and dtypes to the same concept loaded
through `load_table` (parity census: `tools/duckdb_raw_parity_census.py`).

- **Episode window before the hour floor.** DuckDB floored each event to its
  hour and the ICU-episode clip then judged the hour, so the hour containing
  discharge + 24 h kept events up to 59 minutes past the bound. Every DuckDB
  entry point now filters the raw event hour against the window first, and
  the window has one owner (`ConceptResolver._icu_episode_window`) shared
  with the pandas clip.
- **Hourly sums are not bounded twice.** ricu bounds each value, then sums;
  the DuckDB path bounded the hourly total again, dropping hours whose
  in-bound records add up past the maximum (eICU urine above 5000 mL from
  several in-bound Foley records). The MIIV/MIMIC signed urine sum keeps its
  documented post-sum bound (`SIGNED_SUM_THEN_BOUNDS_V1`).
- **Integer sums are float64** on both paths (MIIV integer urine values).
- **Failures are typed.** A failed hourly aggregation
  (`interval_aggregation_failed`), a failed DuckDB wide or batch read, and a
  failed episode-bound read (`icu_episode_window`) stop the extraction;
  before, they fell back to keep-first rows, a raw re-read, or an unclipped
  frame.
- **Batch sums.** The wide and long batch loaders sum and average with the
  same order-independent exact sum as the single-concept path. The wide-table
  single-column route maps `mean` to the exact `AVG` collapse (`691e24f3e`);
  it had used DuckDB's floating mean.
- **HiRID same-time duplicates** (`neut`, segmented + band) keep the latest
  entry, then the value; before, input row order decided.
- **MIMIC numeric clip** reads its own stay bounds; it used the shared
  icustays cache, which could hold only `intime` and then widened the clip
  to the 366-day fallback.
- **Multi-source pooling.** A regex source (`rgx_itm`) counts as a numeric
  source in the pooling decision, so a concept with a regex source and
  another numeric source pools raw values into one hourly median, as ricu
  does (eICU `etco2`: respiratory charting plus the monitor column). Before,
  each source was pre-aggregated and the per-source medians were averaged.
- **Batch rows need a value.** The wide and long batch loaders no longer
  publish hours where none of the requested concepts has a value.
- **A failed batch read is a failure.** The wide and long batch pre-loads
  re-read each concept on the per-concept path after any error; they now
  stop with a typed error (an absent table still takes the per-concept
  path, which reports it).

**Errata (demo counts versus `1962535eb`).** eICU demo: urine loses 37 hours
past the episode bound, regains 5 hours whose in-bound records total more
than 5000 mL, and changes 1 hourly total; 180 lab and vital hours past the
episode bound leave 40 concepts (at most 10 per concept); 25 `etco2` (and
`etco2_raw`) hours change to the pooled median; `co`, `icp`, `pap_*` and
`pawp` drop 116,000–138,000 rows that carried no value (their values are
unchanged apart from one `co` hour past the bound). MIMIC-IV demo: `cl`, `k`
and `na` each lose fewer than 10 hours past the bound. Parity census after
the change: eICU 78 of 78 and MIMIC-IV 113 of 113 DuckDB-routed concepts
byte-identical to the pandas path.

## 2026-11-06 — Sepsis-3 counts unscored SOFA-2 hours as 0 in every execution mode [lead-r13, `c58852fb9`]

**What changed.** The Sepsis-3 modules (`sepsis3_sofa2`, `sepsis3_sofa1`)
always derive from the published SOFA score modules. They read the
published files first, then the group's own outputs; otherwise the module
owner extracts the score modules into a private staging folder. They are never
recomputed. A missing or failed dependency raises `SpecialDependencyError`
(`sepsis_dependency_module_failed`, `sepsis_dependency_output_missing`,
`sepsis_dependency_manifest_missing`, `sepsis_special_cohort_missing`).
One rule, `sofa2_total_for_sepsis_delta`, sets the SOFA-2 total for both the
extraction path and the concept callback.

**Why.** The one-shot path, used whenever outputs were not streamed and the
score modules were not yet published (the in-process scoring group),
recomputed SOFA-2 through `load_concepts`. The merged frame had no row at all
for hours where no SOFA-2 component had a value, so those hours were missing
instead of scored 0 as in ricu. That raised the baseline before suspected
infection, and onsets moved later or disappeared. `8c948c740` had fixed hours
that were present but empty, not hours that were absent. On the p9b MIMIC-III
CareVue sample, `sepsis3_sofa2` had 928 rows in this mode and 929 when
streamed. A hand check of the two stays involved confirmed the streamed result.
`sepsis3_sofa1` showed no difference on that sample.

**SICdb.** The concept callback used to keep SICdb's partial SOFA-2 total and
could produce Sepsis-3 rows. It now gives an empty total and no rows, matching
extraction; the formal SICdb export already had 0 rows.

**Formal exports.** The formal v6 exports ran this one-shot path for every
database: `sepsis3_sofa2` rows AUMC 5,178, MIIV 42,368, eICU 24,569, HiRID 0,
SICdb 0. No `2786ea872` receipts were found; its code selects the same path.

**Errata.** `sepsis3_sofa2` and `sepsis3_sofa1` rows changed versus
`2786ea872`, per database (counts of 10 or more rounded to tens): filled after
the formal run, in each database's formal `RUN_RECEIPT`. Samples: no Sepsis-3
row change attributable to this commit (MIIV, MIMIC-III, AUMC and SICdb
byte-identical to `586a93a29`).

## 2026-11-06 — HiRID values no longer depend on the batch (no hourly pre-aggregation) [lead-r13, `20c71d62e`]

**What changed.** The raw loader no longer pre-aggregates HiRID frames to
hourly medians. The old step ran when a loaded frame held more than 1,000 rows
and the median time gap across all patients' rows was under half the
interval. Whether it ran therefore depended on which stays shared a batch: a
stay loaded alone kept its raw rows, but in a full batch it was collapsed. It
also applied to raw (`aggregator=False`) and static (`id_tbl`) loads, and it
aggregated before the concept bounds. Values are now aggregated once, after
bounds, in the shared hourly owner, as in ricu.

**Why.** ricu takes a stay's weight as the median of all in-bound raw
measurements. The collapsed frame moved that median: on the p9b sample, 7
weight rows of 2 stays became 5, and their weight moved by up to 2.4%. Every
per-kg drug rate derived from it moved too. The formal v6 and `2786ea872`
HiRID extractions ran one batch over all stays, so they carry the collapsed
values.

**Affected (HiRID only).** `dobu_rate`, `epi_rate`, `norepi_rate`,
`propofol_rate` (`hirid_rate_kg`); `norepi_equiv` and the `*60` concepts;
`weight`, `height` and `bmi`; SOFA cardiovascular and the scores and
sepsis definitions derived from it.

**Errata.** Changed cells and stays per concept versus `2786ea872` (counts of
10 or more rounded to tens): filled after the formal run, in the HiRID formal
`RUN_RECEIPT`. p9b sample: 7 weight rows of 2 stays became 5 under the old
step, weight moved by up to 2.4%.

## 2026-11-06 — values stay float64; decimal thresholds are decided with a tolerance [lead-r13, `206439895`, `eae58e67b`]

**What changed.** Concept values are no longer down-cast to float32 on load
or after aggregation; every value column stays float64. Every comparison of
an arithmetic-derived quantity (a difference, ratio, product, rate or window
length) with a decimal clinical threshold goes through
`easyicu.utils.thresholds` (`ge`, `gt`, `le`, `lt`), which treats a value
within `1e-6 × max(1, |threshold|)` of the threshold as equal: `ge`/`le`
include an exact boundary and `gt`/`lt` exclude it. Missing values behave as
before (NaN compares False; nullable columns keep `<NA>`).

**Why.** Binary floating point puts an exact decimal boundary a few ulps to
either side: `1.1 + 0.3` is `1.4000000000000001` and `0.8 × 1.5` is
`1.2000000000000002`, so a creatinine of 1.4 after 1.1, or 1.2 against a
baseline of 0.8, was not KDIGO stage 1. Over all 0.1 mg/dL creatinine pairs
from 0.1 to 14.9 the plain operators were wrong for 29 (+0.3) and 17 (×1.5,
×3) pairs in float64 and 55/20/20 in float32; with the tolerance, none in
either. Results therefore no longer depend on the load precision.

**Where.** KDIGO creatinine and urine output; the AKI database profiles at
their native operators (SICdb strict `>`, AUMC ratio `> 3`); SOFA-1 and
SOFA-2 respiratory, liver, cardiovascular and renal components; circEWS drug
levels; urine coverage windows and the 12 h record gap; the ventilation
episode gap (8 h); outcome horizons (days); CVP plausibility; persistent
critical illness (`los_icu ≥ 10`); SIRS `pco2 < 32`; the RRT creatinine
gate (`> 1.2`), the public `sofa2_liver` callback, the MIMIC-III AKI-profile
creatinine window (−6 h to 162 h) and the AUMC death-after-discharge window
(< 72 h) (`e04b63235`). The SOFA-2 gap grid, which carried the source
assessment time in float32, is float64 too (`9aed79a4b`). Full site list:
lead-r13 threshold audit (groups A–G and I).

**Zero comparisons now carry the tolerance.** Four "no urine" tests compared
a derived value with zero: the MIMIC-III native urine staging and the SOFA-2
renal component (`== 0`), and SOFA-2 and KDIGO anuria (KDIGO was
`<= 1e-9`). They now use `le(x, 0)`, which counts a derived value up to 1e-6
as zero. Below 1e-6 mL/kg/h a rate can only be float noise: charted urine has
at least 1 mL resolution, so the smallest real rate (one 1 mL record over
24 h at 300 kg) is 1.4e-4 mL/kg/h. This is a definition change at the zero
boundary, recorded here and in the threshold audit (D1).

**Hourly sums in a canonical order (`1962535eb`).** Sums and means are
computed with an order-independent exact sum, so batch size, thread count
and load path can no longer move the last bit. On the demos this moves
`total_input_ml` by 1 ulp in 22 (eICU) and 578 (MIIV) cells and
`norepi_equiv` in 10 and 17 cells; fluid balances that inherit them move by
at most 4.6e-13 (eICU) and 7.3e-12 (MIIV) absolute.

**Errata.** Float64 with the tolerance is the correct value. Stays whose
KDIGO stage, AKI occurrence, SOFA components or Sepsis-3 changed versus
v6 (`97f508c6`) and `2786ea872`, per database: filled after the formal run,
in each database's formal `RUN_RECEIPT`. Measured so far: MIMIC-IV `urine24`
+35 stay-hours in 1 stay (`d14e628ba` section below); `1962535eb` moves
`total_input_ml` by 1 ulp in 22 (eICU demo) and 578 (MIIV demo) cells.

## 2026-11-06 — eICU intake rates: the largest same-time rate owns the segment [lead-r13, `1962535eb`; pinned by `43cbe4aca`]

**Rule.** eICU `intakeoutput` rows labelled as a rate (`mL/hr`) are integrated
from their offset to the next record of the same stay and channel (`cellpath`),
at most six hours. When one channel has two or more different rates at the same
offset, the records are now ordered by (stay, channel, offset, rate) with a
stable sort. The **largest** rate owns the segment to the next record. The
smaller same-time rates get duration 0 and add no volume. A same-time 0 does
not stop a larger rate.

**Rationale.** Only one of the same-time records can own the following
segment. Before `1962535eb` the sort key ended at the offset, so the record the
loader delivered last owned it. That record depends on batch size, bucket
layout and thread count, so `total_input_ml` (and the fluid balances built on
it) could change with how the extraction was split. A total order on the value
makes the result layout-independent. The rule takes the largest rate and
does not sum same-time rates: those are alternative entries for one channel,
not separate infusions. This is a definition change accepted in review (Codex
delta2 UNEXPECTED_CHANGE systemic_intake: recorded here, not reverted).

**Impact.** None measured:
- **eICU demo (v2.0.1):** after deduplication its `intakeoutput` has 0
  rate-labelled systemic rows. Hourly intake is identical under the old and
  new keys: 60,510 stay-hours, 0 differing, 0 stays affected.
- **eICU 3,000-stay server sample:** 0 rate-labelled rows; 95,864 stay-hours,
  0 differing.
- **Full eICU (180,855 stays):** 6,192 rate-labelled rows in 75 stays, but
  0 same-time groups with conflicting rates. 6,676,112 stay-hours, 0
  differing.

Under the old key, reversing the input order changed 0 stay-hours on this
data. The rule matters only for a source that charts different rates for one
channel at the same minute.

**Pinned by** `tests/core/test_eicu_rate_same_time_tie_rule.py`:
- the largest rate wins in every input order;
- the rule applies per channel and per stay;
- a same-time zero does not stop a larger rate.

Four of its six cases fail under the old key.

## 2026-11-06 — creatinine, bilirubin and urea use exact SI factors [lead-r13, `c747d1900`] (dictionary reseal)

**What changed.** AUMC and HiRID creatinine (µmol/L → mg/dL) is multiplied by
1/88.4 (was ricu's 0.011309 for AUMC, 0.011312 for HiRID); bilirubin and
direct bilirubin by 1/17.1 (was 0.058467); urea (mmol/L → BUN mg/dL) by 2.802
(= 28.02/10, was 2.8); SICdb urea (mg/dL → BUN mg/dL) by 28.02/60.06 (was
0.467). The community sources (jinhua, zhejiang_eicu, zigong) follow.

**Why.** ricu's rounded factors bias the converted value by about 1e-4,
beyond the threshold tolerance: 106.08 µmol/L became 1.19966 mg/dL instead
of 1.2, 442 µmol/L 4.9986 instead of 5.0, 34.2 µmol/L 1.99957 instead of
2.0, so SOFA classed them one level low. Values that change class on their
recorded precision: creatinine 442 µmol/L (SOFA-1 renal 3 → 4; AUMC, HiRID),
HiRID creatinine 176.8, 309.4, 353.6 µmol/L, and bilirubin 34.2, 102.6,
205.2 µmol/L (SOFA-1 liver). All other converted values shift by at most
1e-3 relative. Deviation from ricu, recorded in [ricu_deviations.md](ricu_deviations.md).

**Errata.** AUMC and HiRID stays with a changed SOFA renal or liver
component versus v6 and `2786ea872`: filled after the formal run, in the AUMC
and HiRID formal `RUN_RECEIPT`s.

## 2026-11-06 — SICdb 1.0.8 is the default release [lead-r13, `130ad381a`, `0a64917e7`, `ec2f10a6f`, `d6f89bee9`] (dictionary reseal)

**What changed.** SICdb 1.0.8 is read by default; 1.0.6 directories are still
found and the release is detected from the schema. Hospital discharge types
are read by their `d_references` label (1.0.6: 2026 Survived / 2028 Deceased;
1.0.8: 3129–3134, death 3130 "Sterbefall"), never by number. An empty
survivor follow-up category (ESOT, empty for every 1.0.8 survivor) is
rebuilt from the admission year (2013–2020: one year; 2021: six months;
any other or missing year: unknown, so every horizon and the follow-up are
NA, flagged and warned), flagged assumption-based; `TimeOfStay` is taken as published. RASS (3123)
and O₂ flow (3144) are mapped for SICdb.

Survival is a whitelist of `d_references` labels (`443b7a233`): a discharge
type whose label is neither a known death nor a known survival label (empty,
renamed or unknown) is unknown, warned (`sic_discharge_label_unknown`), and
gets no follow-up or horizon. A case with an empty discharge type is not
"unknown label"; when it has no recorded death its follow-up category is
rebuilt like a survivor's (1.0.8: 49 such cases), disclosed here. A recorded
death with an empty follow-up category also gets the category bound from its
admission year (`b0c995204`), so its 365-day horizon stays capped as in
1.0.6. The official-source registry default moved from `/2` to `/3` (the
1.0.8 DOI); receipts record `registry_version` accordingly.

**Why.** 1.0.8 renumbered the discharge types and left ESOT empty for
survivors; with the 1.0.6 codes every 1.0.8 outcome was unknown. Details and
evidence: [ricu_deviations.md](ricu_deviations.md), SICdb 1.0.8 row.

**Unknown dispositions and unknown-year deaths (`e21d6d8d9`, `385abf174`).**
A non-empty discharge code that is not a known death or survival code is an
unknown disposition, including a code with no `d_references` row at all
(before, only codes whose reference row had a blank or unknown label counted,
so an unregistered code read as alive and got follow-up). Empty codes are
unchanged. An empty follow-up category whose admission year is outside
2013–2021 now makes every 28/90/365-day horizon and follow-up time NA and
flagged (`followup_category_unknown`, `mort_<h>_assumption_based`) for
recorded deaths as well as survivors; the death itself and `days_to_death`
are kept. This is a selection-bias rule: an observed death within the horizon
is still NA when the follow-up category is unknown, because keeping deaths
while survivors of the same category go NA would inflate mortality among
those stays. Survivors with an unregistered or unknown-label code
(`followup_disposition_unknown`, new stay column) are NA and now flagged too,
and they never make the outcome module refuse, even when they are every
survivor in the extraction (`385abf174`). The pinned test
`tests/core/test_a_mortality_horizon_needs_its_survivors_followed.py`
`::test_a_survivor_with_followup_keeps_the_horizon` is renamed
`::test_only_a_known_followup_category_reaches_a_horizon`, and its expectation
changed: its day-5 death with an unknown category was 28-day mortality True
and is now NA, flagged. Impact: 0 of the 3,000 sample stays,
0 of 27,350 (SICdb 1.0.8 full) and 0 of 27,386 (SICdb 1.0.6 full) stays
change.

**Errata.** On the same 1.0.6 data, baseline and lead-r13 agree on 28/90/365-day
mortality, follow-up and assumption flags (1.0.6 empty categories are rebuilt
too; no value changes). Across releases, on the cases common to 1.0.6 and
1.0.8 the values are not all equal: `mort_28d`/`mort_90d` do not differ,
`mort_365d` differs on <10 cases before `b0c995204` (the count on the sealed
SHA is recorded in the SICdb formal `RUN_RECEIPT`); `followup_days` for
28/90/365 days differs on 25/25/26 cases, because 1.0.8 changed
`TimeOfStay` (taken as published) and a case without a death time ends at its
stay end; the assumption flags differ on 22,229/22,229/8,335 cases, because
every 1.0.8 survivor's category is rebuilt.

## 2026-11-06 — conversion follows symlinked source folders and never converts nothing silently [lead-r13, `316bceeca`, `53064634a`]

Conversion only; extracted values do not change. Source folders linked from
another drive (`hosp -> /Volumes/drive/hosp`) were not walked, so the
converter found no CSV, wrote an empty manifest and reported success. Links
are now followed, and each real folder is visited once, so a link cycle ends.
A folder with no CSV and no converted Parquet raises
`conversion_no_source_files` (usually a broken link, an unmounted drive or the
wrong folder). A converted folder whose CSVs were removed is left alone, and
its conversion manifest is kept. An empty manifest would disown every
converted table. If that folder also has no manifest, the converter warns
`conversion_manifest_missing_rebuild_required`: restore or link the CSVs and
convert again to write it. Until then the loader reads the tables with its
recorded `table_scan_unmanifested` fallback.

## 2026-11-06 — urine receipt hours sit on the millisecond grid [lead-r13, `0cf09721d`]

**What changed.** Urine availability, chart and first-record hours are rounded
to the millisecond where the SQL and pandas load paths join.

**Why.** The two paths add the same second clocks in a different order and
published `*_available_at` hours 1e-14 h apart (float32 had hidden it).
Source clocks are whole seconds (AUMC milliseconds), so nothing is lost and
every load path publishes identical bytes.

## 2026-11-06 — urine24 keeps an exact 12 h record gap on every path [lead-r13, `d14e628ba`]

Deviation from ricu, by ruling. ricu 0.6.3 `urine24` fills the hourly grid
(`fill_gaps`) and slides 24 h; its `urine_sum` is NA below `min_steps`
(default `min_win` 12 h) and otherwise `sum(x, na.rm = TRUE) * step_factor /
length(x)`, so an uncharted hour counts as 0 and there is no gap limit. Round
4 ruled otherwise (R4-001, `ade4802d7`, 2026-11-04; extended to KDIGO and
SOFA-2 by RU-01/02/09): an uncharted hour is missing, a record is spread back
to the previous one over at most 12 h, and `urine24` needs 18 covered hours,
scaled by 24 / covered hours. v0.1.x and v6 predate this rule.

Correction (R5 urine chain below): `urine24` requires 24 h coverage; `urine24_est` covers 18 to <24 h, scaled by 24/covered, and is the `sofa_renal` fallback; 12 h is the maximum record gap.

`ade4802d7` compared the gap in whole hour cells. `1f7e11164` (2026-11-04, in
`2786ea872` and r12) added the raw record gap in float hours, so that a
multi-record hour does not create a false gap. The record gap is a difference
of float hours (hour bin plus a sub-hour lag), so a gap of exactly 12 h comes
out as 12.000000000000007 or 11.99999999999999 depending on the lag.
`collection_intervals` (HiRID) has allowed 1e-6 h for this since `1a3b6ea76`.
The hourly-grid path used by every other database compared without it, so an
exact 12 h gap was a break or not by float noise. The DuckDB aggregation path
also stored the urine lag receipts as float32, which moved
`*_available_at` by up to 3e-5 h against the raw path and decided one such gap
the other way. Both paths now keep the receipts in float64 and use the
threshold helper, whose tolerance at 12 h is 12e-6 h (1e-6 × 12). Source clocks are whole seconds, so a real excess (≥ 1 s)
is still a break.

Hand check (MIMIC-IV sample, one stay, from raw `outputevents`): records
12 h 0 min 0 s apart in `charttime`; EasyICU's rule (gap ≤ 12 h kept) keeps the
24 h windows that span it; the float64 raw path dropped 35 hourly values, the
float32 DuckDB path kept them. Both now keep them.

**Errata.** Stays and hours with changed `urine24`, SOFA renal and total
flips and KDIGO stage changes, per database, full cohort, against
`2786ea872`: filled after the formal run, in each database's formal
`RUN_RECEIPT`. Measured: the MIMIC-IV hand-checked stay above (35 hourly
values).

## 2026-11-06 — vaso60 expands only rows that carry an infusion id [lead-r13, `cc20f06a3`]

ricu 0.6.3 expands each infusion once, in its item callback:
`mimic_rate_cv` is `expand_intervals(x, c(val_var, unit_var), grp_var)` per
CareVue `linkorderid`, `mimic_rate_mv` expands MetaVision rows from start to
`endtime`, and `hirid_rate_kg` expands per HiRID infusion. `vaso60` itself
(non-equi join of the rate rows onto the merged duration ranges,
`change_interval`, `aggregate(res, "max")`) carries nothing forward.
EasyICU's `vaso60` repeats the per-infusion minute expansion for rows that
come with an infusion id (`infusionid`, `orderid` or `linkorderid`). It
decided this from the column, not the row: MIMIC-III's MetaVision rate source
keeps `linkorderid` only while it has no rows, so a batch without MetaVision
rows handed CareVue rows (already expanded by `mimic_rate_cv`) an all-NA
`linkorderid` and expanded them a second time, as one null-id infusion. The
same stays in a batch that held MetaVision rows were not expanded again, so
the MIMIC-III result depended on batch composition (3,000-stay sample, batch
1,000 vs one shot: `epi60` in 16 stays, SOFA cardiovascular in 2). A row is
now expanded only when it has an infusion id. On the CareVue-only view the
second expansion of already hourly rows changed nothing: the 3,000-stay
CareVue sample is byte-identical before and after the fix (20 of 20 module
files); full view below.

**Errata.** Affected: full MIMIC-III exports with a batch that holds CareVue
but no MetaVision rows (`2786ea872`, r12, batched). A batch holding MetaVision
rows is unaffected, and on the CareVue-only view the extra expansion changed
nothing (3,000-stay CareVue sample byte-identical). Against v6 CareVue
(`97f508c6`): the paper side's line-by-line check (FLIP_CHECK), not counted
here. CareVue full view
(37,776 stays) and full MIMIC-III with MetaVision, against `2786ea872`
(stays and hours with a changed vasopressor 60-min rate, by magnitude; SOFA
cardiovascular and total flips; Sepsis-3 onset changes): filled after the
formal run, in the MIMIC-III and CareVue formal `RUN_RECEIPT`s.

## 2026-11-06 — a table stored as several files is read whole [lead-r13, `92d1876ed`]

A lead-r13 candidate regression, never in a release: since `3c7619188` the
storage policy resolved a table configured as several files (MIMIC-IV
`labevents/1..10.parquet`, `chartevents/1..30.parquet`) to its first file, so
DuckDB aggregations read one chunk. On a 3,000-stay MIMIC-IV sample most lab
concepts came back empty (potassium in 0 instead of 2,970 stays) without an
error; chartevents was affected only on a root without a chartevents bucket.
`2786ea872`, r12 and v6 are not affected. A multi-file table now resolves to
its directory, as `load_table` always did.

Every flat scan is now checked against the table's whole visible on-disk
inventory (files and Parquet footer row counts); a subset fails the load with
`TableScanError` (`table_scan_incomplete`). Bucket layouts keep their manifest
inventory check. The registry's file list (ricu's CSV-era chunk names) and
`num_rows` (MIMIC-IV 2.x) describe no particular installation and are not used
as the inventory.

## 2026-11-06 — Sepsis-3 (SOFA-2) reads unscored hours as 0 on every path [lead-r13, `8c948c740`]

ricu 0.6.3 `sofa_score()` fills the hourly grid (`fill_gaps`), takes the
24 h worst value (`slide`) and sums the available components
(`rowSums(.SD, na.rm = TRUE)`), so an hour without any component scores 0;
`sep3()` compares against the running minimum (`delta_cummin`) over
[suspected infection − 48 h, + 24 h] (`si_lwr`, `si_upr`).
EasyICU's published `sofa2_score` total follows this. `sep3_sofa2` read that
total when SOFA-2 had been published by an earlier worker (streamed or
separately batched exports), but read the concept, where such hours are
missing, when both modules shared one worker. A stay whose look-back reached
unscored hours could then get a later onset or none. The callback now reads
unscored hours as 0 on both paths. SOFA-1 Sepsis-3 was not affected.

**Errata** (re-derived from each export's own published SOFA-2 total):
r12 full MIMIC-IV 0 of 42,364 onsets changed; v6 AUMCdb <10 of 5,178 changed
(1-24 h, all earlier after the fix); v6 HiRID has no suspected infection.
`2786ea872` full: filled after the formal run, in each database's formal
`RUN_RECEIPT`.

## 2026-11-06 — SICdb death times are not realigned per batch [lead-r13, `9764fb7e9`]

Pre-existing (also in `2786ea872`, r12 and v6). SICdb death time is
`(OffsetOfDeath − ICUOffset) / 3600` hours from ICU admission, floored to the
hour: ricu 0.6.3 `data-sources.json` makes `ICUOffset` the start of the SICdb
ICU stay and lists `OffsetOfDeath` among the `cases` time variables, and
`load_difftime.sic_tbl` re-bases those second offsets to that start. ricu has
no SICdb item for `death` itself. The SICdb alignment fallback treated any
undeclared time column whose batch maximum exceeded 5,000 as raw seconds and
subtracted `ICUOffset` again, so every death in a batch holding one late
registry death moved earlier by its ICU offset. `sic_death` now declares its
column as ICU-relative hours.

**Errata.** v6 and r12 full SICdb: 2,089 of 2,107 registry deaths had an early
`death_time` (median 180 h early; 1-24 h 276, 1-7 d 731, 7-30 d 792,
> 30 d 290). Derived columns (`mort_28d`/`90d`/`365d`, `followup_days`):
filled after the formal run, in the SICdb formal `RUN_RECEIPT`.

## 2026-11-06 — HiRID death and length-of-stay timing skip the full sort [lead-r13, `30088a639`]

The order-restoring read of `observations` sorted the whole table before the
cohort filter (161 s and 21 GiB for one stay). These readers take the per-stay
maximum, which does not depend on order, so they now read unordered (0.6 s,
0.3 GiB). No value change.

## 2026-11-05 — id_tbl concepts keep every row of the stay [lead-r13, `bae85e40f`]

Static (id_tbl) concepts such as weight and height are now aggregated over all
rows of the stay, as ricu does; they are no longer cut to the ICU episode
window [-24 h, LOS + 24 h]. Time-series concepts keep the window. The
aggregation rule itself is unchanged: the per-stay median of the bounded
rows, as in ricu.

Full cohorts, final lead-r13 against `2786ea872` (identical against the r12
tip `088501402`); counts 1-9 are shown as <10:

| Database | Concept | Stays gaining a value | Stays with a changed value (<1 / 1-5 / 5-20 / >=20) | Cause |
|---|---|---|---|---|
| MIMIC-IV | weight | 0 | <10 (<10 / 0 / 0 / <10) | read-column fix |
| MIMIC-IV | height | 0 | 0 | — |
| eICU | weight | 256 | 2,091 (1,092 / 843 / 143 / 13) | no ICU window for id_tbl |
| eICU | height | 0 | 0 | — |
| MIMIC-III (directories) | weight | 142 | <10 (0 / <10 / 0 / 0) | read-column fix |
| MIMIC-III (directories) | height | 0 | 0 | — |
| HiRID, AUMCdb, SICdb | weight, height | 0 | 0 | — |

No stay lost a value. Splitting through the windowed r13 build (`110b37ea5`):
the read-column fix alone gives the MIMIC-IV and MIMIC-III rows above, and
the window removal alone gives the eICU row (eICU id_tbl concepts always took
the windowed raw path before). The windowed build had dropped 1,681 MIMIC-IV
heights and 119 weights; the no-window rule restores exactly those.

Not changed, listed separately: id_tbl output can still hold values outside
the concept bounds where a stay has only such rows (for example MIMIC-IV
weight above 500 kg: 14 stays; SICdb weight below 1 kg: 33 stays). ricu
applies the bounds before the median too; this predates lead-r13.

**Errata.**
1. Before lead-r13 the single-file layout cut id_tbl rows to the ICU window
   while directory and bucket layouts did not, so the same source could give
   different weight/height by layout (eICU was windowed in every layout).
2. The v6 CareVue export (`97f508c6`, single-file view) was cut to the
   window too, but the #641 view holds no weight or height row outside it
   (0 of 1,842,168 weight and 0 of 168,127 height chartevents rows), so v6
   lost nothing: final lead-r13, `2786ea872`, r12 and the v6 run641 export
   agree on all 37,776 view stays (25,200 weights, 17,068 heights; 0 gained,
   lost or changed). Aggregation uses only rows inside the view: the view's
   MetaVision `inputevents_mv` has no `icustay_id` and contributes no weight,
   and no stay outside the view is read.

## 2026-11-05 — one load path for every Parquet table: follow-ups [lead-r13, `397853b79`, `4c4090923`, `7c3e292a5`, `f96f9e122`, `aa79c777a`, `83d26bc0e`]

No value changes where nothing failed; the full-cohort exports are
byte-identical across layouts, engine threads and the no-perf build.

- An all-empty concept keeps its time axis; `circ_failure` treats an empty
  lactate or MAP as absent data instead of `circ_failure_load_failed`. Empty
  optional drug streams still stay outside the evidence (graded levels
  unchanged).
- MIMIC-III hospital tables joined to ICU stays cast the event time, so a
  CSV-converted string `charttime` no longer fails the join.
- The MIMIC alignment helper column `intime` no longer leaks into concept
  output.
- New failure codes: `mimic_age_intime_load_failed` (the shipped MIMIC-III
  age path made every age missing when ICU admission times could not load;
  this never triggered in 2786, r12, r13 or the v6 CareVue export: age is
  complete for all 61,532 and 37,776 stays), `vasopressor_weight_load_failed`,
  `rrt_dependency_load_failed`, `raw_concept_load_failed` (`0532e9a30`).
- An absent eICU optional table is `MissingTableSourceError`; any other
  `KeyError` raises `eicu_optional_channel_read_failed`.
- Only a source aggregated by DuckDB supplies the time axis of an all-empty
  concept (`f96f9e122`); a raw source's untyped `datetime` column no longer
  stands in for it.
- A storage resolver error fails the load instead of silently switching it to
  the raw path (`aa79c777a`).
- A module worker killed for memory is retried with half its batch, down to a
  single stay, and the retry is logged (`stream_batch_oom_retry`) and recorded
  in `stream_retry_history`. (Since `2e51a0bb1`, only typed memory evidence
  counts as a memory failure; see the 2026-11-06 out-of-memory entry.) A one-shot the planner chose from a stale profile
  retries streamed from half the cohort when the caller has an output
  directory and allows streaming (`83d26bc0e`). eICU medications needed this:
  since `089701e34` its single-file tables take DuckDB without the table
  cache, and the one-shot measured at `486bb169` (11.2 GiB) no longer fits
  14 GiB.
- Dictionary (sealed): the MIMIC-III and MIMIC-III demo `other_output_ml`
  lists named 229413/229414 (Chest Tube #3/#4), which exist only in MIMIC-IV
  (MIMIC-III v1.4 ends at itemid 228647; 0 of 4,349,218 MIMIC-III
  outputevents rows). Removed; no value change.

## 2026-11-05 — results no longer depend on the storage layout [lead-r13, class a; `245e22dbc`, `c6fa1e4be`, `089701e34`]

The same source could give different values as a single parquet file, a flat
directory or a bucket cache. Every database with directory or bucketed tables
was affected; the counts below are from the CareVue 3,000-stay sample, and
full-cohort counts per database follow in this entry once the lead-r13 full
runs finish.

- **id_tbl weight and height.** A DuckDB fast path, used only for directory
  and bucketed tables, read the string `value` column instead of the table's
  `val_var` (`valuenum` on MIMIC chartevents), so rows carrying only
  `valuenum` were dropped. It also took the per-stay median before the concept
  bounds. Affected: MIMIC-IV weight; MIMIC-III weight and height read from a
  directory layout. eICU weight was not affected (the missing `value` column
  failed the fast path, which then fell back to the raw path). HiRID
  weight/height, AUMC weight and MIMIC-IV height read the right column; they
  differ only where a stay has an out-of-bounds value. `245e22dbc` fixed the
  column and `c6fa1e4be` removes the fast path: id_tbl concepts always take the
  raw path. CareVue sample, bucketed vs single-file: 12 stays had lost their
  weight, <10 their height, and <10 stays lost per-kg norepinephrine rows.
  The v6 CareVue export (`97f508c6`) read a single file and was not affected
  by the column error.
- **Path and cache by layout.** A single parquet file took the raw pandas path
  (float64) and a per-patient table cache, while directories and buckets took
  DuckDB (float32). Derived columns (shock indices, white-cell ratios, P/F,
  driving pressure, fluid balance, eGFR) differed in the last float32 digit,
  and with the cache a later concept on the same table bypassed DuckDB (AUMC
  differential counts). `089701e34` chooses the path and the cache by whether
  the table is parquet-backed, whatever its layout. The cache also no longer
  holds whole patient batches of a single-file chartevents, which ran the
  CareVue single-file view out of memory at 14 GiB.
- Tests: every dictionary source on a bucketed table, with values only in its
  own value column, gives the same concept output and byte-identical module
  exports in the single-file, directory and bucket layouts.

## 2026-11-05 — swallowed failures now fail loudly [lead-r13, `55dc5b853`]

Callbacks and loaders that caught an exception and published a whole batch as
NA (or an empty frame) now raise with a reason code; a stay that truly has no
data keeps its documented NA rule. No value changes where nothing failed.
Codes: `hirid_rate_kg_weight_load_failed`, `sic_rate_kg_weight_load_failed`,
`wbc_ratio_calculation_failed`, `vent_mode_map_unavailable`,
`callback_concept_load_failed`, `urine24_urine_load_failed`,
`concept_component_merge_failed`, `sub_concept_load_failed`,
`eicu_optional_channel_read_failed`, `sicdb_cvp_arterial_reference_read_failed`,
`circ_failure_dependency_load_failed`, `aumc_rate_units_expand_failed`,
`renal_aki_bundle_load_failed`, `circ_failure_load_failed`,
`comorbidity_load_failed`, `outcomes_load_failed`, `microbiology_load_failed`,
`special_concept_merge_failed`, `sepsis_dependency_load_failed`,
`hospital_table_hadm_mapping_failed`, `hospital_table_stay_id_fill_failed`,
`mimic3_chartevents_csv_read_failed`, `partitioned_read_failed`. The sepsis
dependency load no longer retries SOFA-2 after a failure. This layer does not
re-raise: a failed SOFA-2 dependency is written to the structured failure
ledger (`sepsis_dependency_load_failed`) and the module returns an empty
result.

- `circ_failure` asked for `levo_rate` and `theo_rate`, which are not in the
  dictionary; the old per-concept fallback hid that. Optional drugs absent
  from the dictionary are now skipped (`710538306`), and a stay without a
  boolean drug record (HiRID milrinone) is filled with False, not 0.0
  (`7a0ed4ba1`).

## 2026-11-05 — MIMIC-III per-kg rates: a weight-load failure is an error [lead-r13]

- `mimic_kg_rate` loads each stay's weight before dividing a rate by it. When
  that load raised, the callback logged a warning and published every per-kg
  rate of the batch as NA. It now fails the module with
  `mimic_kg_rate_weight_load_failed`. Stays that truly have no weight keep the
  round-3 NA rule (R3-20).
- The failure seen was in the CareVue view: its MetaVision `inputevents_mv`
  has no `icustay_id`, so that weight source returns an empty table without
  the value column, and `convert_unit` raised `KeyError: 'weight'`. An empty
  source now passes through `convert_unit`; rows without the value column
  still raise.

## 2026-11-05 — round-12b tightenings: eICU antibiotic HICL and icd_abx timing [`98b58496d`, `1a94804e0`]

- **eICU antibiotic HICL branch** (eICU and eICU-demo). It now admits only
  orders without a `drugname` (`require_empty_var`); named orders are counted
  only by the explicit name source. Before, a named order whose name failed the
  antibiotic pattern also entered through its HICL code: under 10093, <10 rows
  labelled as a 0.9% saline bag. All 21 codes are antibacterial (round-12
  composition check), so S6 (`63ee291db`) stays a deliberate change.
- **icd_abx suspected infection (R3).** The ICD-plus-antibiotic branch took the
  time of every antibiotic row. It now takes only rows whose antibiotic value
  is true or > 0, as the antibiotic/sampling path already did; a False, zero or
  unknown row no longer times a suspected infection.

## 2026-11-05 — round-12 basis records: bounds vs v6 and P/F (no value change)

### Bounds that differ from v6 (97f508c6c)

R2 freezes the bounds of the round-5 baseline (`cd2bae05d`). Every change
below is an ancestor of that baseline and came from an audit correction, so
none breaks R2. Each concept's `_comment` states the physiological basis.

| Concept | v6 min/max | Now min/max | Commit (audit) | Basis |
|---|---|---|---|---|
| `dbp` | 0/200 | 1/200 | `3a296c1f9` (round 3 M) | <= 0 mmHg is a disconnected or zeroing transducer or cuff |
| `map` | 0/250 | 1/250 | `3a296c1f9` (round 3 M) | as `dbp` |
| `sbp` | 0/300 | 1/300 | `3a296c1f9` (round 3 M) | as `dbp` |
| `plateau_pres` | 0/100 | 1/100 | `3a296c1f9` (round 3 M) | <= 0 cmH2O during an inspiratory hold is not a measurement |
| `tidal_vol` | 0/2000 | 1/2000 | `5a5eac84b` (round 3) | 0 mL is no breath or a disconnected sensor |
| `epi_rate` | 0/1.5 | 0/5 | `5a5eac84b` (round 3) | refractory shock exceeds 1.5 mcg/kg/min; > 5 is a unit error |
| `norepi_rate` | 0/3 | 0/5 | `5a5eac84b` (round 3) | refractory shock exceeds 3 mcg/kg/min; > 5 is a unit error |
| `ins` | 0/none | 0/50 | `5a5eac84b` (round 3) | IV insulin rarely exceeds 20-30 U/h; > 50 is a bolus or unit error |
| `icp` | 0/100 | -10/100 | `ade4802d7` (R4-112) | ICP is negative upright or with CSF over-drainage |
| `plt` | 5/1200 | 1/1200 | `ade4802d7` (R4-158) | counts of 1-4 x10^9/L are real in severe thrombocytopenia |
| `hbco` | none | 0/100 | `b21030f26` (R4-135/R4-174) | a percentage of total haemoglobin |

New split/raw concepts that have no v6 counterpart carry the same thresholds
as their parent: `map_invasive`, `map_nibp` (min 1) and `plateau_pres_raw`
(min 1). The AUMC blood-pressure sources keep `na_below(1)` (6641/6642/6643,
6678/6679/6680, 8841/8842/8843); it equals the concept minimum and is not a
separate cut.

### P/F FiO2 aggregation deviates from ricu [G5, `474f34ddb`]

- ricu's `pafi` pairs the hourly minimum PaO2 with the hourly **maximum**
  FiO2. EasyICU uses the hourly **median** FiO2 (PaO2 stays the minimum).
- Reason: the median is closer to the FiO2 at gas sampling, and it resists
  transient peaks such as pre-oxygenation before suctioning.
- Direction against ricu: in any hour, P/F is equal or higher, so the SOFA-1
  and SOFA-2 respiratory components are equal or lower. The effect is largest
  where FiO2 is charted often (HiRID P/F median 184 -> 221 mmHg; AUMC
  215 -> 220; MIIV and eICU < 2%).

## 2026-11-05 — follow-up assumptions are cited or flagged [round 12; `951d566b6`, `9802ce1fa`] (new columns only)

New outcome columns `mort_28d_assumption_based`, `mort_90d_assumption_based`
and `mort_365d_assumption_based` are TRUE where a survivor is known only
through an undocumented follow-up assumption. They are FALSE for recorded
deaths and documented follow-up, and missing where the endpoint is missing.
`mort_*` and `followup_days_*` values do not change. A paper should use the
flagged cells of these databases only in sensitivity analyses.

- **AmsterdamUMCdb.** A missing `dateofdeath` is taken as one year of survival
  from ICU admission. No official source supports that horizon: the admissions
  table documents `dateofdeath` as "the date on which the patient died ... if
  applicable (non-null)" (AmsterdamUMCdb wiki, admissions). The descriptor
  paper (Thoral et al., Crit Care Med 2021) reports deaths < 1 year after
  discharge but no follow-up method. Every AUMC survivor with no valid
  `dateofdeath` after the existing death-date checks is flagged; this includes
  <10 stays whose raw date is present but fails those checks.
- **SICdb.** The categories are documented, so they keep the values unflagged:
  - `d_references` labels 3076 "6 Months" and 3077 "1 Year" for
    `EstimatedSurvivalObservationTime`.
  - The SICdb wiki (Mortality): "For technical reasons observation time is only
    6 month for some patients".
  - PhysioNet SICdb 1.0.8: `OffsetOfDeath` "is capped at one year" from
    admission and includes out-of-hospital deaths from governmental data.
  - The 2023 descriptor paper counts the year from hospital discharge; the
    admission start used here is the shorter, conservative reading.
  - The one-day grace that lets a survivor whose ICU transfer came hours after
    admission reach the horizon is not documented, so survivors who need it
    are flagged.

Flagged stays in the full databases (round-12 code, aggregates only):

| Database | Stays | Horizon | Flagged (TRUE) | Survivors (`mort_*` FALSE) | `mort_*` missing |
|---|---|---|---|---|---|
| AUMC | 23,106 | 28 d / 90 d / 365 d | 15,364 at each | 20,275 / 19,369 / 18,331 | 0 |
| SICdb | 27,386 | 28 d / 90 d | 0 | 25,200 / 24,085 | 0 |
| SICdb | 27,386 | 365 d | 11,263 | 19,608 | 3,189 (6-month category) |

No recorded death is flagged in either database.

## 2026-11-05 — SOFA-2 all-missing flag and one SOFA owner for web exports [GW1, GW2, `4cc1de6bf`]

- Native-v2 research export: `sofa2_score` gains `sofa2_all_components_missing`,
  TRUE in hours where all six SOFA-2 components are missing, so the total is a
  pure normal-value imputation (0, as ricu's na.rm sum). Existing columns keep
  identical values, dtypes, order and rows (6-database regression).
- Web export job (`webserver/dataio.py` `make_export_runner`): it used to call
  `api.load_concepts(..., use_sofa2=..., merge=True)` for the SOFA modules. That
  requested the six organs as separate point concepts, so point states replaced
  the aggregate callback's rolling companions and changed the row set. On the
  eICU demo the grouped and web exports disagreed: SOFA-1 189,380 vs 189,401
  rows and SOFA-2 179,859 vs 178,536 rows (GW1).
- The web job now calls the grouped export's owner,
  `api/extraction._load_module_concepts`, and reuses the native total rebuild.
  Web and native SOFA-1/SOFA-2 exports therefore share one definition: the same
  row keys, totals, six organs and flag
  (`tests/core/test_grouped_web_sofa_gw1.py`). Web receipt dtypes are kept.
  This is intended (GW1 ruling: "keep the web-side fix"), not a side effect.

## 2026-11-05 — AUMC D-dimer is published in ng/mL [round 12, R7]

- The `d_dimer` column's canonical unit is ng/mL. AUMC 10393/12163 values
  (mg/l, R5C-AUMC-011) were published unconverted under that label. They are
  now converted by mass (1 mg/l = 1000 ng/mL), so label and value agree.
- Only the mass unit changes. The FEU/DDU reporting basis stays unverified and
  unconverted, so AUMC and MIMIC assay scales are still not harmonized.
- Values above 50 mg/l now exceed the concept's 50,000 ng/mL bound, as in every
  source, and are dropped (bound kept, round-12 ruling). Two denominators
  (round-12b recount):
  - full source, items 10393/12163: 25 of 932 rows, 20 stays, maximum 239 mg/l;
  - within 24 h before ICU admission to 24 h after discharge: 24 of 782 rows.

## 2026-11-05 — eICU order-derived norepinephrine is marked [V1, `fa80e951e`] (new column only)

- `norepi_dur` in eICU takes the order window of a norepinephrine order for
  stays whose hospital charts no norepinephrine infusion (V1). That span is
  when the order was active, not when the pump ran, and `vaso_ind` and the
  SOFA cardiovascular components inherit it.
- New `norepi_order_dur` (vasopressors module, eICU only) reads the same order
  sources with the same callback and repeats only those order-derived spans,
  on the same rows and clock as `norepi_dur`. A `norepi_dur` row with a
  missing `norepi_order_dur` comes from a charted infusion, so an analysis can
  keep charted infusions only as a sensitivity analysis.
- Existing columns do not change. Other databases have no order-derived spans
  and no values in the new column.

## 2026-11-05 — diltiazem is IV only [R5C-HIRID-012 partly withdrawn] (pending lead reseal)

- Round-11 ruling: `diltiazem` is intravenous exposure in every database,
  as S8 (`fb09aea7a`) and eICU `eicu_iv_exposure` already assume. Oral
  diltiazem is mostly chronic rate control, not an acute haemodynamic
  exposure, and mixing routes makes the column incomparable across databases.
- HiRID 1001071/1000331 (tablets), which R5C-HIRID-012 added under an
  any-route reading, are unmapped again. HiRID has no IV diltiazem item, so
  the concept is unavailable for HiRID. No separate oral concept is created
  while nothing consumes it.
- AUMC 7174 'Diltiazem (Tildiem)' is ordered under 'Niet iv
  Circulatie/Diurese' (not IV), so it is unmapped too.
- SICdb 1817 is inferred to be oral from its dose strengths, because the
  medication table has no route column: 121 rows in 35 cases, all single
  doses, Amount p10/p50/p90 = 45/90/120 mg. These match 60/90/120 mg tablets
  rather than an IV bolus of about 20 mg, so it is unmapped too. Diltiazem remains
  for MIMIC-IV/MetaVision 221468, CareVue 30115 (mg/hr infusions) and eICU
  IV exposure (catalog coverage 6 -> 3).

## 2026-11-05 — MIMIC-IV ED lab attribution [ED1, ED2-1]

- NULL-`hadm_id` labevents use `subject_id` and the existing inclusive window
  from 24 h before ICU admission to 24 h after ICU discharge. Round 5 already
  recovered rows with one candidate; overlapping windows now use the hospital
  rolling rule instead of dropping the row: choose the first candidate stay
  whose outtime is not before charttime, or the last candidate if all outtimes
  precede charttime. Equal outtimes use the lowest stay ID, as admission-linked
  labs already do. Each source row goes to exactly one stay. Consider all
  stays/admissions of the subject before applying requested stay/admission
  filters.
- **[ED2-1]** Hospital admission intervals take precedence over this subject
  fallback: if a NULL-admission lab's charttime lies in a source `admissions`
  interval `[admittime, dischtime]` (inclusive), restrict candidates to ICU
  stays of that admission, keeping the same inclusive ICU window and rolling
  rule. With overlapping hospital admissions, roll over the eligible stays of
  those admissions only. If none of their ICU windows contains the lab (including
  admissions without an ICU stay), drop it; never fall back to an ICU stay of
  another admission. Outside all admission intervals, keep the ED1 subject/window
  rule. Source admission timestamps may be strings and use `TRY_CAST` to
  timestamps; partial/demo sources without admissions have no known intervals.
- This hybrid rule is an explicit exception to ricu: ricu loads MIIV labevents
  by `hadm_id` and `upgrade_id` rolls on `(hadm_id, time)`, so NULL-admission
  rows never acquire a stay. It also differs from MIT-LCP mimic-code's
  subject/window attribution, which counts a row for every overlapping stay.
  The rationale is to recover pre-ICU ED labs, including baseline creatinine,
  without double counting or moving an inpatient lab to another admission.
- Pandas, preloaded, single-concept and multi-concept DuckDB loads consult the
  same `_lab_ctes` owner. Subject-level pushdown retains NULL-admission labs;
  raw `hadm_id` stays NULL and `attributed_hadm_id` records the selected admission.
  Admission-linked assignment and cross-channel deduplication are unchanged.
  `ambiguous_null_hadm_rows` still counts rows with overlapping ICU windows,
  and `unmatched_null_hadm_rows` still counts rows with no such window, both
  before the admission restriction. Two additional counters record its effect:
  `null_hadm_rows_in_other_admission_reassigned` counts rows whose selected
  admission changes from the unrestricted ED1 winner, before cross-channel
  deduplication; `null_hadm_rows_in_other_admission_dropped` counts rows with
  ICU-window candidates but no eligible stay after the admission restriction.
  `attributed_null_hadm_rows` and `deduplicated_null_hadm_rows` retain their
  meanings for the final assignment.
  Validation uses synthetic records only; real-data coverage awaits lead checks.

## 2026-11-05 — UC2 separate urine chemistry module (pending lead reseal)

The 20-module catalog publishes the five UC1 concepts only in
`renal_urine_chem.parquet`: `urine_na`, `urine_crea`, `urine_osm`, `urine_urea`
and `sic_precondition_renal_dysfunction`. The original `renal` roster and its
73 concepts remain unchanged from the pre-UC1 catalog. Urine-only observations
must not extend its hour grid. Other module Parquet bytes also remain unchanged.

The additional module is available through the ordinary lab extraction group,
native-v2 manifests, release controller and sealer, static catalog and both
extraction screens. It is not a core module and starts unselected. Unsupported
sources publish an empty typed file; observed rows require at least one value.
The SICdb case-level flag retains the ordinary `id_tbl` publication semantics.
UC1 definitions, mappings, units, bounds and the complete Planner allowlist are
unchanged. Dictionary category `renal` describes the concepts; the publication
module is owned by the shared catalog, independently of that category.

## 2026-11-05 — UC1 urine chemistry and renal precondition (pending lead reseal)

- **[UC1-K5]** The urine chemistry module adds `urine_na` (mmol/L, 0–400),
  `urine_crea` (mg/dL, 0–1,000), `urine_osm` (mOsm/kg, 0–2,000) and
  `urine_urea` (urea nitrogen mg/dL, 0–5,000). MIMIC-IV (including its demo
  loaded as `miiv`) and MIMIC-III/demo read labevents 51100, 51082, 51093
  and 51104 respectively. eICU/demo read the exact `urinary sodium` and
  `urinary creatinine` labels. These are concentration assays; serum assays
  and daily excretion totals cannot enter these columns. Existing declared
  row filters require compatible unit labels before bounds and aggregation.
  Sodium mEq/L is explicitly relabelled by the identity conversion to mmol/L;
  creatinine, osmolality and urea nitrogen remain on their native scales.
- eICU `urinary osmolality` uses mOsm/L. The repository has no policy treating
  osmolarity as mOsm/kg, so it remains unmapped. AUMC, HiRID, SICdb and community
  sources remain unmapped where no checked-in dictionary verifies the name,
  urine specimen and unit together. No source identifiers are guessed.
  FENa/FEUrea are deferred: existing arithmetic callbacks do not pair each urine
  specimen with a nearest plasma sodium/creatinine sample within 24 hours.
- **[UC1-K6]** `sic_precondition_renal_dysfunction` reads data_ref FieldID
  3104 as a case-level precondition. The existing SICdb source callback owner
  decodes RefID using d_references Yes/No labels. Missing, unrecognised and
  ambiguous references, or conflicting Yes/No records, stay unknown. The
  source schema now retains FieldID and explicitly identifies CaseID.
  Older converted tables lacking FieldID report the concept unavailable.
  This concept is SICdb-specific: Charlson renal and Elixhauser renal-failure
  flags in `scores/comorbidity.py` include hospital ICD codes for unspecified
  failure, transplant and dialysis status without proving pre-ICU onset.
- Catalog membership, audited coverage, static catalog and community coverage
  are updated. The Planner's concept allowlist uses a comma-separated roster
  to retain every key within the existing resource ceiling. Source, dictionary,
  resource-context and Figure 2 digest pins are left for the lead's approved reseal.

## 2026-11-05 — extraction audit round 8 (last batch; no dictionary change)

- **[R7-F005 follow-up]** MIMIC-III source alignment floors minutes from whole
  seconds again (`floor(seconds / 60)`); `floor(seconds / 3600 * 60)` put an
  8h10m offset at 8h09m when the record seconds equalled the intime seconds.
  Exact hours for the availability remainder are computed separately
  (`ecdc3840d`). Sweep of every minute-flooring path in `src/`: no other hit
  (the others divide whole seconds directly or floor at hour level, where
  whole hours convert exactly).
- **[R7-F018]** eICU: a recorded Sample Type that names neither specimen
  (Unknown, Unspecified, blank) is `excluded_recorded_unknown` before the
  label-defined and same-panel fallbacks, which now apply only where no sample
  was recorded (`9eb5b084f`).
- **[R7-F009]** HiRID vasopressor episodes (NE, DOBU, EPI) merge gaps of at
  most five minutes on the source clock, not on float hours (`c7b166e92`).
- **[R7-F010]** HiRID ventilation intervals are differenced on the source
  clock before conversion to hours (`c7b166e92`).
- **[R7-F029]** HiRID fluid-counter readings are restored to whole source
  seconds before the noon reset day is assigned (`c7b166e92`).
- **[R7-F003]** AUMC: the high-frequency pre-sampling no longer re-buckets on
  the absolute clock (it moved potassium into the preceding hour above 1,000
  rows), so the formal SOFA-2 module and the single and batch owners agree
  (`13adc5539`). AUMC high-frequency concepts are aggregated once, after
  admission alignment and bounds.
- **[R8-WIDE-MERGE]** Multi-concept requests that include exact-start
  duration, interval or rate concepts use the window materializer even when
  no numeric wide batch was produced (`13adc5539`).
- **[R7-F030, ruling R8]** MIMIC hospital-level rows (for example MIIV
  `prescriptions`) in an admission with several ICU stays follow the ricu
  rolling join on `starttime` (roll = -Inf): each row belongs to exactly one
  stay, the first stay of the admission whose `outtime` is not before the
  row's `starttime`; a row between two stays goes to the next stay, a row after
  the last discharge to the last stay. That stay's episode window (24 h before
  admission, 24 h after discharge) then applies. A prescription is not split
  across the stays its interval overlaps. Verified with a synthetic
  two-stay admission through the real loader; no code change.

## 2026-11-05 — extraction audit round 7 (eleventh dictionary reseal)

- **[R7-F001]** MIMIC-III hours whose urine rows all lack a value stay missing
  instead of summing to 0 (`951987380`, landed with the round-5 reviews).
- **[R7-F002]** The AUMC/HiRID high-frequency pre-sampling keeps the concept's
  requested aggregator; HiRID PaO2 reaches P/F as the hourly minimum, not a
  median (`b64dfb4d0`). P/F can fall where an hour has several PaO2 values.
- **[R7-F003]** SOFA-2 renal: hyperkalaemia and acidosis are independent RRT
  criteria routes; an absent optional input no longer disables the other
  (`b64dfb4d0`). Scores of 4 can appear where one route was blocked.
- **[R7-F005]** MIMIC-III values stay on the ricu minute clock relative to ICU
  intime, but urine availability keeps the sub-minute intime remainder, so
  `*_available_at` never precedes the source record (`e8684f304`).
- **[R7-F008, F010, F011, F012, F030]** CareVue 582 RRT starts/stops replayed
  as courses; HiRID ventilation keeps exact starts; MIMIC-IV windows selected
  by overlap; CareVue vasopressin/phenylephrine support shares the rate
  callback's timing and stops; MIIV prescriptions need a positive dose or a
  given status on a valid interval (`f4e4a848a`).
- **[R7-F009]** HiRID norepinephrine durations keep exact starts, so an hour
  with several infusion starts publishes each (`930ca2d28`).
- **[R7-F013]** eICU hours with invasive and non-invasive ventilation evidence
  publish `invasive|noninvasive` instead of the last row (`5ce8c9ea5`).
- **[R7-F014]** MIMIC-III CareVue rates are numeric and ordered on the raw clock
  before hourly pooling; results no longer depend on the table scan order
  (`3dfd00a2b`).
- **[R7-F029]** HiRID output-counter rises faster than 5,000 mL/h that the next
  reading undoes are spikes (`b64dfb4d0`).
- **[R7 rulings]** `cai_ph74` (AUMC pH 7.4 corrected ionized calcium) is its own
  blood_gas column (`110380205`); eICU D50 dose text reads gram spellings
  (`7b49661c9`); `dex`, `mech_vent` and `vent_ind` record the eICU D50 and
  ventilation-clock rulings in `_comment`.

## 2026-11-05 — extraction audit round 7 urine receipts

- **[R7-F005]** MIMIC-III mixed numeric/datetime source batches now retain
  seconds when aligning chart times to admission, matching the ordinary
  datetime path already fixed by `09dffb5341`. Hourly pooling retains the
  latest contributing chart/store time; availability comparisons use an
  absolute one-second tolerance, independent of length of stay.
- **[R7-F006]** Native renal packages in all six databases retain
  `uo_6h/12h/24h_assessment_rate`, `_assessment_covered_h` and
  `_assessment_available_at` from the scoring owner. Typed metadata records
  each assessment window, rate units, covered hours and ICU-relative
  availability. Descriptive partial windows keep their existing meaning.
- **[R7-F007]** KDIGO retains null and negative urine records as collection
  breakpoints. A same-time invalid channel also breaks coverage, matching
  shared scoring assessments; valid zero volumes still count as observation.
- **[R7-F024, REFUTED]** Retrospective urine values remain paired with their
  actual availability; prediction analyses must enforce `available_at <= t`
  at their declared evaluation time. No second real-time value is required.
- **[R7-F025, REFUTED]** The eICU subsecond clock warning can result from
  float32 storage quantization. Compare source clocks using absolute seconds
  and check float32 representability before attributing a discrepancy to
  lost source timestamps. Strict subsecond gates can use higher precision or
  a conservative margin accounting for storage quantization.
- **[R7-F026, REFUTED]** A rejected collection interval over 12 h contributes
  no volume or coverage. Historical accepted intervals can still support
  the separately flagged 18–23 h `urine24_est` early in a record gap;
  clearing these valid partial estimates would change the agreed R1 rule.

## 2026-11-04 — landed-code reviews of round-5 lanes (tenth dictionary reseal)

Commits `930ca2d28` through the tenth reseal commit on dev9.

- **[RI-01..03, R6-F005/F012/F013/F015/F018/F021..F023/F035, RR-01..03]**
  A partial wide batch (four or more concepts on one long table) now merges
  the remaining concepts in every database, not only AmsterdamUMCdb.
  Previously mapped measurements, arterial gases, urine values and their
  receipts, and interval concepts such as `dex` could be published empty
  beside the batch. Requests holding windows, durations or rates take the
  window materialiser, so duration starts are no longer floored to the hour
  in merged output.
- **[RI-04]** Furosemide equivalents: MetaVision item IDs and AmsterdamUMCdb
  `iscontinuous` separate infusions from boluses; a malformed continuous
  window contributes no dose instead of a bolus at its start.
- **[R6-F022]** Missing signed urine terms are dropped before summing rather
  than counted as a measured zero.
- **[RR-01..03]** An eICU paO2/paCO2 result outside its concept bounds no
  longer anchors co-measured pH, BE or saturation.
- **[RR-07]** MIMIC-IV eMAR copies of inputevents doses are matched one to
  one within 60 minutes; bucketed `emar_detail` is read as well.
- **Disclosures (auditor round 7):** eICU has no arterial tCO2 source;
  `vaso_ind` and `norepi_equiv` combine different vasopressors by database
  (AmsterdamUMCdb records no vasopressin, HiRID no dopamine or
  phenylephrine); terlipressin is not mapped as vasopressin.

## 2026-11-04 — extraction audit round 5 residue batch and round 6 (ninth dictionary reseal)

Commits `1823ea413` through the ninth reseal commit on dev9.

- **[RB-01..RB-07, R6-F009]** Row existence no longer makes a value TRUE.
  MIIV auxiliary vasopressors, respiratory flow/volume/pressure settings,
  circulatory-support numeric channels, 168 remaining medication and blood
  product sources, eICU infusion drug names and eICU blood product/dialysis
  intake-output rows all require a positive (pressures: finite non-zero) value.
  MIIV/MetaVision `Rewritten` rows are excluded throughout.
- **[RB-08]** AUMC 6658/20662 treat `Uit` (off) as negative.
- **[RV-01..RV-05]** MIIV `Rewritten`, MIMIC-III `ISERROR=1`, and cancelled
  procedure rows are excluded on every path (projection, CSV, Arrow, bucketed
  and batch SQL); NULL status rows are kept. Static weight applies its chart
  quality condition before the median. A HiRID medication table without
  `recordstatus` raises a typed unavailability error.
- **[RI-01..RI-07, R6-F011..F015]** Interval expansion publishes only hours
  with positive half-open overlap (no zero-length or whole-hour-endpoint
  hours) on per-concept, batch and native paths. 228340/7244 doses are split by
  ICU-hour overlap; SOFA-2 scores the t-23..t window without unbounded fill;
  LOCF/LOCB `max_gap` is measured from the last valid observation. eICU
  infusion durations check for a positive rate before segmentation.
- **[RR-01..RR-03, R6-F016; R6 refined by the auditor]** Arterial gas
  concepts (`po2`, `pco2`, `ph`, `sao2`, `be`, `tco2`) admit a row in this
  order. (1) A recorded specimen decides first: venous, capillary, mixed or
  central samples are excluded, arterial ones admitted. (2) Without a
  per-sample specimen field, an item or analyte that is arterial by name is
  admitted (eICU paO2/paCO2; MIMIC/MIIV "Arterial ..." chart items; HiRID
  arterial variables). (3) pH, base excess/deficit and O2 saturation, which do
  not name a specimen, enter only beside an admitted paO2/paCO2 at the same
  stay and time; otherwise they are unknown and excluded. (4) eICU `Total CO2`
  is the chemistry panel and no longer feeds `tco2`. AUMC gases without a
  specimen record and SICdb rows without a laboratory type stay excluded
  (their items are not arterial by name). Each published hour carries
  `<concept>_specimen_status` with its weakest admitted evidence:
  `explicit_arterial`, `label_defined_arterial` or `co_measured_arterial`.
  Excluded rows (`excluded_venous`, `excluded_unknown`) are counted in the
  source audit, not published. Filtering runs before base-deficit negation
  and unit conversion.
- **[RR-04..RR-06]** eICU medication sources need route and positive dose
  evidence. Dose text is read with numeric unit codes (`81 3`), thousands
  separators (`1,000 mg`) and ranges (`2-4 mg`); a range from zero (`0-2 mg`)
  is unknown. AUMC IV drugs exclude `Niet iv`; HiRID IV drugs use an IV
  whitelist.
- **[RR-07]** MIIV eMAR doses duplicated in inputevents are removed only when
  admission, drug and positive mass dose match within 60 minutes and the
  input is explicitly IV; each input removes at most one eMAR dose.
- **[RR-08]** AUMC 8843 is a second arterial-line channel behind the main line
  for `map`/`map_invasive`; zeros no longer mask fallback channels.
- **[R6-F001, F020]** AUMC airway pressures convert mbar to cmH2O
  (×100/98.0665) before bounds, source priority and hourly aggregation; 6694
  is a measured PEEP fallback below the set source.
- **[R6-F003]** HiRID infusion rates find a strictly earlier predecessor for
  all same-time records, so row order no longer changes midazolam rates.
- **[R6-F017]** eICU `Mechanical Ventilator Mode` and `Ventilator Support Mode`
  feed `vent_mode`/`vent_breath_seq`; AC/CMV stay unknown.
- **[R6-F006]** eICU wide-table vitals pool raw values and apply bounds before
  aggregation, matching the ordinary path.
- **[R6-F008]** CVP 30–50 is kept with high/arterial-contamination/isolated-
  peak flags in all six databases; above 50 is excluded.
- **[R6-F018..F023, F035, F046, F047]** HiRID bedside FiO2 2010, eICU measured
  peak pressure and nursing invasive SBP/DBP, MIMIC-III nephrostomy volume
  41184 and SICdb enzymatic creatinine 368 are added. AUMC FiO2 source items
  are published as companion columns. Legacy GCS components expire 6 h after
  their own observation. HiRID insulin is described as total U per hour bin.
- **[R6-F040, F041]** An empty SICdb setting source no longer discards airway
  points. AKI display smoothing is sustained only by surviving measurements or
  active RRT, and empty creatinine/urine components no longer fail.
- **pandas 3:** eICU infusion durations no longer split at every row
  (boolean shift turned object-typed), and GCS components recorded at
  different time resolutions merge again.
- **Module export of companions:** when four or more concepts share a long
  table, the partial wide merge aligned only the value column and dropped
  `<concept>_specimen_status` (eICU, MIMIC-III, MIMIC-IV blood_gas) and other
  published companions. Such concepts now take the full merge.
- **Retrospective availability (all six databases):** values stay
  retrospective; real-time use must filter `available_at <= t`.

## 2026-11-04 — RU5 review, urine availability and assessment residues

- **[RU-01, RU-02, RU-09]** All six databases use the shared R1 collection
  kernel for descriptive urine output, KDIGO and SOFA-2/RRT urine assessment.
  Collection intervals are clipped to the window, and chart gaps over 12 hours
  break coverage. AUMC follows the same owner in per-concept, batch and native
  export paths. Window and duration assessments publish availability companions.
- **[RU-03, RU-08]** `urine24`, `urine24_est`, `uo_6h/12h/24h` and KDIGO urine
  stages remain **retrospective values; real-time use must filter
  `available_at <= t`**. Availability is the latest true availability of every
  contributing interval's records, including the record defining its left
  endpoint. A late entry can precede a later charted record in chart order; the
  entire window's maximum is retained. Entry delays do not change chart-gap
  segmentation or retrospective values. No real-time value column is added.
  eICU uses max of `intakeoutputoffset` and `intakeoutputentryoffset`;
  MIMIC-III/IV use chart/store time; HiRID uses `datetime`/`entertime`;
  AUMC uses `measuredat`/`registeredat`/`updatedat`. SICdb `data_float_h` has
  only `Offset`, so chart time is its available source clock. Missing per-row
  entry/store times fall back to chart time. Times are exported in ICU-relative
  hours through raw and unbinned, SQL, compatibility and native paths. Daily back-allocation
  may publish a value before its availability; its companion exposes that delay.
- **[RU-04]** The public legacy rate helper delegates to the shared kernel;
  obsolete scalar/daily/RRT helpers raise explicit deprecation errors.
- **[RU-05, RU-06]** eICU respiratory-care intervals require recognized invasive
  airway evidence and cover only hours with positive half-open overlap. HiRID
  NIV modes 12–14 keep their pressure control label but block invasive bridges.
- **[RU-07]** SOFA-1's description discloses its fallback to daily volume
  extrapolated from 18 to under 24 covered hours. Scores are unchanged.

## 2026-11-04 — extraction audit round 5 (eighth dictionary reseal)

The round-5 audit of cd2bae05d is fixed in eight lanes; the per-cluster
receipt is `outputs/extraction_audit_r5_receipt_20261104.md`. The loader and
HiRID lanes keep their detailed sections below. The other lanes:

- **Urine chain.** KDIGO collection intervals are clipped to the exact
  evaluation window. `uo_6h/12h/24h` divide by the hours actually covered
  and publish `*_covered_h` and `*_partial_window`. `urine24` is the full
  daily volume; an 18 to under 24 h estimate goes to the separate, flagged
  `urine24_est` (SOFA-1 keeps its fallback). `urine24_covered_h`,
  `urine24_observed_ml` and `*_available_at` report coverage and when the
  source records became available. HiRID urine follows its rate branch with
  gap segmentation. These companions are hidden from Planner menus.
- **eICU.** I/O rows are deduplicated before projection and hourly
  aggregation on every path. Systemic volumes are kept apart from
  cumulative and irrigation channels. Specimen, height, infection, device,
  route, concentration and NIV handling are corrected, and FiO2 channels
  stay independent.
- **AUMC.** Source timestamps are kept until half-open hourly expansion,
  and bag amounts are conserved. Actual-pH calcium is separate from
  `cai_ph74`. Tidal-volume units, ScvO2, FiO2, ECMO, PEEP and RRT evidence
  are corrected. Round-11 review maps blood D-dimer items 10393/12163 only
  when reported in mg/l, keeping native values unchanged. Its FEU/DDU basis
  remains unverified; AUMC and MIMIC D-dimer values are not harmonized.
- **SICdb.** Intervals, rates and diuretic amounts are aligned to
  right-open hours. Pressure units are corrected before bounds.
  `cvp_raw`/`cvp_qc` and `minute_vol_raw`/`minute_vol_qc` are published,
  and an opioid-only ventilation sensitivity column is kept apart. The
  legacy mass-rate and `sofa_score` APIs delegate to the current owners.
- **MIMIC dictionary.** ECMO requires positive evidence, and antibacterial
  exposure must be systemic. MIIV laboratory priority applies. CareVue
  vasoactive support is expanded and BiPAP/CPAP devices are added. SOFA-2
  `vaso_ind` takes `other_vaso` as boolean support, for MIMIC-III only.
  Fentanyl weight indexing fails closed. HbCO units are corrected.
  Round-11 review removes CareVue feeding items 45911/46082 from non-urine
  output in full and demo mappings; they are not reassigned to intake.
- **Bounds.** Nine concepts publish `*_raw`/`*_qc` siblings through the
  opt-in `bounds_audit` module. Public bounds, units, specimens and source
  priorities are unchanged.
- **Resolver.** A sub-concept cached on its parent's grid no longer answers
  a request on another grid. Before this fix the result depended on request
  order.

## 2026-11-04 — extraction audit round 5, MIMIC loader lane

Synthetic regressions only; real-data coverage and export deltas have not
been measured in this lane.

- **[R5C-IV-008, formerly R4-012]** MIIV labs with NULL `hadm_id` use
  `subject_id` and the bounded window from 24 h before ICU admission to 24 h
  after ICU discharge. Attribution considers all stays of the subject before
  selecting requested stays. Multiple candidate stays or admissions reject
  the row in round 5; ED1 above supersedes that rejection with rolling
  attribution. Requested-stay filters survive subject-level read pushdown.
  Admission-linked duplicate events take precedence; available event and
  specimen identifiers distinguish independent equal results, and text-only
  specimen labels remain distinct when they disagree. Missing optional units
  do not disable attribution. Raw and SQL
  loaders retain `lab_attribution_basis` and attribution counters in the
  `easyicu_miiv_lab_attribution` frame attribute and logs, including ambiguous,
  unmatched and deduplicated NULL-admission rows. Candidate counts are not
  estimates of net added stay coverage or of emergency-department activity.
- **[R5C-III-008, formerly R4-073]** MIMIC-III `chartevents` rejects
  `ERROR=1` before source projection or hourly aggregation; NULL and zero
  remain usable. Per-concept, bucketed and multi-concept loads share the rule,
  including lab/chart channel selection and CVP-derived values. Uppercase
  native headers work in preloaded and PyArrow dataset projections too.
- **[R5C-IV-010]** MetaVision medication rates use an explicit unit
  whitelist and mass/time/weight conversion before bounds. Conversion that
  changes the weight dimension requires a charted dosing weight of 20–300 kg.
  `mg/kg/min` is interpreted literally only with a valid dosing weight;
  unsupported labels and invalid required weights are rejected. Minimal
  projection retains source rate units and dosing weights.
- **[R5C-IV-011]** MetaVision rates occupy only hourly cells with positive
  overlap with `[start, end)`. An exact stop boundary contributes no rate to
  the next cell; multiple rate components within one hour retain the existing
  hourly rate aggregation.
- **[R5C-IV-012]** MIIV and MIMIC-III MetaVision insulin amounts represent total administered units.
  Infusion components are apportioned by actual overlap with ICU-hour cells;
  zero-duration pushes and subcutaneous doses contribute once to their start
  cell. Rewritten orders are excluded before summing the dose components
  inside the amount callback and before the generic numeric aggregation.
  Other databases' rate-valued insulin sources retain
  their aggregation semantics.
- **[R5C-IV-014]** The interval allocator tests duration against an absolute
  tolerance of `1e-12` hours with `rtol=0`. A long-stay clock therefore cannot
  turn a short positive infusion into a bolus. The conserved hourly volumes
  feed fluid balance and cumulative balance.

## 2026-11-04 — extraction audit round 5, HiRID

These changes are checked with synthetic sources. The audit's real-data
aggregate counts have not been rerun in this lane.

- **[R5C-HIRID-002/019]** Non-weight drug rates split each converted dose
  over the preceding valid same-infusion interval, conserving amount. ADH
  divides the hourly amount by 60; fentanyl and midazolam use their declared
  mass/time units. Intervals over six hours are not spread across the gap.
  Pharma `recordstatus` bits 2 and 32 exclude invalidated and not-administered
  rows before aggregation, predecessor selection and episode boundaries.
- **[R5C-HIRID-003]** Infusion duration and start retain the exact clock.
  `*60` qualifies episodes by at least 60 actual minutes; occupancy covers
  the original half-open interval, including short cross-hour infusions.
  The public loader also preserves the start, so its hourly alignment cannot
  shift the episode end before the indicator and qualification callbacks run.
- **[R5C-HIRID-004/005]** Invasive airway windows expand in full. NIV,
  no-airway and standby intervals stop inferred ventilation bridges.
  Mixed invasive/NIV evidence within an hour retains its actual invasive
  overlap. Advanced support includes reliable airway intervals, alongside
  existing mode sources, and unknown support remains missing.
  A transition from unknown to supported within one hour retains the support.
  Interval boundaries are scanned in bulk instead of repeatedly searching
  the full evidence table for each stay.
- **[R5C-HIRID-006]** An isolated counter up-spike that immediately returns
  to the preceding trajectory is excluded from both the running peak and
  the allocation clock. Sustained increases and genuine restarts remain.
- **[R5C-HIRID-007–012]** Add the audited antibiotic, LMWH, insulin,
  magnesium, milrinone/terlipressin and diltiazem preparations. Positive-dose
  thresholds remain; antibiotic/magnesium IV and LMWH SC eligibility are
  explicit. The added insulin preparations affect the administration flag
  only. HiRID diltiazem is enteral under the existing any-route definition,
  and must not be interpreted as IV exposure.
- **[R5C-HIRID-013]** HiRID CK-MB is available separately as
  `ckmb_hirid_raw` in its native U/L. It no longer enters the `ckmb`
  ng/mL pool. Assay identity remains unresolved; no fixed conversion is used.
- **[R5C-HIRID-023]** The dex IV route filter now runs once before the
  grouped callback. Both `route` and `infusionid` are loaded, and the complete
  public extraction path is tested with concurrent IV and enteral groups.

Round-5 secondary registrations do not establish clinical validity:

- **[016/017]** Lymphocyte G/L identity and zero coding, and drainage volume
  time semantics/overlap with the total-output counter, remain unresolved.
  Neither candidate is mapped without that evidence.
- **[025]** `plateau_pres_raw` remains the charted measurement. The PIP/PEEP
  consistency screen in `plateau_pres` is a plausibility check, not a
  mode-independent validation of plateau pressure. Assisted breaths or
  active effort require special caution; controlled passive measurements
  still need an adequate inspiratory hold. No clinical revalidation was run.
- **[026]** Descriptive urine half-window coverage is distinct from a fully
  assessable SOFA-2 evaluation window. Coverage columns and the HiRID urine
  strategy are described under the urine chain above.
- **[029]** The legacy `easyicu.callbacks.sofa_score` now delegates to the
  current SOFA owner (SICdb lane, above).
- **[022/024/027/028/030/031/032]** Reference-only zero-event IDs, P/F
  metadata, platelet/ICP/respiratory/neutrophil candidates and insulin timing
  notes are registered without remapping or a scientific-status change.
  HiRID `ins` is an hourly amount sum; it is not proof of continuous IV
  insulin delivery.

## 2026-11-04 — extraction audit round 4

Numbers are 3,000-stay native-v2 samples, before (`5d0ed1256`) → after.
Commits: `ade4802d7` (fixes), `6d3d52e92` (seventh reseal), `b21030f26`
(follow-ups from the server regression). Every item with its status is in
`outputs/extraction_audit_r4_receipt_20261104.md`.

### Trunk fixes (R4)

- **[R4-001/R4-010]** Uncharted urine hours are missing, not zero. A record
  is spread back to the previous one over at most 12 h; `urine24` needs 18
  covered hours of the last 24 cells and is scaled to 24 h. urine24 rows MIIV
  197,138 → 158,643 (p05 49.9 → 330 mL), eICU 113,129 → 72,644 (p05 0 → 286).
- **[R4-002]** MIMIC-III CareVue phenylephrine 30127/30128 is `other_vaso`
  (TRUE rows 7,691 → 15,246; stays 355 → 604).
- **[R4-003]** eICU `other_output_ml` never selects a urine row.
- **[R4-004]** A failed native-v2 publication raises
  `NativeExportPublicationError` (`native_export_v2_publication_failed`) and
  moves the unpublished files to `.easyicu-unpublished/`.
- **[R4-006]** MIMIC-III prescription points stay in `delirium_tx_proxy`
  (rows 238 → 1,042).
- **[R4-007]** AUMC insulin has a rate in every hour of [start, stop) (rows
  31,953 → 185,789; median 2.7 → 2.0 U/h).
- **[R4-008]** Pooled multi-source concepts take one median over all raw rows.

### Trunk M items

- **[R4-009]** SOFA-1/SOFA-2 worst-value windows are 24 hourly cells.
- **[R4-013]** CVP above 50 mmHg is dropped; 30–50 is dropped only within
  10 mmHg of the same-hour arterial diastolic or as an isolated spike (kept
  (30,50] rows: MIIV 108, MIMIC-III 224, eICU 258, AUMC 90). SICdb and HiRID
  keep their 30 mmHg caps; `cvp_raw` keeps the charted values.
- **[R4-014/R4-024]** `vent_ind` takes invasive windows only; NIV stays a
  `mech_vent` level. eICU vent_ind rows 48,502 → 44,600.
- **[R4-016]** Lab concepts prefer the lab channel: a chart transcription
  within 6 h of a lab result is dropped (MIMIC-III crea 26,236 → 21,042 rows).
- **[R4-018]** MIMIC-III MetaVision `mort_365d` is restored (non-null 1,814 →
  2,997), reversing R3-08.
- **[R4-020/R4-021]** MIMIC gases without a specimen record are not arterial
  (ph 26,796 → 20,529; sao2 8,043 → 5,807).
- **[R4-034]** MIMIC-III `adm` is the service active at ICU intime (stays
  2,530 → 2,999).
- **[R4-035]** OR/PACU intake is not an ICU transfusion, in MIMIC-III and MIIV
  (MIIV ffp 603 → 517).
- **[R4-041/R4-043]** eICU 'Delirium Scale/Score' Yes/No is CAM-ICU
  (delirium TRUE 95 → 425); coded GCS responses ('4-->(E4) …') are parsed (egcs
  stays 2,003 → 2,116).
- **[R4-046]** eICU per-kg infusion rates are multiplied by weight (fentanyl
  rate median 50 → 73 µg/h).
- **Route filters.** IV-defined drugs drop enteral orders in MIMIC-III, AUMC
  and HiRID (HiRID levetiracetam 1,571 → 332 rows; AUMC pantoprazole 6,942 →
  5,687).

### Documented, not changed (round 4)

- **MIIV ED labs** with `hadm_id` NULL (R4-012) and **chartevents ERROR rows**
  (R4-073) were deferred in round 4; the round-5 loader fixes are recorded above.
- **HiRID dex route** (R4-164): the route filter broke the grouped callback
  and was reverted.

## 2026-11-04 — extraction audit round 3

Numbers are 3,000-stay samples, before (`014aac14f`) → after. Commits:
`edb7da2aa` (R3-01), `5a5eac84b` (R3-02..R3-20, F items, first M items),
`3a296c1f9`, `8c8605337` and `4b2664127` (full-dictionary M items).

### Trunk fixes (R3)

- **[R3-01]** The id-table DuckDB path converts every row for a
  two-argument `convert_unit`: 226531 'Admission Weight (lbs.)' is now kg.
  MIIV weight p95 149.6 → 121.0 kg; MIMIC-III MetaVision 131.9 → 120.2.
- **[R3-02]** HiRID and AUMC vasopressor durations start on the hour as the
  rates do, so `*60` finds its rates. HiRID norepi60 rows 15,873 → 16,644,
  AUMC 78,265 → 79,977.
- **[R3-03]** eICU cancelled orders are dropped: `drugordercancelled` holds
  'Yes'/'No', which now normalise to the declared `true`.
- **[R3-04]** eICU noradrenaline order spans end at unit discharge. norepi_dur
  p95 117.7 → 109.8 h; norepi60 rows 3,889 → 4,113.
- **[R3-05]** eICU ventilation windows come from charted ventilator settings
  and care intervals. vent_ind hours 3,754 → 50,061 (stays 824 → 985); PEEP > 0
  hours without vent_ind 17,796 → 535.
- **[R3-06/R3-07]** `adv_resp` is limited to ventilation windows (eICU hours
  outside vent_ind 19,279 → 171) and HiRID 'Stand By' is not ventilation
  (11,667 → 7,187).
- **[R3-08]** MIMIC-III MetaVision `mort_365d` is NA: follow-up ends at 90 days
  (non-null 8,131 → 0).
- **[R3-09]** `urine24` windows end at the last hour, not at a duration used
  as an end. MIIV urine24 stays 1,655 → 1,718; AUMC 1,751 → 1,806.
- **[R3-10..R3-12]** AUMC 8903 arterial SO2 feeds `sao2` (rows 74,123 →
  76,478); `minute_vol` excludes spontaneous 12578 (zero rows 268 → 195);
  `ett_gcs` reads the tube and tracheostomy intervals (0 → 2,207 windows).
- **[R3-13/R3-15]** AUMC death after discharge and SICdb deaths without an
  offset are timed at discharge (SICdb death TRUE 2,095 → 2,154 in the full
  database).
- **[R3-14]** AUMC vasopressor bounds allow high doses (norepi > 3: 0 → 19
  rows).
- **[R3-16]** eICU and SICdb `sbp`/`dbp` carry source channels.
- **[R3-17]** Driving pressure matches PEEP within ±1 h. MIIV rows 9,129 →
  9,034; eICU 5,291 → 5,044.
- **[R3-18]** `plateau_pres` drops plateaus above PIP + 1 or below PEEP
  (HiRID 30,517 → 28,176 rows); `plateau_pres_raw` keeps the charted values.
- **[R3-19]** A HiRID zero dose is a pump marker, not a rate: norepi_rate rows
  17,352 → 16,799, vaso_ind 29,552 → 29,477; 37 boolean HiRID drug sources need
  a positive dose.
- **[R3-20]** MIMIC-III CareVue mcg/min vasopressor rows without a weight are
  NA, not mcg/kg/min.

### F items

F-01..F-31 are listed with their numbers in
`outputs/extraction_audit_r3_receipt_20261104.md`. Examples: AUMC antibiotics
rows 27,568 → 30,200; eICU ammonia no longer divided (median 22.6 → 37.0
µmol/L); MIIV D-dimer FEU not halved (median 1,618 → 2,576); MIMIC-III CareVue
vancomycin < 10 → 1,708 rows; SICdb albumin 171 added; the merged export
expands windows that carry an hours duration (SICdb mech_vent 338 → 6,459).

### Full-dictionary M items

- **Fluid balance.** `fluid_balance` is input minus urine minus non-urine
  output (`other_output_ml`: drains, gastric, stool, blood loss; RRT removal and
  urine excluded) for MIIV, MIMIC-III, eICU, AUMC and SICdb. This replaces the
  round-2 [F1] note. Median hourly balance MIIV 36.0 → 30.1 mL, AUMC 11 → 6,
  SICdb 30 → 25.
- **Rates.** HiRID mass rates sum concurrent syringes per hour; zero doses are
  dropped (fentanyl median 50.6 → 51.8 µg/h); diuretic zero amounts are not
  doses; AUMC continuous rates read running infusions only (flushes and single
  doses out).
- **Ventilation.** `vaso_ind` loads on a minute grid and covers the hour an
  episode ends (SICdb 55,580 → 56,953 hours). A HiRID mech_vent window without
  a level ('-') is not ventilation. MIMIC-III 640 'extubated' rows end
  ventilation; MIMIC/MIIV 'Standby' is not a mode.
- **Mappings.** eICU GCS labels (gcs stays 2,123 → 2,248), base deficit (be
  stays 970 → 1,116), differential percentages only, oxygen flow (rows 9,683 →
  23,379), charted NIBP, HICL dedupe, IV-only route filters for IV-defined
  drugs; MIMIC-III blood-gas items, sao2 without pulse-oximetry 834;
  MIIV 'High flow neb' out of adv_resp, bicarbonate 50803, delirium from the
  overall CAM-ICU result (stays 1,057 → 698); AUMC IABP intervals (rows 2,118
  → 2,886), ASB pressure support (stays 1,899 → 2,020), measured PEEP 8879,
  cardiac output 20955; SICdb inspiratory tidal volume for 2013, manual
  differentials (stays 214 → 370), heart-rate channels; eICU SOFA-2 motor
  response labels (stays 1,816 → 2,030).
- **SICdb perfusor furosemide.** A continuous row's syringe amount is shared
  over its running hours (furosemide-equivalent rows 3,927 → 8,709; hours above
  40 mg 205 → 27).
- **eICU monitor etCO2.** `etco2` reads `vitalperiodic.etco2`; the per-table
  offset merge no longer loses a source beside an empty one (rows 149 → 3,878,
  stays < 10 → 116).
- **MIIV admission type.** `adm` takes the hospital service active at ICU
  intime (the first service when the stay starts earlier); a service chosen more
  than a day before the stay or a second ICU stay no longer loses its type
  (stays 2,440 → 2,999 of 3,000).
- **Bounds.** Arterial pressures and plateau below 1 mmHg are not measurements.

### Documented, not changed (round 3)

- **MIIV ED labs.** Subject/time attribution of NULL-`hadm_id` labs was deferred
  in round 3. Round 5 added bounded single-candidate recovery across loaders;
  ED1 above completes overlapping-window attribution with the rolling rule.
- **MIMIC-III prescriptions** are day-resolution (noon); eMAR does not exist.
- **Lab specimens.** `lact`, `be`, `tco2`, `hbco`, `methb`, `cai` and `o2sat`
  are not arterial-only concepts; arterial-only variables carry
  `arterial_specimen_only`.
- **Charted lab transcriptions** (MIMIC-III crea/hgb/plt/wbc chartevents) stay
  as a second source; hourly aggregation merges same-hour copies.
- **SICdb boolean drug infusions** mark the start hour, as boolean drug
  concepts do in every database.
- **SICdb pulmonary-artery and temperature artefacts** cannot be separated from
  physiology by bounds.
- **eICU dopamine/dobutamine '()' rows** carry no unit and stay unconverted;
  'mg/kg/min' rows outside bounds are dropped, not relabelled.

## 2026-11-03 — extraction audit round 2

### Deliberate changes since v6 (`97f508c6`), confirmed

- **[A1] AUMC P/F and S/F.** `57ed20701` (2026-09-27) stopped resampling
  FiO₂ and PaO₂ a second time on the absolute clock. For admissions that do not
  start on the hour, that second pass had moved observations into the preceding
  patient hour. P/F and S/F therefore change in about half of AUMC hours (median
  about −3), and SOFA-1 respiration is one point higher in about 12% of hours.
  See `docs/qa/aumc_po2_source_repair.md`.
- **[A2] SOFA-2 level, all databases.** `aa5e4c697` (2026-10-22) loads the
  SOFA-2 total and its rolling/last-observation organ states from one aggregate
  callback, as SOFA-1 already did. Native publication no longer recomputes the
  total from point components, which had replaced correct stay maxima. The
  median SOFA-2 rises from about 1 to 5.
- **[A3] MIMIC-IV age.** `f1bb708b2` (2026-10-26) computes age at ICU admission
  (`anchor_age + year(intime) − anchor_year`) instead of the anchor-year age.
  1,032 stays become older (maximum 91 → 96), and eGFR follows.
- **[A4] Other deliberate changes.**
  - SICdb Charlson/Elixhauser are not computed (`d36f0e322`): SICdb records one
    principal diagnosis per case, which describes the reason for admission, not a
    comorbidity burden.
  - The RRT evidence status of an unresolved stay is `indeterminate`, not
    `negative` (`b81c04ad6`).
  - New columns: `icu_death`, `fio2_chart` and `fio2_lab`.
  - NEWS moves with its vital-sign inputs (channel-ranked MAP, the eICU and SIC
    vital-sign repairs).

### Fixed in this round

- **[R2-01]** MIMIC-III: the id-table DuckDB fast path aliases the id column.
  Upper-case parquet returned `ICUSTAY_ID`, so `weight` and then demographics,
  renal and SOFA-2 failed, and publication was refused.
- **[R2-02]** `vaso_ind` covers `seq(start, start + duration)`. The ricu form
  read the duration as an end time and dropped every course that started after
  its own length.
- **[R2-03]** Death and follow-up:
  - `death` is False for survivors on HiRID (at the last observation) and SICdb
    (at ICU discharge), not missing.
  - On AUMC, a discharge to "Overleden" is an ICU death timed at `dischargedat`,
    also when it has no `dateofdeath`.
  - The ICU-episode clip keeps post-discharge rows of `death`.
  - eICU `death` sits at `hospitaldischargeoffset`, and the export issues its
    `death_time`.
  - `mort_28d/90d/365d` and `followup_days_*` are restored for MIMIC-III and
    AUMC, with documented follow-up bounds (see `scores/outcomes.py`).
  - `mort_*` counts all-cause deaths, including after discharge. A stay can
    therefore have `mort_28d` without the in-hospital `death`.
- **[R2-04]** Window concepts without durations (eICU `mech_vent` point
  evidence) are floored to the hour. They no longer sit at minute offsets that
  meet no hourly row.
- **[R2-05]** Batched MIMIC lab and chart loads keep the [−24 h, LOS + 24 h]
  window before derivation. They no longer rely on publication to trim them.
- **[V4]** HiRID: the noradrenaline bolus 1000658 is removed from the infusion
  rate and duration.
- **[V8, F2]** MIMIC-III MetaVision rates and `total_input_ml` drop `Rewritten`
  orders.
- **[V9]** MIMIC-III CareVue 30047/30044 (mcg/min) rates are divided by weight.
- **[G3]** AUMC: 8903 blood-gas SO₂ is removed from `spo2` and `o2sat`.
- **[G4]** AUMC: PaCO₂ 21213 is converted from kPa.
- **[G9]** SICdb: 667 is removed from `bicarb`.
- **[P5b]** AUMC: set tidal volume 8851 is limited to 100–1,500 mL.
- **[D2]** eICU HICL-only orders are read: thiazides, torsemide and
  acetazolamide.
- **[K1]** MIMIC-III: CareVue 582 (HD/CVVHD/CAVH start) is RRT evidence, in
  `concept-dict` and in the `sofa2-dict` overlay that the loader prefers
  (`03cd2c0c6`).
- **[P3]** Driving pressure drops a plateau pressure above the nearest PIP + 1
  (`3bdfcd4a3`).
- **[W1, W2]** Weight reads the further charted channels: MIMIC-III 763,
  580/581, 224639, 226531 (lbs) and `patientweight`; MIIV 226531/224639; eICU
  intake/output body weight after the admission weight. One channel is chosen
  per stay (`608cf549d`, `afd679a73`).
- **[P1]** SICdb: in ICU units 2-4, a set-rate or PressureOverPeep hour under
  propofol is invasive ventilation without an airway interval; the airway-only
  rule stays the strict sensitivity rule (`e47722909`).
- **[V6, V7]** HiRID SOFA cardiovascular scores the dose rate per kg per minute
  (`551aaaab2`). SOFA takes the hour's highest dose and lowest MAP, while the
  exported `*60` dose columns are hourly medians, so a residual 1.4% of AUMC
  hours with a 24 h maximum exported dose of 0.07-0.098 still score 4.
- **[D5]** MIMIC-III prescriptions without a time are placed at noon of their
  start date, as `mimic_abx_presc` already was (`76fb2792e`). They remain
  day-resolution exposures: not for hourly landmarks, and a multi-day order
  marks its first day only.
- **[V3, D3]** eICU: `other_vaso` reads HICL 2839/2087; every eICU
  `medication` source drops `drugordercancelled` orders (`30643d33e`).
- **[V2]** eICU noradrenaline rows in ml/hr without a concentration are not
  converted with a constant (`624e28ba7`).
- **[V1]** eICU stays with a noradrenaline order and no infusion charting get
  `norepi_dur`/`vaso_ind` exposure from the order span. The span is the order
  validity, not pump time, and gives no dose (`fa80e951e`).
- **[D1, D3]** MIMIC-IV loop-diuretic doses add administered eMAR doses not
  already in inputevents (±60 min, same drug); MIMIC-IV diuretic exposures read
  administered eMAR rows instead of prescriptions (`2acfa3c97`).
- **[P4, P9, G6, G7, G8, H5, H6, H7]** (`afd679a73`):
  - Set and total PEEP for AUMC, HiRID, eICU and SICdb.
  - MIMIC-III TCPCV is pressure-controlled ventilation.
  - `o2_flow` for MIIV, MIMIC-III and eICU, and `supp_o2` depends on it.
  - The native-v2 export publishes `o2_flow` in the respiratory module. Its
    `supp_o2` check now accepts flow > 0 L/min as support; before, it dropped
    flow-only claims (eICU demo: 6,651 TRUE hours, 874 rows).
  - `safi` is SpO₂/FiO₂; MIIV/MIMIC-III `tco2` keeps arterial samples.
  - eICU vital signs fill hours without a monitor value from nurse charting.
  - MIIV `sbp`/`dbp` add the arterial line 225309/225310.
  - MIMIC-III CareVue IABP 225 is mechanical circulatory support.
  - MAP−CVP has no derived concept; an analysis computing it should use
    `map_invasive`, not the channel-ranked `map`.
- **[V5]** HiRID infusion rates add concurrent syringes in the hour, and
  syringes less than 5 minutes apart are one episode (`2441cf22b`).
- **[P6]** SICdb tidal volume below 100 mL is missing (`04efe52ae`).
- **[P5]** AUMC `tidal_vol` is expiratory (12277/12360 out). Inspiratory
  minute volume (AUMC 12276, MIMIC-III 6934) is out of `minute_vol`;
  spontaneous minute volume stays pooled (`9b01621e0`).
- **[S8]** HiRID (`86bfe7228`):
  - `adm` comes from the APACHE II/IV group (HiRID-ICU-Benchmark Table 7;
    II 107-114 and IV 199-205 surgical).
  - `neut` reads 24000556.
  - Terlipressin 1000793 is `other_vaso`. Diltiazem stays unmapped for HiRID:
    the 2026-07-17 concept is intravenous only, and HiRID 1000331/1001071 are oral.
  - `driving_pres_controlled` aggregates have one entry per component.
  - `epi_rate`/`epi_dur` keep the perfusor items 1000649/1000650.
  - `ett_gcs` is described as an invasive airway.
- **[S1]** SICdb `adv_resp` reuses the invasive-ventilation windows of
  `mech_vent`, so SOFA-2 respiration can score 3-4 (`63affaa70`). SICdb SOFA-1 is
  a five-organ sum (no GCS); SICdb SOFA-2 has no total, by design.
- **[S6]** eICU orders without a drug name match by HICL for 32 drug concepts.
  The HICL codes are those whose named rows match the concept's name pattern in
  at least 95% of rows; albumin also matches brand names (`63ee291db`).
- **[G5]** P/F pairs the hour's lowest PaO₂ with its median FiO₂. HiRID P/F
  median rises from 184 to 221 mmHg; other databases change by less than 3%
  (`474f34ddb`).
- **[G2]** AUMC 2003-2008 blood gases read the specimen site from list item
  7432; PAP is a mixed-venous sample (`65518683f`).
- **[H4]** `sbp`/`dbp` prefer the invasive channel per hour; HiRID cuff
  600/620 fill hours without an arterial line (`741345867`).
- **[F1]** HiRID fluid counters restart on a drop below half of the day's
  running maximum, and a net balance hour needs both counters on that 12:00 day
  (`d26e0f67c`).

### Documented, not changed

- **[F1]** `fluid_balance` differs by database: HiRID is input minus total
  output, every other database input minus urine; AUMC input is intravenous
  only. Compare balances across databases only stratified.
- **[F3]** MIMIC-IV 3.1 has inputevents for 42% of 2020-2022 stays (other years
  95-96%). `total_input_ml` cannot describe that period.
- **[K3]** eICU hourly urine is the volume charted in that hour. Intermittent
  records are not spread backwards (the urine assessment does not assume a
  distribution).
- **[S2]** SOFA-2 components carry forward within the stay without a 24 h cap,
  then take the 24 h worst value. A 24 h-capped recomputation is 2-3% lower.
- **[S3]** SICdb `epi_rate` keeps continuous infusions only (264 of 913 cases
  with adrenaline); single pushes are not rates.
- **[S4]** HiRID and SICdb `mech_vent` are sparse state records; use
  `vent_ind` for ventilation exposure.
- **[S5]** SICdb CVP coverage falls from 64% to 36% across admission years.
  Stratify CVP analyses by year.

## 2026-11-07 — formal inputs, receipts and optional configuration gate before reads [B-SLPUB-FORMAL]

Formal input planning (including snapshot and verify replans) and independent
run receipts now gate every supplied input root through the full publication
closure before reading conversion manifests. PENDING and REFUSED failures keep
their typed reasons, including flat-only read sets. Dictionary overlays and
REQUIRED_LAYOUT files must live outside the database and linked/provenance
closures; a seal work_root outside those closures remains valid. The wrapper
passes all spec roots to the staged boot, which repeats dictionary containment
checks when binding, rechecking and starting workers. No extracted values change.
