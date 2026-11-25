# Extraction resource strategy

EasyICU prefers measured one-shot execution, then a recorded batched plan.
"Largest tested batch" is not proof of globally fastest execution or the
minimum feasible partition count. Timings and failure bounds are specific to
the implementation, source layout and runtime envelope that produced them.
Patient batching is a fallback for insufficient memory, not the normal path.

## Stable user contract

1. The app, CLI and `extract_database` default to **75% of effective total
   memory** in MiB. The effective total is capped by the cgroup-v2 limit when
   present. The stop-bound executor and process-tree RSS guard apply by
   default. Automatic planning also respects available memory when it is
   lower than the detected budget. The Advanced extraction settings control accepts a budget in
   MiB or a blank value for the detected default. A value above the detected
   limit requires confirmation. Override the budget with
   `easyicu extract --memory-budget-mb` or
   `extract_database(resource_budget_mb=...)`. Set an explicit budget
   for a reproducible release across hosts.
2. If every selected module has a full-cohort measurement and the largest
   measured process-tree peak plus 10% launch headroom fits, EasyICU runs the
   entire selected cohort in one shot.
3. Multiple modules run sequentially in isolated workers. Each module therefore
   follows its own measured strategy: a batch-only module must not force a
   measured one-shot module in the same request to repeat source scans. The
   aggregate request plan remains a conservative summary, not the execution
   batch applied to every module.
4. If available memory is below the threshold, EasyICU falls back to patient
   batches and tells the user the available memory, required threshold, expected
   speed penalty, and how to restore the fastest mode. A measured batch profile
   overrides the historical three-scan heuristic when real evidence proves that
   larger batches cross the memory contract. The selected batch is the largest
   successful measured size, not an arbitrary small default.
5. If memory is sufficient, no cleanup warning is shown.
6. An explicit user `batch_size` remains authoritative in the public API. The
   formal selected-module release launcher blocks this override unless the
   operator supplies both an explicit acknowledgement and an audit reason.
7. A measured light-module profile never authorises an unmeasured module. Mixed
   requests retain the conservative full-cohort guard for every module without
   its own measurement; the AUMC SOFA-2 measurement below therefore does not
   authorise one-shot or 5,000-stay batching for another AUMC module.
8. The resource budget owns the lower-layer worker configuration as
   well as the stay batch. At 8,192 MiB this means one internal worker, one
   Arrow/DuckDB thread, a 2,048 MiB DuckDB limit and a 512 MiB resolver cache.
   The output manifest records these values. App and CLI receipts also
   record the budget source and the detected memory envelope.
9. The API now executes the recorded plan with **fixed batches by default**.
   It does not grow later batches using the host's available RAM. Explicit
   adaptive growth is experimental and uses the available-memory planner.
   It cannot be combined with an explicit resource budget.
   A batched API request with an explicit budget requires an output directory and streaming;
   leaving `stream_output_batches=None` automatically enables streaming for
   batched disk exports. An in-memory full-module return is not covered by the
   measured streaming contract. `resource_budget_mb` covers the whole caller
   process tree, as an external cgroup counts the job's processes. The guard
   samples the caller, the module worker and all other descendants in one
   snapshot per poll. On Linux it follows every thread's procfs children and
   sums resident `statm` pages, including shared pages in each process's RSS.
   It uses psutil on macOS, Windows or Linux without procfs children support.
   After each sample it waits up to 50 ms. It stops the worker
   when current RSS plus any increase since the previous sample reaches
   87.5% of the fixed budget (7,168 MiB at 8,192 MiB). For modules whose
   strongest full-cohort evidence is a stop bound, the threshold is 84%.
   This leaves 559 MiB at the 8 GiB tier and 838 MiB at the 12 GiB tier
   before the respective external stop lines, compared with an observed
   overshoot of 453.3 MiB. These modules use one resolver worker, up to four
   Arrow/DuckDB threads under the CPU and memory-tier caps, and a DuckDB
   memory ceiling of 2,048 MiB.
   Wide-table median queries process at most two value columns at a time
   to limit aggregate state outside the DuckDB buffer ceiling.
   The guard removes the stopped attempt's unpublished output and spill files.
   The first retry uses the smaller of half the attempted batch and
   `floor(attempted_size * 0.60 * threshold / observed_peak)`. Each later trip
   halves the batch, with a floor of one stay. Retries always use fixed
   boundaries and restart the module. A trip at the floor, on an explicit
   batch size, or without a streaming destination raises a typed error.
   Module manifests and downgrade events include the measured tree, its RSS
   peak, and separate caller RSS and worker-subtree RSS samples from the
   same poll. The caller's own cgroup v2 `memory.current` and `memory.peak`
   appear as `cgroup_memory_current_mb` and `cgroup_memory_peak_mb`. An
   unavailable current value is null and carries
   `cgroup_memory_unavailable_reason`. Cgroup values are diagnostic and the
   projected tree RSS drives the stop decision. The receipt records the
   maximum sample duration as `rss_sample_ms` and reports
   `effective_poll_ms` when the measured period reaches 100 ms. It also
   includes `guard_code`, the threshold, retry sizes, and planned and
   executed batch counts. A guarded run that completes without a trip records
   `resource_budget_rss_monitored`. An external
   enforced stop remains necessary for formal profiling because RSS sampling
   cannot bound allocations between polls.
10. eICU vitals and ventilator use fresh processes for streamed batches and
    defer assembly until the last child exits. Module manifests record batch
    isolation and deferred assembly.
11. Sepsis-3 reads the completed score and suspected-infection outputs by stay,
    including when any producer or the derivation uses fixed batches. An
    incomplete upstream producer raises a typed dependency error naming the
    module. When an upstream module was neither selected nor published, a
    selected-module run can still stage it through its own streamed producer.
12. Known issue in 0.1.5 (module-subset exports): native-v2 publication of
    longitudinal modules needs `outcome` (ICU length of stay as the time
    bound), and eICU `ventilator` also needs `demographics` (age for the
    tidal-volume check), published in the same output folder. Export them in
    the same scope. Both are checked only at publication, after extraction has
    finished. A missing `outcome` raises the typed
    `native_export_time_bounds_dependency_missing` (dependency module
    `outcome`). A missing `demographics` for eICU `ventilator` raises a plain
    `ValueError` ("eICU ventilator publication requires demographics.parquet
    ..."). The default module selection includes both. A typed dependency
    error with a pre-extraction check is planned for the next release.

The machine-readable owner is `easyicu.api.extraction.plan_extraction_resources`.
Its stable reason codes are:

- `measured_profile_fast_path`
- `measured_profile_fastest_safe_batch`
- `measured_profile_insufficient_memory`
- `calibrated_fast_path`
- `unmeasured_profile_memory_guard`
- `explicit_batch_size`
- `resource_budget_rss_downgrade` (retry telemetry)
- `resource_budget_rss_floor_exhausted`, `resource_budget_rss_explicit_batch`
  and `resource_budget_rss_streaming_unavailable` (terminal guard reason codes)

The legacy reason code `measured_profile_fastest_safe_batch` remains stable
for callers; it denotes the registered measured plan, not an optimality proof.

At full eICU-CRD cohort scale (200,850 stays and above), an externally stopped
or guard-stopped one-shot supplies a lower bound on peak RSS. When the bound
exceeds a completed peak or is the only evidence, the module starts batched.
The planner scales the 12,550-stay completed vitals pilot down by the ratio of
the guard threshold to the stop bound, capped at the pilot size. The receipt
stores the bound in `one_shot_stop_lower_bound_mb`. Completed chemistry at
9.17 GiB supersedes the prior 7.29 GiB bound and qualifies for one-shot under
a 12 GiB budget.

The full-cohort measurements at `19cc25dba` used a 12 GiB no-swap cgroup and
four workers. The older chemistry and vasopressor stops came from the 8 GiB
no-swap cgroup at `d93795ce4`.

On a shared server under load at a 12 GiB budget and four cores, measured eICU runtimes were approximately 3.3 h for vitals, 2.1 h for other_scores and 17 min for ventilator.

| Module | Completed peak (GiB) | Stop lower bound (GiB) |
|---|---:|---:|
| Chemistry | 9.17 | 7.29 |
| Blood gas | 6.45 | |
| Hematology | 4.61 | |
| Demographics | 1.58 | |
| Renal urine chemistry | 2.29 | |
| Outcome | 1.12 | |
| Ventilator | | 11.14 |
| Vitals | | 10.74 |
| Vasopressors | | 7.28 |

Longitudinal native-v2 publication requires ICU length-of-stay evidence.
If `outcome.los_icu` is unavailable, publication raises
`NativeExportTimeBoundsDependencyError` with dependency module `outcome`.

## MIMIC-IV v3.1 full-cohort measurements

Scope: 94,458 ICU stays, one module per isolated process, native-v2 output on
external storage. The required available-memory threshold is the measured peak
process-tree RSS multiplied by 1.10. Times are extraction/package measurements,
not promises for different disks, CPUs, source layouts, or EasyICU revisions.

| Module | One-shot time | Measured peak RSS | Automatic one-shot threshold |
|---|---:|---:|---:|
| demographics | 2.4 s | 808.5 MiB | 0.87 GiB |
| outcome | 2.5 s | 1,344.3 MiB | 1.44 GiB |
| blood_gas | 5.4 s | 1,658.2 MiB | 1.78 GiB |
| vasopressors | 13.2 s | 2,060.8 MiB | 2.21 GiB |
| hematology | 27.3 s | 2,620.9 MiB | 2.82 GiB |
| chemistry | 60.3 s | 2,651.5 MiB | 2.85 GiB |
| ventilator | 78.7 s | 1,633.8 MiB | 1.76 GiB |
| vitals | 107.3 s | 3,544.4 MiB | 3.81 GiB |
| renal | 281.7 s | 7,362.0 MiB | 7.91 GiB |
| respiratory | 73.1 s | 5,077.9 MiB | 5.46 GiB |
| medications | 88.7 s | 6,749.9 MiB | 7.25 GiB |
| neurological | 70.9 s | 4,604.9 MiB | 4.95 GiB |
| circulatory | 334.4 s | 4,721.5 MiB | 5.07 GiB |
| sepsis_shared | 21.7 s | 4,627.9 MiB | 4.97 GiB |
| other_scores | 190.6 s | 4,821.9 MiB | 5.18 GiB |
| sofa1_score | 165.5 s | 6,259.9 MiB | 6.72 GiB |
| sofa2_score | 437.7 s | 6,315.5 MiB | 6.78 GiB |
| sepsis3_sofa1 | 267.9 s | 5,749.6 MiB | 6.18 GiB |
| sepsis3_sofa2 | 428.7 s | 7,286.7 MiB | 7.83 GiB |

All 19 public modules now have full-cohort evidence. At 8 GiB currently
available, any subset including the complete 19-module selection receives the
one-shot fast path and no cleanup warning. The strictest module is `renal`,
which requires 8,098.2 MiB available after applying the 10% headroom rule. A
user extracting only full-cohort `blood_gas` still needs just 1,824.0 MiB and
therefore receives one-shot with 2 GiB available.

The eight-module production-shaped one-shot run took 359.7 seconds versus
522.4 seconds for the corresponding streamed run (1.45x faster), with a maximum
process-tree RSS of 3,544.4 MiB. The exact-clean ventilator verification at
commit `59f775e` took 78.7 seconds one-shot versus 197.5 seconds in fixed 5,000
stay batches; both published 963,266 rows and matched bidirectionally under
`EXCEPT ALL` (0/0).

The new 8 GiB profiling pass used a 7,447 MiB process-tree hard stop, two
DuckDB threads and a 2 GiB DuckDB memory limit. All 11 previously unmeasured
modules completed without triggering the stop. Logs show stable repeated
bucket scans inside `other_scores`, SOFA-2 and Sepsis-3 dependency graphs.
Those are code-level I/O/cache optimisation candidates; patient batching would
repeat the scans and is not the preferred speed fix while one-shot fits.

## MIMIC-III partial full-cohort measurements under the 8 GiB contract

Scope: 61,532 ICU stays with the same 7,447 MiB hard stop, two DuckDB threads,
2 GiB DuckDB limit and external output/spill. Thirteen modules have successful
one-shot evidence and medications has a measured batch profile; the remaining
five score/Sepsis modules retain the unmeasured guard.

| Module | Time | Peak RSS | Fastest verified mode |
|---|---:|---:|---|
| demographics | 12.2 s | 1,008.5 MiB | one-shot |
| outcome | 1.8 s | 612.3 MiB | one-shot |
| blood_gas | 8.2 s | 1,936.3 MiB | one-shot |
| hematology | 14.1 s | 2,637.5 MiB | one-shot |
| chemistry | 24.6 s | 2,823.9 MiB | one-shot |
| vasopressors | 111.9 s | 7,415.4 MiB | one-shot |
| ventilator | 91.9 s | 2,220.9 MiB | one-shot |
| vitals | 68.3 s | 6,577.7 MiB | one-shot |
| renal | 210.3 s | 6,231.2 MiB | one-shot |
| respiratory | 96.1 s | 7,182.0 MiB | one-shot |
| neurological | 39.0 s | 6,044.1 MiB | one-shot |
| circulatory | 447.1 s | 6,159.8 MiB | one-shot |
| sepsis_shared | 11.1 s | 5,659.3 MiB | one-shot |
| medications | 384.0 s | 7,236.8 MiB | 31,000 stays (2 batches) |

MIMIC-III medications one-shot ended without a worker manifest after an
observed 6,972.3 MiB lower-bound peak. A 40,000-stay candidate was then stopped
at 7,458.9 MiB, while 31,000 completed at 7,236.8 MiB. The streamed outcome
partition defect found during this search was repaired at the public concept
boundary; the fresh 31,000 + 30,532 package has 61,532 outcome rows and matches
the one-shot output under bidirectional `EXCEPT ALL=0/0`.

## HiRID corrected renal one-shot under the 8 GiB contract

At commit `273d20df` (2026-09-06), the HiRID public-reference AKI rate-source
repair passed a full 33,905-stay, one-module native-v2 benchmark under the
existing deterministic 8,192-MiB execution envelope. The process scope enforced
`MemoryMax=8G`, no swap, and the existing 7,447-MiB external RSS stop. No patient
batch subdivision was used. External process-tree RSS peaked at 3,483.5 MiB
(PSS 3,414.5 MiB); internal module RSS was 3,231.3 MiB. Extraction took 243.3 s
(232.4 s for the module, 244.093 s including the external launcher).

Only `hirid/renal` gains a measured profile, using the larger external peak:
3,831.85 MiB including 10% headroom. Other database/module policies are unchanged.
This is minimum batch count (one), not proof of globally optimal runtime.
The 1,796,864 output rows and 33,897 represented stays match the old renal file;
only the five expected urine/reference AKI value columns changed. All other
columns, including creatinine, RRT, urine values and quality rates, match exactly.
Reference urine stages reconstructed from quality rates have zero mismatches.
The raw cohort has 33,905 stays; the historical outcome file has 33,904 rows
and is only the launcher's planning count, not an exclusion from extraction.

Local evidence: `00-data-foundation/easyicu_full6_runs/candidates/`
`hirid_rate_fix_273d20df_DRifkq/benchmark_memory.json` and
`benchmark/resource_benchmark_provenance.json`. The benchmark is non-sealable;
a fresh formal refresh must use this registered profile without a batch override.

## Historical eICU full-cohort measurements under the 8 GiB contract

Scope: 200,859 ICU stays, one module per isolated process, two DuckDB threads,
2 GiB DuckDB memory limit, native-v2 output and temporary spill on external
storage. The one-shot admission threshold is measured process-tree RSS times
1.10. The hard profiling stop was 7,447 MiB, which is the largest observed RSS
that can retain 10% headroom inside 8,192 MiB currently available.

Twelve modules completed one-shot in this measurement. The current planner
uses the later peak and stop evidence above for the modules it covers.

| Module | One-shot time | Peak RSS | Automatic threshold |
|---|---:|---:|---:|
| demographics | 3.0 s | 1,194.6 MiB | 1.28 GiB |
| outcome | 2.6 s | 1,114.3 MiB | 1.20 GiB |
| blood_gas | 7.3 s | 1,104.6 MiB | 1.19 GiB |
| hematology | 18.5 s | 3,024.5 MiB | 3.25 GiB |
| chemistry | 38.1 s | 5,381.2 MiB | 5.78 GiB |
| vasopressors | 21.0 s | 5,517.3 MiB | 5.93 GiB |
| ventilator | 105.4 s | 7,435.9 MiB | 7.99 GiB |
| vitals | 158.1 s | 5,362.4 MiB | 5.76 GiB |
| renal | 438.1 s | 6,354.4 MiB | 6.83 GiB |
| medications | 175.9 s | 7,320.6 MiB | 7.86 GiB |
| neurological | 88.8 s | 5,073.9 MiB | 5.45 GiB |
| sepsis_shared | 11.8 s | 4,977.7 MiB | 5.35 GiB |

Five modules crossed the one-shot contract and therefore use the fastest
successful measured batch instead:

| Module | One-shot evidence | Fastest verified batch | Batched time | Batched peak RSS |
|---|---:|---:|---:|---:|
| respiratory | stopped at 7,576.3 MiB | 50,000 stays (5 batches) | 251.7 s | 6,252.8 MiB |
| circulatory | stopped at 7,941.3 MiB | 50,000 stays (5 batches) | 494.7 s | 6,172.8 MiB |
| other_scores | stopped at 7,797.5 MiB | 67,000 stays (3 batches) | 436.3 s | 6,512.3 MiB |
| sofa1_score | stopped at 7,631.4 MiB | 67,000 stays (3 batches) | 512.5 s | 6,316.5 MiB |
| sepsis3_sofa1 | stopped at 7,475.6 MiB | 67,000 stays (3 batches) | 586.9 s | 6,294.5 MiB |
| sofa2_score | old one-shot invalidated after IMV update | remeasurement required | — | — |
| sepsis3_sofa2 | old one-shot invalidated after IMV update | remeasurement required | — | — |

The pre-2026-09-04 measurements for `sofa2_score` (6,926.6 MiB) and
`sepsis3_sofa2` (6,268.4 MiB) were quarantined because the eICU IMV
ascertainment update changed their respiratory dependency. After per-partition
process isolation and dependency fixes, 30k, 29k and 28k candidates still
crossed the 7,447 MiB hard stop on event-dense batches. The complete 25k
benchmark-only closure passed: external process-tree RSS was 6,750.1 MiB,
while the more conservative internal module sampler recorded 6,800.3 MiB.
That run nevertheless inherited host-sized lower-layer defaults despite its
8,192-MiB planning input. It is now diagnostic evidence only; the registry
keeps both modules invalidated until the corrected execution envelope has a
complete replacement receipt.

This measurement recorded 50,000-stay batches for `respiratory` and
`circulatory`, and 67,000-stay batches for the three other modules with
successful batch profiles. Mixed requests use each selected module's own
evidence and execute its own planned batch size.

The formal selected-module release launcher fixes its default planning budget
at 8,192 MiB for reproducibility even on a very large server. Use
`EX-A03_refresh_selected_modules.py --plan-only` to inspect the complete
database-by-module plan without cloning a candidate or opening raw data.
The audited direct-refresh allowlist includes `demographics`, `outcome`,
`renal`, `respiratory`, `sofa1_score`, and `sofa2_score`. A demographics
refresh is self-contained; the score and sepsis dependency closures remain
explicit for respiratory and SOFA refreshes. Unselected module Parquets must
remain byte-identical to the sealed source package.

The physical-layout A/B found that contiguous 25,000-stay respiratory batches
took 234.2 seconds at 6,061.4 MiB versus 251.7 seconds at 6,252.8 MiB for the
production interleaved 50,000-stay path: only 6.9% faster despite more effective
Parquet pruning. Increasing the SOFA resolver cache from 512 MiB to 1 GiB was
safe and reduced the observed run from the production-default 512.5 seconds to
490.6 seconds (4.3%); 1.5 GiB showed no additional first-batch reuse and was
stopped. The product does not automatically enable the 1 GiB candidate. These
are optimisation diagnostics, not a new semantic output contract.

## AUMC status under the 8 GiB contract

The sealed AUMC extraction was not batched: it processed all 23,106 stays in one
shot on a server with 385,972.7 MiB (about 377 GiB) assigned memory. Its
process-tree peak was
28,439.5 MiB; the in-process module sampler recorded 14,300.9 MiB for SOFA-1
and 26,363.6 MiB for SOFA-2. It therefore proves that one-shot works on that
large server, but it does not prove that one-shot fits a 16 GiB or 8 GiB
machine.

That release also recorded each isolated module's peak. Twelve modules remain
outside the later IMV/SOFA semantic repair and already fit the 8-GiB contract,
including 10% launch headroom. They therefore retain the measured full-cohort
one-shot path instead of inheriting the generic 5,000-stay guard.

| Module | One-shot time | Measured peak RSS | Threshold with 10% headroom |
|---|---:|---:|---:|
| demographics | 0.4 s | 210.1 MiB | 231.1 MiB |
| outcome | 0.3 s | 193.5 MiB | 212.9 MiB |
| blood_gas | 11.7 s | 2,207.2 MiB | 2,427.9 MiB |
| hematology | 78.9 s | 2,060.8 MiB | 2,266.9 MiB |
| chemistry | 74.9 s | 1,665.7 MiB | 1,832.3 MiB |
| vasopressors | 7.4 s | 2,253.5 MiB | 2,478.9 MiB |
| vitals | 73.5 s | 4,101.1 MiB | 4,511.2 MiB |
| renal | 67.2 s | 4,101.8 MiB | 4,512.0 MiB |
| medications | 29.5 s | 3,782.0 MiB | 4,160.2 MiB |
| neurological | 13.1 s | 2,035.7 MiB | 2,239.3 MiB |
| circulatory | 29.6 s | 3,677.6 MiB | 4,045.4 MiB |
| sepsis_shared | 1.3 s | 1,531.7 MiB | 1,684.9 MiB |

Three non-SOFA owners cannot use those measurements as an 8-GiB one-shot
authority: `respiratory` peaked at 28,893.8 MiB, `ventilator` at 14,020.3 MiB,
and `other_scores` at 15,553.3 MiB. `respiratory` and `ventilator` now use the
current measured batch profiles below; `other_scores` is also measured below.
None of these three now relies on the generic 5,000-stay safety guard.

The full AUMC `respiratory` owner was measured separately because its 15
concepts are materially heavier than the respiratory subset consumed by SOFA.
The first implementation retained Arrow/native writer pages while the next
patient batch was running, so 8,000, 7,000 and 6,000 candidates all crossed the
7,447-MiB hard stop late in extraction. The corrected path writes each batch in
a fresh process, defers bounded Parquet merging until all extraction children
have exited, and then runs native-v2 publication separately. At commit
`0e2b2dd0`, 5,000 completed all five partitions in 836.0 seconds. The external
whole-run peak was 6,996.6 MiB; the conservative largest internal batch sample
was 7,254.6 MiB, so the registry threshold is 7,980.1 MiB after 10% headroom.
Those larger failures predate the final deferred-merge implementation. Five
partitions are verified for `0e2b2dd0`; fewer partitions have **not** been ruled
out on that implementation. Re-test larger balanced partitions before making
a minimum-batch claim.

The final native-v2 table retained all 2,537,113 sealed row keys. Sixteen of 17
physical columns had identical logical multisets. The only change was
`ecmo=True` at stay 16292, hour 23: raw `procedureorderitems` contains the
explicit `ECMO - aPTT controle` source at 23.8 hours, and an independent
single-stay extraction reproduced the same value. This is a corrected old
source-evidence omission, not a partition-boundary artifact.

The AUMC `ventilator` boundary was then measured without batch-process
isolation because its same-process writer remained stable. The rounded
two-partition candidate of 12,000 stays crossed the 7,447-MiB hard stop at
7,473.0 MiB. The 8,000-stay candidate completed three partitions in 395.9
seconds (392.6 seconds in module extraction), with a 6,025.4-MiB external
process-tree peak and a lower 5,704.1-MiB internal module peak. Its admission
threshold was therefore 6,627.9 MiB after 10% headroom. Three partitions were
verified; failure at 12,000 does not exclude two balanced partitions of 11,553.

All 1,445,236 native row keys, schema fields and 12 raw/base concept columns
matched the sealed release. The only logical differences were 43 `vent_mode`,
67 `vent_breath_seq`, and 36 `driving_pres_controlled` values. These are the
effect of commit `095159ef`, which made hourly categorical `first`
deterministic. That earlier acceptance was insufficient: two separate axes
could select different native records at the same time and invent a hybrid
mode. Repeating the production algorithm was not an independent semantic
check. The source-selection repair and its independent raw oracle are
described in `extraction_review_fixes_20260905.md`. A separately reproduced
AUMC tidal-volume pre-resampling defect also requires a fresh module receipt;
the old timing and equality statement above are historical, not acceptance
of the corrected implementation.

The corrected `a86b4fd6` implementation subsequently completed the full cohort
with fixed 8,000/8,000/7,106 batches: 402.636 seconds including publication,
6,281.5 MiB external RSS, and a 6,909.65 MiB admission threshold. The full raw
mode and tidal-volume oracles pass, and all 11 unaffected base fields are
unchanged. See `extraction_review_fixes_20260905.md` for the intentional
tidal-volume corrections, precision contract and non-sealable candidate paths.

Finally, the AUMC `other_scores` rounded two-partition candidate of 12,000
stays crossed the same hard stop at 7,576.7 MiB after 68.1 seconds. The 8,000-
stay candidate completed three partitions in 439.1 seconds (436.3 seconds in
module extraction), with a 7,069.1-MiB external process-tree peak and a lower
6,738.9-MiB internal module peak. Its admission threshold is 7,776.0 MiB after
10% headroom. The published table contained 2,580,685 unique stay-hour rows
from all 23,106 stays; schema, keys, qSOFA, SIRS, MEWS and NEWS were exactly
equal to the sealed release in both multiset directions. Three is a verified
partition count, not a minimum proof: 11,553/11,553 was not tested. No additional
process-isolation mechanism was needed for the tested 8,000-stay plan.

Under the deterministic 8,192-MiB worker envelope, a first combined benchmark
showed that AUMC SOFA-1 could finish at 8,000 stays per batch, but its later
SOFA-2 step crossed the hard stop, so that partial run was not registered. A
dedicated boundary test then rejected the smallest rounded two-partition
candidate, 12,000 stays, at 7,472.3 MiB after 31.7 seconds. The dedicated
8,000-stay closure completed in three partitions (8,000/8,000/7,106): the
external process-tree peak was 6,535.4 MiB and `sofa1_score` took 574.9
seconds. This verifies three partitions under the 8-GiB contract, not the
minimum possible count. Two balanced 11,553-stay partitions remain untested;
even candidates with the same partition count can have different runtimes.

The SOFA-1 candidate preserves exactly the sealed 2,871,000 row keys and all
six component values. Its total is recomputed from those components on every
row; the sealed total differed from that formula on 2,349,193 rows because it
had previously been consolidated independently. The corrected standard
SOFA1-based Sepsis-3 output contains 6,900 positive event rows versus 6,707 in
the sealed package after first-event times are recomputed. Only
`sofa1_score.parquet` and `sepsis3_sofa1.parquet` changed; all other AUMC
module Parquets were SHA-identical. The 8,000-stay policy is therefore
registered only for these two modules.

The exact post-semantics SOFA-2 boundary search rejected both 7,000 stays
(7,714.9 MiB external process-tree RSS) and 6,000 stays (7,607.4 MiB). The
5,000-stay run at commit `2964e85a` completed all five partitions
(5,000/5,000/5,000/5,000/3,106) and the downstream Sepsis-SOFA2 closure. The
external monitor recorded 6,434.0 MiB over 942.9 seconds; the more conservative
module sampler recorded 6,583.5 MiB for `sofa2_score` over 927.2 seconds.
The registry uses that higher peak plus 10% headroom, yielding a 7,241.9-MiB
admission threshold. Thus 5,000 is the largest verified safe batch among
the tested 1,000-stay candidates, not a generic AUMC default.

The first normal-imputation implementation retained 124,393 hours created
only by the dense gap grid. A source-assessment marker now prevents those
synthetic empty hours from becoming scores: 33,018 were removed. The final
candidate has 2,679,032 SOFA-2 rows over 23,104 stays. Its 91,375 keys not
present in the old complete-case-oriented package are real component-owner
assessment times at which all six domains were unavailable; their primary
score is zero and their availability receipts remain false. This keeps them
distinguishable from the 251 fully available normal zero-score rows.

A read-only comparison against the sealed package found byte changes in only
`sofa2_score` and its experimental downstream `sepsis3_sofa2`; the other 17
AUMC module Parquets were SHA-identical. On common keys, coagulation, liver,
cardiovascular, CNS and renal values and receipts were identical. Respiratory
value/observed/available differed at one key, as expected from the corrected
worst-state/IMV publication rule. All 2,679,032 totals equal the receipt-aware
sum of the six components, range from 0 to 19, and no receipt-disclaimed row
has a non-zero total. The measured 5,000-stay policy is registered only for
`sofa2_score` and `sepsis3_sofa2`; no evidence here changes the strategy or
content of another AUMC module.

### AUMC numericitems bucket-cache benchmark (2026-09-20)

Profiling the current v6 closure showed that repeated physical scans of the
977,625,612-row AUMC `numericitems` table, rather than the patient-side pandas
operations, dominated runtime. A 1,000-stay respiratory profile spent 35.0 of
41.5 profiled seconds in ten partition-directory reads. The source table was
therefore materialised once as 64 DuckDB-hash itemid buckets with
`scripts/build_itemid_bucket_cache.py`. The build used a 2-GiB DuckDB limit,
two threads, and took 297.6 seconds. It preserved all 977,625,612 rows and the
15-column schema. A full order-independent fingerprint also matched exactly:
`bit_xor(hash(row))=15715576969709351166` and
`sum(hash(row))=9017066009531723350620441766` on both layouts.

At commit `50ddf673`, the same fixed 5,000-stay, 8,192-MiB benchmark completed
the current respiratory/SOFA closure in 681.3 seconds. `respiratory` fell from
1,182.2 to 163.6 seconds (7.2x) while retaining 2,537,136 pre-publication rows;
after applying the same native-v2 time boundary, its 2,537,110 published rows
had zero differences in both multiset directions. SOFA-1 took 174.3 seconds,
SOFA-2 took 316.1 seconds, and the two Sepsis consumers took 5.1 seconds each.
Peak RSS remained below the 8-GiB contract: 7,095.6 MiB for respiratory,
3,504.4 MiB for SOFA-1, and 6,750.4 MiB for SOFA-2.

This optimisation changes only the physical source layout. It does not justify
one-shot AUMC extraction: respiratory still uses 86.6% of the 8-GiB envelope
before headroom, and no larger post-cache batch has passed the formal boundary.
The existing module-specific batches therefore remain in force. Formal refresh
provenance validates and embeds the bucket build receipt, including the source
file inventory, so a stale cache fails closed before raw extraction begins.

## Evidence and limits

- Eight-module benchmark:
  `/Volumes/外置硬盘/tmp/easyicu-light-native-all-c35zNOsy/benchmark_result.json`
- Exact-clean ventilator one-shot/stream invariance:
  `/Volumes/外置硬盘/tmp/easyicu-ventilator-invariance-fix-59f775e/verification_result.json`
- MIMIC-IV remaining 11-module 8 GiB receipts:
  `/Volumes/外置硬盘/tmp/easyicu-6db-resource-profile-30f5228-ak9lbI/mimiciv/`
- Persistent MIMIC-IV audit and limitations (local workspace evidence, not
  repository source): workspace-root
  `task_logs/20260827_mimiciv_19_module_resource_standard.md`
- MIMIC-III partial receipts and partition repair:
  `/Volumes/外置硬盘/tmp/easyicu-6db-resource-profile-30f5228-ak9lbI/mimiciii/`
  and workspace-root
  `task_logs/20260827_mimiciii_partition_boundary_repair.md`
- eICU 19-module process-tree receipts and A/B outputs:
  `/Volumes/外置硬盘/tmp/easyicu-6db-resource-profile-30f5228-ak9lbI/eicu/`
- Persistent eICU audit and limitations (local workspace evidence, not
  repository source): workspace-root
  `task_logs/20260827_eicu_19_module_resource_standard.md`

These measurements support resource selection only for the listed MIMIC-IV,
MIMIC-III, eICU and AUMC modules and cohort ceilings. They do not establish a
safe threshold for an unlisted module or database. Add a new production
profile only after a clean full-cohort run records commit identity, cohort size,
elapsed time, process-tree peak RSS, output validity, and partition-invariance
evidence where batching can affect semantics.

For a registered batch profile, 8 GiB remains the measured baseline rather
than a permanent batch-size ceiling. When more memory is currently available,
the planner increases the batch continuously from that baseline. It charges
the full observed peak-per-stay, including 10% headroom, against only the memory
above 8 GiB and rounds down to 5,000 stays. This deliberately conservative
model lets 12/16/32/64-GiB environments use fewer scans and eventually one
shot, while an 8-GiB formal run keeps the exact measured batch.
