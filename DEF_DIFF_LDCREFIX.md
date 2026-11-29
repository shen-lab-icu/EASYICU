# MIMIC creatinine implementation fixes

## Scope

S3036a validates MIMIC-III KDIGO creatinine input against the ICU scaffold and requires a finite clock. The alias receipt counts a row with both defects once. `n_rows` counts retained output rows.

S2995 is **covered by natbnd**. At `3d0b5b9e2`, `src/easyicu/concept/__init__.py:6662` admits the native request to the shared bounds filter. Lines 6720–6731 apply the inclusive 0–25 mg/dL range registered at `src/easyicu/data/concept-dict.json:4638` before native source preference at lines 6843–6857 and alias publication at `src/easyicu/concept/callbacks.py:9523`. The `natbnd` integration is on a separate branch.

## Native alias forwarding

The pinned base, `4c6841374`, sends the explicit `interval=None, aggregate=False` KDIGO creatinine alias request to an hourly dependency. The original ldcreattr comparison used `8f3321cef`, which includes native forwarding from `f5310b16e` and `dc2ad4c54`. A detached replay applied S3036a to that comparator tree so the publication guard could be measured on event clocks.

On the forwarding tree, the MIMIC-III native alias dropped from 465,900 to 464,920 rows and retained all 53,810 valid ICU stays at r10. The receipt confirmed 464,920 retained rows in `n_rows` and 980 rejected rows in `n_rejected_rows`, both at r10. Its default hourly request retained 464,090 rows across 53,810 stays, with fewer than ten rejected rows at r10. The comparison excludes missing stay keys from stay counts.

## D1 replay

The ldcreattr comparator uses the stock mimic-code references, then applies the independent terminal replay and the lab and chart bounds witnesses. All four database and tree combinations below returned **MISMATCH**.

| Tree | Database | Raw exact rate | Keyed residual against bounded terminal, r10 |
|---|---|---:|---:|
| Pinned base plus S3036a | MIMIC-IV | 0.24% | 1,667,660 |
| Pinned base plus S3036a | MIMIC-III | 0.0% | 913,310 |
| ldcreattr comparator tree plus S3036a | MIMIC-IV | 84.72% | 90 |
| ldcreattr comparator tree plus S3036a | MIMIC-III | 2.7% | 130 |

The direct replays on the pinned branch compare hourly alias keys to the native reference. On the ldcreattr comparator tree, the bounds witnesses leave fewer than ten unexplained keyed slots per database at r10. S2995 is still present on that tree.

## Full-cohort counts on the pinned branch

`Hourly` uses public API defaults for interval and aggregation. `Native` requests `interval=None, aggregate=False` with the default aligned clock. Counts are floored to tens and represent rows and distinct non-null stays. Each pair shows base → head. MIMIC-III uses the projected-table PostgreSQL diagnostic.

| Database | Concept | Hourly rows | Hourly stays | Native rows | Native stays |
|---|---|---:|---:|---:|---:|
| MIMIC-III | `crea` | 419,370 → 419,370 | 53,780 → 53,780 | 421,140 → 421,140 | 53,780 → 53,780 |
| MIMIC-III | `egfr` | 419,130 → 419,130 | 53,750 → 53,750 | 419,130 → 419,130 | 53,750 → 53,750 |
| MIMIC-III | `kdigo_creatinine_input` | 464,090 → 464,090 | 53,810 → 53,810 | 464,090 → 464,090 | 53,810 → 53,810 |
| MIMIC-III | `kdigo_aki` | 3,664,610 → 3,664,610 | 56,670 → 56,670 | 3,979,640 → 3,979,640 | 56,670 → 56,670 |
| MIMIC-III | `sofa_renal` | 5,448,410 → 5,448,410 | 56,660 → 56,660 | 5,448,410 → 5,448,410 | 56,660 → 56,660 |
| MIMIC-IV | `crea` | 745,460 → 745,460 | 94,100 → 94,100 | 749,670 → 749,670 | 94,110 → 94,110 |
| MIMIC-IV | `egfr` | 745,300 → 745,300 | 94,100 → 94,100 | 745,300 → 745,300 | 94,100 → 94,100 |
| MIMIC-IV | `kdigo_creatinine_input` | 836,210 → 836,210 | 94,150 → 94,150 | 836,210 → 836,210 | 94,150 → 94,150 |
| MIMIC-IV | `kdigo_aki` | 4,911,110 → 4,911,110 | 94,340 → 94,340 | 5,381,280 → 5,381,280 | 94,340 → 94,340 |
| MIMIC-IV | `sofa_renal` | 7,474,960 → 7,474,960 | 94,320 → 94,320 | 7,474,960 → 7,474,960 | 94,320 → 94,320 |

MIMIC-IV covers the full cohort in two disjoint stay partitions per request. All base and head fingerprints over stay, clock and concept value match. The maximum default hourly change is 0%. For S2945, stays with KDIGO AKI stage above zero, eGFR below 60 or SOFA renal score above zero match for both databases and both requests. Each prevalence change is 0 percentage points and 0% relative. `INHERITOR_FLAG` findings total zero.

## Self-check (S3003)

- The S3036a regression failed on the pinned base and on the finite-clock mutant. Both cases passed on head. The mutant accepts infinities while still removing missing clocks.
- The 91 registered callback ASTs, 124 dispatcher function signatures, reader and loader modules, definition digests and LOCK files match the base.
- Guarded definition-digest, reseal, d25d, d30d, CSV fallback, eGFR, KDIGO, creatinine and prior clock checks passed. The broader test-organization check has two failures reproduced on the pinned base and on the unmodified train tip.
- The full-data runs passed the 16 GiB gate and guard self-check. Peak process RSS was 9.1 GiB. PostgreSQL projections used serial SELECTs through `pgq.sh`. The forwarding tree passed S3002 before D1. The pinned base predates the replay self-test module.
