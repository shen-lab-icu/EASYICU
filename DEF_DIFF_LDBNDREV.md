# Default output comparison for ldbndrev

The original review compares `bfd201255511fae905af182713911c8572a2998c` with `41fffecb12093019331f5820b9c68e3b467ba27d`. The S3029 cumulative fluid-balance row compares port base `3336181c2a3eb1a39ca91645efb7c7988ff3b2f9` with the port. The full MIMIC-IV and eICU comparisons use `load_concepts`, admission-aligned concept tables, `interval="1h"`, `merge=False`, and `r_compatible=False`. Native checks in the original review pass `interval=None` and `aggregate=False`. Within each comparison both arms use the same request groups and input releases.

A digest binds the output schema and multiset of rows, including auxiliary columns. For each enforced concept, the candidate must equal the base after removal of precisely the rows outside the inclusive registered output range. Counts are floored to tens independently. `<10` denotes a nonzero count below ten during this replay. Zero denotes an empty change set.

## Reviewed concepts

| Concept | Action | MIMIC-IV rows changed / stays affected / digest equal | eICU rows changed / stays affected / digest equal | Rows changed by metadata alone in each DB |
| --- | --- | ---: | ---: | ---: |
| `age` | Enforced | 0 / 0 / Y | 0 / 0 / Y | — |
| `apache_iv` | Enforced | Unmapped | 0 / 0 / Y | — |
| `apache_iv_pred_hosp_mort` | Enforced | Unmapped | 0 / 0 / Y | — |
| `driving_pres` | Metadata corrected | 0 / 0 / Y | 0 / 0 / Y | 0 |
| `driving_pres_controlled` | Metadata corrected | 0 / 0 / Y | 0 / 0 / Y | 0 |
| `fluid_balance_cumulative` | Metadata corrected (S3029) | 0 / 0 / Y | 0 / 0 / Y | 0 |
| `height` | Enforced | 50 / 50 / N | 0 / 0 / Y | — |
| `uo_6h` | Metadata corrected | 400 / 10 / N | 310 / 20 / N | 0 |
| `uo_12h` | Metadata corrected | 400 / 10 / N | 310 / 20 / N | 0 |
| `uo_24h` | Metadata corrected | 400 / 10 / N | 310 / 20 / N | 0 |
| `urine24` | Metadata corrected | 0 / 0 / Y | 0 / 0 / Y | 0 |
| `urine24_est` | Metadata corrected | 0 / 0 / Y | 0 / 0 / Y | 0 |
| `weight` | Enforced | 10 / 10 / N | 30 / 30 / N | — |

The defect for each changed direct output is failure to apply the existing inclusive validity bounds to the resolved output. The numeric recipe declarations preserve the existing interpretation of `driving_pres` and `urine24` after removing their bound fields. The urine-rate windows also consume `weight`. A third replay arm keeps the base finalizer and uses the corrected registration and numeric recipe declarations to measure the metadata edits independently of weight enforcement.

## Inheritors (S2945)

Weight enforcement removes 400 rows across 10 stays from each urine-rate window in MIMIC-IV and 310 rows across 20 stays in eICU (r10). Each window changes by about 0.01% of its hourly rows. The evidence outputs project columns from the corresponding parent window and inherit the same removed rows. The MIMIC-IV BMI change is 0.02% of its hourly rows.

The flags use the unrounded comparisons in each database. The absolute change is the net row change divided by base rows, in percentage points. The relative change is the larger of the added or removed row counts divided by base rows. An absolute change above 0.5 percentage points or a relative change above 1% is an `INHERITOR_FLAG`. A changed row contributes one removal and one addition when it appears with different values at the same key.

| Inheritor | MIMIC-IV rows changed / stays affected / digest equal | eICU rows changed / stays affected / digest equal | S2945 flag |
| --- | ---: | ---: | --- |
| `bmi` | `<10` / `<10` / N | 0 / 0 / Y | None |
| `egfr` | 0 / 0 / Y | 0 / 0 / Y | None |
| `kdigo_aki` | 330 removed, 330 added / 10 / N | 270 removed, 270 added / 20 / N | None |
| `kdigo_uo` | 400 removed, 400 added / 10 / N | 310 removed, 310 added / 20 / N | None |
| `rrt_criteria` | 380 / 10 / N | 290 / 20 / N | None |
| `sep3` | 0 / 0 / Y | 0 / 0 / Y | None |
| `sep3_sofa2` | `<10` / `<10` / N | 0 / 0 / Y | None |
| `sofa` | 0 / 0 / Y | 0 / 0 / Y | None |
| `sofa2` | 670 removed, 670 added / 10 / N | 210 removed, 200 added / 10 / N | None |
| `sofa2_renal` | 380 removed, `<10` added / 10 / N | 300 removed, `<10` added / 20 / N | None |
| `sofa_renal` | 0 / 0 / Y | 0 / 0 / Y | None |
| `uo_12h` | 400 / 10 / N | 310 / 20 / N | None |
| `uo_12h_covered_h` | 400 / 10 / N | 310 / 20 / N | None |
| `uo_12h_partial_window` | 400 / 10 / N | 310 / 20 / N | None |
| `uo_24h` | 400 / 10 / N | 310 / 20 / N | None |
| `uo_24h_covered_h` | 400 / 10 / N | 310 / 20 / N | None |
| `uo_24h_partial_window` | 400 / 10 / N | 310 / 20 / N | None |
| `uo_6h` | 400 / 10 / N | 310 / 20 / N | None |
| `uo_6h_covered_h` | 400 / 10 / N | 310 / 20 / N | None |
| `uo_6h_partial_window` | 400 / 10 / N | 310 / 20 / N | None |
| `urine24_available_at` | 0 / 0 / Y | 0 / 0 / Y | None |
| `urine24_covered_h` | 0 / 0 / Y | 0 / 0 / Y | None |
| `urine24_est` | 0 / 0 / Y | 0 / 0 / Y | None |
| `urine24_est_available_at` | 0 / 0 / Y | 0 / 0 / Y | None |
| `urine24_observed_ml` | 0 / 0 / Y | 0 / 0 / Y | None |
| `urine24_uses_future` | 0 / 0 / Y | 0 / 0 / Y | None |

`kdigo_uo` and `kdigo_aki` have equal row totals in both sources, with relative row changes of about 0.01% each. `rrt_criteria` loses about 0.01% of rows in each source. The changed SOFA 2 outputs and MIMIC-IV `sep3_sofa2` each have a relative change at or below 0.01%. All five daily urine evidence outputs are digest-equal in both databases. The six hourly urine-rate evidence outputs inherit the removals from their corresponding rate windows.

## Self-check (S3003)

- All mapped direct enforcement cells match the base with only out-of-range rows removed. The metadata-only replay preserves the three urine-rate digests. The four other metadata corrections have equal hourly digests in the full product replay.
- The five paired score digests reconcile with the individual base and HEAD receipts. The MIMIC-IV BMI pair confirms a nonzero change below ten rows and ten stays. All 26 inheritors have a flag outcome.
- All 17 synthetic regressions pass on the candidate and fail on the pinned base. Four isolated mutations were caught. All 443 definition IDs are identical. The seven changed definition digests come from removing their unsupported metadata.
- The original candidate receipts included a trial without cumulative fluid-balance bounds. S3029 adopts that registration correction on the port. The full hourly comparisons use the port base for both sources. No MIMIC-IV or eICU dependency consumes this concept.
- The data work used guarded local Parquet reads and reported aggregates at r10. Every full-data step ran on the inherited cores under the unit RSS ceiling. The pinned base has no `tools/conformance/replay_selftest.py`.
