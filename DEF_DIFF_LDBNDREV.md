# Default output comparison for ldbndrev

Base `bfd201255511fae905af182713911c8572a2998c`. The candidate is the change that introduces this report. The full MIMIC-IV and eICU comparisons use `load_concepts`, admission-aligned concept tables, `interval="1h"`, `merge=False`, and `r_compatible=False`. Native checks pass `interval=None` and `aggregate=False`. Both arms use the same request groups and input releases.

A digest binds the output schema and multiset of rows, including auxiliary columns. For each enforced concept, the candidate must equal the base after removal of precisely the rows outside the inclusive registered output range. Counts are floored to tens independently. `<10` denotes a nonzero count below ten during this replay. Zero denotes an empty change set.

## Reviewed concepts

| Concept | Action | MIMIC-IV rows changed / stays affected / digest equal | eICU rows changed / stays affected / digest equal | Rows changed by metadata alone in each DB |
| --- | --- | ---: | ---: | ---: |
| `age` | Enforced | 0 / 0 / Y | 0 / 0 / Y | — |
| `apache_iv` | Enforced | Unmapped | 0 / 0 / Y | — |
| `apache_iv_pred_hosp_mort` | Enforced | Unmapped | 0 / 0 / Y | — |
| `driving_pres` | Metadata corrected | 0 / 0 / Y | 0 / 0 / Y | 0 |
| `driving_pres_controlled` | Metadata corrected | 0 / 0 / Y | 0 / 0 / Y | 0 |
| `fluid_balance_cumulative` | Held | 0 / 0 / Y | 0 / 0 / Y | — |
| `height` | Enforced | 50 / 50 / N | 0 / 0 / Y | — |
| `uo_6h` | Metadata corrected | 400 / 10 / N | 310 / 20 / N | 0 |
| `uo_12h` | Metadata corrected | 400 / 10 / N | 310 / 20 / N | 0 |
| `uo_24h` | Metadata corrected | 400 / 10 / N | 310 / 20 / N | 0 |
| `urine24` | Metadata corrected | 0 / 0 / Y | 0 / 0 / Y | 0 |
| `urine24_est` | Metadata corrected | 0 / 0 / Y | 0 / 0 / Y | 0 |
| `weight` | Enforced | 10 / 10 / N | 30 / 30 / N | — |

The defect for each changed direct output is failure to apply the existing inclusive validity bounds to the resolved output. The numeric recipe declarations preserve the existing interpretation of `driving_pres` and `urine24` after removing their bound fields. The urine-rate windows also consume `weight`. A third replay arm keeps the base finalizer and uses the corrected registration and numeric recipe declarations to measure the metadata edits independently of weight enforcement.

## Inheritors (S2945)

Weight enforcement removes 400 rows across 10 stays from each urine-rate window in MIMIC-IV and 310 rows across 20 stays in eICU (r10). Each window changes by about 0.01% of its hourly rows. MIMIC-IV `bmi` loses fewer than 10 rows across fewer than 10 stays (0.02%). eICU `bmi` and `egfr` in both sources have equal digests. The remaining full-cohort score and urine-evidence replays are in progress.

## Self-check (S3003)

- All mapped direct enforcement cells match the base with only out-of-range rows removed. The metadata-only hourly comparisons account for the changes that propagate through weight.
- All 17 synthetic regressions pass on the candidate and fail on the pinned base. Four isolated mutations were caught. All 443 definition IDs are identical. The seven changed definition digests come from removing their unsupported metadata.
- Early candidate receipts used a trial dictionary that also removed the cumulative fluid-balance bounds. The effective dictionaries differ only on that reviewed entry. No MIMIC-IV or eICU dependency consumes it, and its hourly output digest was equal during the trial.
- The data work used guarded local Parquet reads and reported aggregates at r10. Every full-data step ran on the inherited cores under the unit RSS ceiling. The pinned base has no `tools/conformance/replay_selftest.py`.
