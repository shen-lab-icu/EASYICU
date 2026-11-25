STATUS: DONE

Commits `3576ed510` core, `715c902ed` initial concepts, `405e009ac` D3/S2562 core, `6881e0534` renal and LOS, `732e194df` batching and mode deltas, `32e28d1f6` re-review, `484a3ef3a` probe tests.
Numstat vs `3c135b3ee` (+/−) · core.py 338/0, run.py 85/0, concepts_renal.py 207/0, concepts_cohort.py 43/0, README.md 55/0 · tests core 311/0, concepts 170/0.
Core 423/440 lines after D3 re-review. Cohort + renal 250/250. README 55/60. SQL probes 144 lines.

Both ICU cohort gates matched. The full lab dictionary also matched the reference release.
Full batches used the 48 GiB scope on CPUs 270–277. The runner reused identical KDIGO loads. A demo TSV matched the uncached run byte for byte.
Percentages are L1 / L2 on the observed union. — means suppressed or unavailable. ≥98 is coarsened.
At 98% across all three pairs, demo 0 meet, 28 fall below, 56 are suppressed or unavailable. Full 28 meet, 42 fall below, 14 are suppressed or unavailable.

| Concept and window | Demo % | MIMIC-IV 3.1 % |
|---|---:|---:|
| Creatinine baseline, 48 h and 7 d | — / — · — / — | — / 97.4 · — / 95.8 |
| Creatinine baseline timeline | — / 90.1 | — / 86.1 |
| KDIGO overall, 48 h and 168 h | 87.0 / 87.0 · 87.0 / 87.0 | 84.5 / 84.5 · 83.6 / 83.6 |
| KDIGO creatinine, 48 h and 168 h | 89.0 / 89.0 · 89.0 / 89.0 | 89.1 / 89.1 · 87.7 / 87.7 |
| KDIGO urine, 48 h and 168 h | 87.8 / 87.8 · 87.1 / 87.1 | 86.3 / 86.3 · 85.3 / 85.3 |
| RRT available criteria, 48 h and 168 h | — / — · — / — | 1.7 / 1.7 · 2.6 / 2.6 |
| RRT coalesced, 48 h and 168 h | — / — · — / — | 37.1 / 37.1 · 43.8 / 43.8 |
| Urine24 trailing and fixed event sum | 21.1 / 21.1 · — / — | 14.9 / 14.9 · — / 99.8 |
| Urine rate, 6 h, 12 h and 24 h | — / 9.1 · — / — · — / — | — / 7.4 · — / 5.0 · — / 7.1 |
| Weight | — / — | 95.6 / 95.6 |
| Age | — / — | 98.4 / 98.4 |
| ICU LOS, 1 h gate | — / — | ≥98 / ≥98 |
| Hospital mortality flag | — / — | ≥98 / ≥98 |

- Creatinine baseline at the last stock charttime reconciled under hour-floor alignment for 120 demo and 85580 full stays at 48 h (`design: hourly grid`). Remaining timeline discrepancies are `unclear`.
- RRT available-criteria L1 zero vs reference NA at 48 h accounts for 130 demo and 89410 full stays. The positive-only category is tagged `reference-choice`. Full L1 mode changes affect 89,420 stays at 48 h and 88,140 at 168 h (r10).
- Fixed-window urine recomputation reconciles 100 demo and 75960 full L2 discrepancies (`reference-choice`).
- LOS one-minute agreement is 12.1 / 12.1% demo and 13.9 / 13.9% full. Exact timestamp recomputation reconciles 120 demo and 81260 full stays. The one-hour gate treats these differences as `design: hourly grid`.

Pytest exit 0. `39 passed in 1.68s`.

| Mutated protection in private scratch | Exit | Failing mutants |
|---|---:|---:|
| D3 #1–3 wrapper, AKI default, dialysis calls | 1 | 3/3 |
| D3 #4–6 denominator, interval/availability, time/window validity | 1 | 5/5 |
| D3 #8–9 disjoint buckets, residual, collision, all layers, owner | 1 | 5/5 |
| D3 #10–11 private spill, masked exceptions, OS descriptors | 1 | 3/3 |
| D3 #12, #14–16 suppression, threshold, reason, categoricals, indices, infinity | 1 | 6/6 |
| Grid tolerance, mode delta, and batch metadata isolation | 1 | 3/3 |
| Re-review layer diagnostics, mode application, CRRT and coverage | 1 | 5/5 |
| Re-review rate policy, grid mask and LOS | 1 | 4/4 |
| Re-review creatinine hour, NULLs, source selectors and cap | 1 | 4/4 |
| Re-review weight, negative assessment and spill validation | 1 | 3/3 |

Product changes require supervisor adjudication. Sepsis-3, SOFA, ventilation, vasopressors and first-day measures belong to follow-up units.
The discharge-only recomputation covers one part of the WF1 terminal boundary. Alternative baseline policies are listed as follow-up proposals.
[Demo report](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/laneD/results/demo/CONFORMANCE.md) · [Full report](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/laneD/results/miiv31/CONFORMANCE.md)
