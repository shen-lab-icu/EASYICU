# lduofix3 default-output differences

Full-cohort MIMIC-IV v3.1 and eICU comparisons use the public `interval="1h"` API with admission-aligned clocks and evidence columns. The implementation baseline is `61908e0b927481ea14b71c548e74e9377de9e913`, the reviewed revision is `2ade8ea09fcf1b3953322db9e8a1a995056a17cb`, and the repaired revision is `453f81bd3354f7c1acda06cd4b2542bbec4d7e03`.

## Counterfactuals and measures

- **A, request composition.** Preserve collection rows for stays without an eligible weight in mixed requests. Rate division still requires usable weight.
- **B, gap predecessor.** Measure gaps between consecutive retained urine buckets after applying the registered volume bounds.
- **C, timed weights.** Evaluate the weight valid at the output anchor. The review repair handles lossless mixed-dtype keys and applies start-inclusive, stop-exclusive timing to an unkeyed singleton with proven scope.

Each cell gives **changed rows / affected stays / equality**. Counts are independently floored to ten, and `<10` includes zero. Edge equality compares schema, key presence and row signatures. For attribution classes, `Y` means the exact key set is empty.

A key enters the A/B interaction class if it changes on at least one A edge and at least one B edge and differs between baseline and repaired output. The exclusive classes contain net changes seen on just one type of edge. The three classes partition the exact changed-key set. Cancellation records keys that change on both edge types and return to baseline in the repaired output.

Across all 17 outputs on each cohort, A+B and the reviewed revision had equal digests, and the reviewed and repaired revisions had equal digests. Each comparison had zero changed keys. Both cohorts had zero A/B interactions and zero cancellations in these default requests.

## MIMIC-IV v3.1

### Crossed edges

| Output | Base → A-only | Base → B-only | A-only → A+B | B-only → A+B | Base → A+B | Base → repaired |
| --- | --- | --- | --- | --- | --- | --- |
| `urine` | <10 / <10 / Y | 760 / 290 / N | 760 / 290 / N | <10 / <10 / Y | 760 / 290 / N | 760 / 290 / N |
| `uo_6h` | 19820 / 1380 / N | <10 / <10 / N | <10 / <10 / N | 19820 / 1380 / N | 19830 / 1380 / N | 19830 / 1380 / N |
| `uo_12h` | 19820 / 1380 / N | <10 / <10 / N | <10 / <10 / N | 19820 / 1380 / N | 19830 / 1380 / N | 19830 / 1380 / N |
| `uo_24h` | 19820 / 1380 / N | <10 / <10 / N | <10 / <10 / N | 19820 / 1380 / N | 19830 / 1380 / N | 19830 / 1380 / N |
| `uo_6h_covered_h` | 19820 / 1380 / N | <10 / <10 / N | <10 / <10 / N | 19820 / 1380 / N | 19830 / 1380 / N | 19830 / 1380 / N |
| `uo_6h_partial_window` | 19820 / 1380 / N | <10 / <10 / N | <10 / <10 / N | 19820 / 1380 / N | 19820 / 1380 / N | 19820 / 1380 / N |
| `uo_12h_covered_h` | 19820 / 1380 / N | <10 / <10 / N | <10 / <10 / N | 19820 / 1380 / N | 19830 / 1380 / N | 19830 / 1380 / N |
| `uo_12h_partial_window` | 19820 / 1380 / N | <10 / <10 / N | <10 / <10 / N | 19820 / 1380 / N | 19830 / 1380 / N | 19830 / 1380 / N |
| `uo_24h_covered_h` | 19820 / 1380 / N | <10 / <10 / N | <10 / <10 / N | 19820 / 1380 / N | 19830 / 1380 / N | 19830 / 1380 / N |
| `uo_24h_partial_window` | 19820 / 1380 / N | <10 / <10 / N | <10 / <10 / N | 19820 / 1380 / N | 19830 / 1380 / N | 19830 / 1380 / N |
| `urine24` | <10 / <10 / Y | 50 / <10 / N | 50 / <10 / N | <10 / <10 / Y | 50 / <10 / N | 50 / <10 / N |
| `urine24_covered_h` | <10 / <10 / Y | 50 / <10 / N | 50 / <10 / N | <10 / <10 / Y | 50 / <10 / N | 50 / <10 / N |
| `urine24_observed_ml` | <10 / <10 / Y | 50 / <10 / N | 50 / <10 / N | <10 / <10 / Y | 50 / <10 / N | 50 / <10 / N |
| `urine24_est` | <10 / <10 / Y | 10 / <10 / N | 10 / <10 / N | <10 / <10 / Y | 10 / <10 / N | 10 / <10 / N |
| `urine24_available_at` | <10 / <10 / Y | 30 / <10 / N | 30 / <10 / N | <10 / <10 / Y | 30 / <10 / N | 30 / <10 / N |
| `urine24_est_available_at` | <10 / <10 / Y | 10 / <10 / N | 10 / <10 / N | <10 / <10 / Y | 10 / <10 / N | 10 / <10 / N |
| `urine24_uses_future` | <10 / <10 / Y | 20 / <10 / N | 20 / <10 / N | <10 / <10 / Y | 20 / <10 / N | 20 / <10 / N |

### Attribution classes

| Output | A-exclusive | B-exclusive | A/B interaction | A/B cancellation |
| --- | --- | --- | --- | --- |
| `urine` | <10 / <10 / Y | 760 / 290 / N | <10 / <10 / Y | <10 / <10 / Y |
| `uo_6h` | 19820 / 1380 / N | <10 / <10 / N | <10 / <10 / Y | <10 / <10 / Y |
| `uo_12h` | 19820 / 1380 / N | <10 / <10 / N | <10 / <10 / Y | <10 / <10 / Y |
| `uo_24h` | 19820 / 1380 / N | <10 / <10 / N | <10 / <10 / Y | <10 / <10 / Y |
| `uo_6h_covered_h` | 19820 / 1380 / N | <10 / <10 / N | <10 / <10 / Y | <10 / <10 / Y |
| `uo_6h_partial_window` | 19820 / 1380 / N | <10 / <10 / N | <10 / <10 / Y | <10 / <10 / Y |
| `uo_12h_covered_h` | 19820 / 1380 / N | <10 / <10 / N | <10 / <10 / Y | <10 / <10 / Y |
| `uo_12h_partial_window` | 19820 / 1380 / N | <10 / <10 / N | <10 / <10 / Y | <10 / <10 / Y |
| `uo_24h_covered_h` | 19820 / 1380 / N | <10 / <10 / N | <10 / <10 / Y | <10 / <10 / Y |
| `uo_24h_partial_window` | 19820 / 1380 / N | <10 / <10 / N | <10 / <10 / Y | <10 / <10 / Y |
| `urine24` | <10 / <10 / Y | 50 / <10 / N | <10 / <10 / Y | <10 / <10 / Y |
| `urine24_covered_h` | <10 / <10 / Y | 50 / <10 / N | <10 / <10 / Y | <10 / <10 / Y |
| `urine24_observed_ml` | <10 / <10 / Y | 50 / <10 / N | <10 / <10 / Y | <10 / <10 / Y |
| `urine24_est` | <10 / <10 / Y | 10 / <10 / N | <10 / <10 / Y | <10 / <10 / Y |
| `urine24_available_at` | <10 / <10 / Y | 30 / <10 / N | <10 / <10 / Y | <10 / <10 / Y |
| `urine24_est_available_at` | <10 / <10 / Y | 10 / <10 / N | <10 / <10 / Y | <10 / <10 / Y |
| `urine24_uses_future` | <10 / <10 / Y | 20 / <10 / N | <10 / <10 / Y | <10 / <10 / Y |

## eICU

### Crossed edges

| Output | Base → A-only | Base → B-only | A-only → A+B | B-only → A+B | Base → A+B | Base → repaired |
| --- | --- | --- | --- | --- | --- | --- |
| `urine` | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y |
| `uo_6h` | 37940 / 4640 / N | <10 / <10 / Y | <10 / <10 / Y | 37940 / 4640 / N | 37940 / 4640 / N | 37940 / 4640 / N |
| `uo_12h` | 37940 / 4640 / N | <10 / <10 / Y | <10 / <10 / Y | 37940 / 4640 / N | 37940 / 4640 / N | 37940 / 4640 / N |
| `uo_24h` | 37940 / 4640 / N | <10 / <10 / Y | <10 / <10 / Y | 37940 / 4640 / N | 37940 / 4640 / N | 37940 / 4640 / N |
| `uo_6h_covered_h` | 37940 / 4640 / N | <10 / <10 / Y | <10 / <10 / Y | 37940 / 4640 / N | 37940 / 4640 / N | 37940 / 4640 / N |
| `uo_6h_partial_window` | 37940 / 4640 / N | <10 / <10 / Y | <10 / <10 / Y | 37940 / 4640 / N | 37940 / 4640 / N | 37940 / 4640 / N |
| `uo_12h_covered_h` | 37940 / 4640 / N | <10 / <10 / Y | <10 / <10 / Y | 37940 / 4640 / N | 37940 / 4640 / N | 37940 / 4640 / N |
| `uo_12h_partial_window` | 37940 / 4640 / N | <10 / <10 / Y | <10 / <10 / Y | 37940 / 4640 / N | 37940 / 4640 / N | 37940 / 4640 / N |
| `uo_24h_covered_h` | 37940 / 4640 / N | <10 / <10 / Y | <10 / <10 / Y | 37940 / 4640 / N | 37940 / 4640 / N | 37940 / 4640 / N |
| `uo_24h_partial_window` | 37940 / 4640 / N | <10 / <10 / Y | <10 / <10 / Y | 37940 / 4640 / N | 37940 / 4640 / N | 37940 / 4640 / N |
| `urine24` | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y |
| `urine24_covered_h` | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y |
| `urine24_observed_ml` | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y |
| `urine24_est` | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y |
| `urine24_available_at` | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y |
| `urine24_est_available_at` | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y |
| `urine24_uses_future` | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y |

### Attribution classes

| Output | A-exclusive | B-exclusive | A/B interaction | A/B cancellation |
| --- | --- | --- | --- | --- |
| `urine` | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y |
| `uo_6h` | 37940 / 4640 / N | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y |
| `uo_12h` | 37940 / 4640 / N | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y |
| `uo_24h` | 37940 / 4640 / N | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y |
| `uo_6h_covered_h` | 37940 / 4640 / N | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y |
| `uo_6h_partial_window` | 37940 / 4640 / N | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y |
| `uo_12h_covered_h` | 37940 / 4640 / N | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y |
| `uo_12h_partial_window` | 37940 / 4640 / N | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y |
| `uo_24h_covered_h` | 37940 / 4640 / N | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y |
| `uo_24h_partial_window` | 37940 / 4640 / N | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y |
| `urine24` | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y |
| `urine24_covered_h` | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y |
| `urine24_observed_ml` | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y |
| `urine24_est` | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y |
| `urine24_available_at` | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y |
| `urine24_est_available_at` | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y |
| `urine24_uses_future` | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y | <10 / <10 / Y |

## S2945 inheritors

### Flag rule

A flag requires a change strictly greater than 0.5 percentage points in absolute magnitude or strictly greater than 1% relative to baseline. The helper makes these decisions on integer counts before applying r10. The denominator is the union of hourly keys or stays across both revisions. A stay qualifies if any of its hours qualifies. A positive count from a zero baseline has an infinite relative increase.

### Fresh eICU RRT and SOFA-2 renal replay

Both outputs changed in 35,110 rows across 4,570 stays. RRT positive counts and SOFA-2 renal stage cutoffs 1–4 were equal.

| Output | Nonmissing unit | Base r10 | Repaired r10 | Change in pp | Relative change | Decision |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `rrt_criteria` | Hourly rows | 4576970 | 4612090 | +0.7614 | +0.7673% | `INHERITOR_FLAG` |
| `rrt_criteria` | Stays | 194360 | 195220 | +0.4431 | +0.4450% | Within thresholds |
| `sofa2_renal` | Hourly rows | 4576970 | 4612090 | +0.7614 | +0.7673% | `INHERITOR_FLAG` |
| `sofa2_renal` | Stays | 194360 | 195220 | +0.4431 | +0.4450% | Within thresholds |

Evidence receipt `r2-eicu-rrt.log`.

### Fresh public KDIGO projections

MIMIC-IV had eight changed legacy projections and ten changed current projections. Each changed in fewer than 10 rows across fewer than 10 stays. The legacy urine stage and the current reference and source-native urine stages had a small decrease in nonmissing hours. The stage cutoffs and the stay-level coverage counts were equal. eICU had equal digests for all available legacy and current projections.

None of the measured KDIGO coverage, stage cutoff, evidence or ascertainment metrics crossed either flag threshold.

| Cohort | Urine-stage output | Nonmissing unit | Base r10 | Repaired r10 | Change in pp | Relative change | Decision |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| MIMIC-IV v3.1 | `aki_stage_uo` | Hourly rows | 3,710,550 | 3,710,550 | Decrease <0.0001 | Decrease <0.0001% | Within thresholds |
| MIMIC-IV v3.1 | `aki_stage_uo` | Stays | 83,990 | 83,990 | +0.0000 | +0.0000% | Within thresholds |
| MIMIC-IV v3.1 | `aki_stage_uo_reference` | Hourly rows | 3,710,550 | 3,710,550 | Decrease <0.0001 | Decrease <0.0001% | Within thresholds |
| MIMIC-IV v3.1 | `aki_stage_uo_reference` | Stays | 83,990 | 83,990 | +0.0000 | +0.0000% | Within thresholds |
| MIMIC-IV v3.1 | `aki_stage_uo_source_native` | Hourly rows | 3,710,550 | 3,710,550 | Decrease <0.0001 | Decrease <0.0001% | Within thresholds |
| MIMIC-IV v3.1 | `aki_stage_uo_source_native` | Stays | 83,990 | 83,990 | +0.0000 | +0.0000% | Within thresholds |
| eICU | `aki_stage_uo` | Hourly rows | 3,078,050 | 3,078,050 | +0.0000 | +0.0000% | Within thresholds |
| eICU | `aki_stage_uo` | Stays | 119,350 | 119,350 | +0.0000 | +0.0000% | Within thresholds |
| eICU | `aki_stage_uo_reference` | Hourly rows | 3,078,050 | 3,078,050 | +0.0000 | +0.0000% | Within thresholds |
| eICU | `aki_stage_uo_reference` | Stays | 119,350 | 119,350 | +0.0000 | +0.0000% | Within thresholds |
| eICU | `aki_stage_uo_source_native` | Absent in both | — | — | — | — | — |

#### Legacy projection digests

| Output | MIMIC-IV v3.1 | eICU |
| --- | --- | --- |
| `aki` | <10 / <10 / Y | <10 / <10 / Y |
| `aki_stage` | <10 / <10 / N | <10 / <10 / Y |
| `aki_stage_creat` | <10 / <10 / Y | <10 / <10 / Y |
| `aki_stage_uo` | <10 / <10 / N | <10 / <10 / Y |
| `aki_stage_rrt` | <10 / <10 / Y | <10 / <10 / Y |
| `aki_severe` | <10 / <10 / Y | <10 / <10 / Y |
| `aki_severe_creat` | <10 / <10 / Y | <10 / <10 / Y |
| `aki_severe_uo` | <10 / <10 / N | <10 / <10 / Y |
| `aki_severe_rrt` | <10 / <10 / Y | <10 / <10 / Y |
| `aki_severe_assessable` | <10 / <10 / Y | <10 / <10 / Y |
| `aki_severe_ascertainment` | <10 / <10 / N | <10 / <10 / Y |
| `aki_assessable` | <10 / <10 / Y | <10 / <10 / Y |
| `aki_ascertainment` | <10 / <10 / N | <10 / <10 / Y |
| `aki_assessment_reason` | <10 / <10 / N | <10 / <10 / Y |
| `observation_window_coverage` | <10 / <10 / N | <10 / <10 / Y |
| `creatinine_ascertainment` | <10 / <10 / Y | <10 / <10 / Y |
| `creatinine_ascertainment_reason` | <10 / <10 / Y | <10 / <10 / Y |
| `urine_ascertainment` | <10 / <10 / N | <10 / <10 / Y |
| `rrt_ascertainment` | <10 / <10 / Y | <10 / <10 / Y |
| `creat_low_past_48hr` | <10 / <10 / Y | <10 / <10 / Y |
| `creat_low_past_7day` | <10 / <10 / Y | <10 / <10 / Y |
| `creat_baseline_n_48h` | <10 / <10 / Y | <10 / <10 / Y |
| `creat_baseline_n_7d` | <10 / <10 / Y | <10 / <10 / Y |
| `creat_baseline_source` | <10 / <10 / Y | <10 / <10 / Y |
| `creat_pre_icu_history_observed` | <10 / <10 / Y | <10 / <10 / Y |

#### Current projection digests

| Output | MIMIC-IV v3.1 | eICU |
| --- | --- | --- |
| `aki_reference` | <10 / <10 / Y | <10 / <10 / Y |
| `aki_reference_authority` | <10 / <10 / Y | <10 / <10 / Y |
| `aki_reference_fidelity` | <10 / <10 / Y | <10 / <10 / Y |
| `aki_reference_profile` | <10 / <10 / Y | <10 / <10 / Y |
| `aki_reference_reliability_grade` | <10 / <10 / Y | <10 / <10 / Y |
| `aki_reference_rrt_scope` | <10 / <10 / Y | <10 / <10 / Y |
| `aki_reference_status` | <10 / <10 / Y | <10 / <10 / Y |
| `aki_reference_uses_future` | <10 / <10 / Y | <10 / <10 / Y |
| `aki_severe_reference` | <10 / <10 / Y | <10 / <10 / Y |
| `aki_severe_source_native` | <10 / <10 / Y | <10 / <10 / Y |
| `aki_source_native` | <10 / <10 / Y | Absent in both |
| `aki_source_native_ascertainment` | <10 / <10 / Y | <10 / <10 / Y |
| `aki_source_native_authority` | <10 / <10 / Y | <10 / <10 / Y |
| `aki_source_native_fidelity` | <10 / <10 / Y | <10 / <10 / Y |
| `aki_source_native_profile` | <10 / <10 / Y | <10 / <10 / Y |
| `aki_source_native_reason` | Absent in both | Absent in both |
| `aki_source_native_reliability_grade` | <10 / <10 / Y | <10 / <10 / Y |
| `aki_source_native_status` | <10 / <10 / Y | <10 / <10 / Y |
| `aki_source_native_time_scale` | <10 / <10 / Y | <10 / <10 / Y |
| `aki_source_native_uses_future` | <10 / <10 / Y | <10 / <10 / Y |
| `aki_stage_creat_reference` | <10 / <10 / Y | <10 / <10 / Y |
| `aki_stage_creat_source_native` | <10 / <10 / Y | Absent in both |
| `aki_stage_crrt_source_native` | <10 / <10 / Y | Absent in both |
| `aki_stage_reference` | <10 / <10 / Y | <10 / <10 / Y |
| `aki_stage_reference_smoothed_6h` | <10 / <10 / Y | <10 / <10 / Y |
| `aki_stage_rrt_reference` | <10 / <10 / Y | <10 / <10 / Y |
| `aki_stage_source_native` | <10 / <10 / Y | <10 / <10 / Y |
| `aki_stage_source_native_smoothed` | <10 / <10 / Y | Absent in both |
| `aki_stage_uo_reference` | <10 / <10 / N | <10 / <10 / Y |
| `aki_stage_uo_reference_available_at` | <10 / <10 / N | <10 / <10 / Y |
| `aki_stage_uo_source_native` | <10 / <10 / N | Absent in both |
| `creat_baseline_n_48h` | <10 / <10 / Y | <10 / <10 / Y |
| `creat_baseline_n_7d` | <10 / <10 / Y | <10 / <10 / Y |
| `creat_baseline_source` | <10 / <10 / Y | <10 / <10 / Y |
| `creat_low_past_48hr` | <10 / <10 / Y | <10 / <10 / Y |
| `creat_low_past_7day` | <10 / <10 / Y | <10 / <10 / Y |
| `creat_pre_icu_history_observed` | <10 / <10 / Y | <10 / <10 / Y |
| `creatinine_evidence_reason` | <10 / <10 / Y | <10 / <10 / Y |
| `creatinine_evidence_status` | <10 / <10 / Y | <10 / <10 / Y |
| `kidney_observation_window_coverage` | <10 / <10 / Y | <10 / <10 / Y |
| `rrt_evidence_reason` | <10 / <10 / Y | <10 / <10 / Y |
| `rrt_evidence_status` | <10 / <10 / Y | <10 / <10 / Y |
| `uo_rt_12hr` | <10 / <10 / N | <10 / <10 / Y |
| `uo_rt_12hr_covered_h` | <10 / <10 / N | <10 / <10 / Y |
| `uo_rt_24hr` | <10 / <10 / N | <10 / <10 / Y |
| `uo_rt_24hr_covered_h` | <10 / <10 / N | <10 / <10 / Y |
| `uo_rt_6hr` | <10 / <10 / N | <10 / <10 / Y |
| `uo_rt_6hr_covered_h` | <10 / <10 / N | <10 / <10 / Y |
| `urine_evidence_status` | <10 / <10 / N | <10 / <10 / Y |

The KDIGO receipts are `r2-miiv-legacy.log`, `r2-eicu-legacy.log`, `r2-miiv-current.log` and `r2-eicu-current.log`.

### Earlier registered comparisons

These full-cohort receipts compare the same baseline with the reviewed implementation. They cover the registered routes outside the fresh RRT, SOFA-2 renal and public KDIGO projection comparisons above. Counts are changed rows / affected stays / digest equality.

| Registered output | MIMIC-IV v3.1 | eICU |
| --- | --- | --- |
| `kdigo_urine_input` | 760 / 290 / N | <10 / <10 / Y |
| `kdigo_uo` | <10 / <10 / N | <10 / <10 / Y |
| `kdigo_aki` | <10 / <10 / N | <10 / <10 / Y |
| `sofa_renal` | <10 / <10 / Y | <10 / <10 / Y |
| `sofa` | <10 / <10 / Y | <10 / <10 / Y |
| `sep3` | <10 / <10 / Y | <10 / <10 / Y |
| `rrt_criteria` (MIMIC-IV) | 18010 / 1360 / N | Fresh replay above |
| `sofa2_renal` (MIMIC-IV) | 18010 / 1360 / N | Fresh replay above |
| `sofa2` | 80 / 40 / N | 4020 / 1170 / N |
| `sep3_sofa2` | <10 / <10 / N | <10 / <10 / N |
| `fluid_balance` | <10 / <10 / Y | <10 / <10 / Y |
| `fluid_balance_cumulative` | <10 / <10 / Y | <10 / <10 / Y |

The earlier MIMIC-IV comparison found a +0.36 percentage point and +0.37% relative change in nonmissing hourly coverage for both `rrt_criteria` and `sofa2_renal`. The earlier registered-score receipts used nonmissing coverage and cutoffs through 4. The SOFA-2 total has higher possible cutoffs outside that earlier measurement.

## Digest scope

The three tracked LOCKs and the three definition catalogs are byte-identical to both anchors. The registry audit identified 29 reachable concepts out of 441. Registered concepts outside that closure were checked by code reachability and catalog identity. The earlier guarded MIMIC-IV and eICU replays also measured equal creatinine and weight control digests. The repaired timed-weight path is reached through urine weighting, and the default requests use the catalog's static weight table.

The full-cohort direct receipts are `r2-miiv-rates.log`, `r2-miiv-daily.log`, `r2-eicu-rates.log` and `r2-eicu-daily.log`. The source and LOCK receipts are `r2-scope.log`, `registry-closure.log` and `default-weight-scope.log`.
