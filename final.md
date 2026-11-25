STATUS: RPLD5R_DONE

[Full D2 report](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/laneD/results/d2_ld5/D2_REPORT.md)

# D2 | EasyICU conformance on MIMIC-IV 3.1 after Neon review

Correction 2026-11-25: The claim that EasyICU swapped the 24 h and 72 h suspected-infection windows is retracted. EasyICU and stock both allow culture within 24 h after antibiotic and antibiotic within 72 h after culture. Their timestamp tie rules differ, and EasyICU imputes noon for date-only specimens. [Seymour et al., JAMA 2016](https://doi.org/10.1001/jama.2016.0288) · [Pinned suspicion-of-infection SQL](https://github.com/MIT-LCP/mimic-code/blob/c7e07560dc847e32cbb0b2890213e8e7cbd8bc7e/mimic-iv/concepts_duckdb/sepsis/suspicion_of_infection.sql#L32-L82)

Every measured after uses EasyICU MIMIC-IV parquet and EasyICU loaders, with the pinned mimic-code comparison held fixed. Whole-stay SI, Sepsis-3 flag and onset use D1's discharge cutoff, computed on the trial side from EasyICU ICU clocks. The D1 observed union is frozen before intervention. New-only observations are tracked outside that union. A previously observed stay with neither result after intervention stays in the denominator and earns zero agreement credit. Counts floor to tens and counts below ten appear as `<10`. Rates use D1's tolerances and display rules. Brackets are 95% Wilson bounds rounded outwards to 0.1 percentage points. Suppressed point estimates have no CI. `neg` uses the D1/D2 assessable-negative comparison. The conformance target is 98%.

| Bucket | Mechanism | D1 observed union (r10) | Owner under `src/easyicu/` | Proposal or disclosure | Before → after agreement | n change and observation flow | Thesis impact |
| --- | --- | ---: | --- | --- | --- | --- | --- |
| Suspected infection · flag | Exclude equal native antibiotic and specimen clocks | 94,450 | `concept/callbacks.py:7051 · scores/sepsis.py:331` | LD5-SI-V301 | 74.4% [74.1, 74.8] · neg <10 → non-circular (EasyICU inputs) · 74.4% [74.1, 74.8] · neg <10 | 0 · new only <10 · abstained <10 | S3 SOFA/sepsis |
| Sepsis-3 · flag | Existing any-SI option with cumulative-minimum baseline | 94,450 | `concept/callbacks.py:6251 · scores/sepsis.py:447` | D-SEP-CUMMIN | 82.4% [82.1, 82.7] · neg <10 → non-circular (EasyICU inputs) · 83.4% [83.2, 83.8] · neg <10 | 0 · new only <10 · abstained <10 | S3 SOFA/sepsis |
| Sepsis-3 · onset within ±1 h | Existing any-SI option on D1 onset union | 45,750 | `concept/callbacks.py:6251 · scores/sepsis.py:447` | D-SEP-CUMMIN | 28.4% [28.0, 28.9] · neg 1,530 → non-circular (EasyICU inputs) · 29.7% [29.3, 30.2] · neg 1,530 | 0 · new only 1,880 · abstained <10 | S3 SOFA/sepsis |
| Norepinephrine rate | Recorded row peak over positive first-day overlap | 13,240 | `concept/callback_apply.py:3010 · concept/dose_rate.py:190` | LD5-NE-RATE-V301 · D-NE-RATE | 57.9% [57.0, 58.9] · neg <10 → non-circular (EasyICU inputs) · ≥98% · neg <10 | 0 · new only <10 · abstained <10 | S4 vasopressor/NEE |
| Norepinephrine equivalent | Peak concurrent sum with native dopamine factor | 25,390 | `concept/callbacks.py:2898` | LD5-NEE-V301 · D-NEE | 43.8% [43.2, 44.6] · neg <10 → non-circular (EasyICU inputs) · 84.3% [83.8, 84.8] · neg <10 | 0 · new only <10 · abstained <10 | S4 vasopressor/NEE |
| SOFA total · respiratory input | Widen native FiO₂ matching lookback | 94,440 | `concept/callbacks.py:3420, 3541` | LD5-SOFA-RESP-V301 | 79.5% [79.2, 79.9] · neg 40 → non-circular (EasyICU inputs) · 78.9% [78.6, 79.2] · neg 40 | 0 · new only <10 · abstained <10 | S3 SOFA/sepsis |
| SOFA total · missing input | Require all six rolling components for a total | 94,440 | `concept/callbacks.py:3420, 3541` | LD5-SOFA-TOTAL-V301 · D-SOFA-NA | 79.5% [79.2, 79.9] · neg 40 → non-circular (EasyICU inputs) · 14.2% [13.9, 14.5] · neg 5,720 | 0 · new only <10 · abstained 80 | S3 SOFA/sepsis |
| Ventilation · first-day flag | Invasive chart class and episode overlap | 94,450 | `concept/callbacks.py:5030 · pi_engine/tools_data.py:349–366` | LD5-VENT-V301 withdrawn | 91.3% [91.1, 91.6] · neg <10 → not measured (raw chartevents adapter needs settings and oxygen-device normalization, class priority and episode endpoints) | D1 fixed | S2 PEEP/mPaw primary · S3 SOFA respiration |
| Ventilation · first-day duration | Positive episode duration under chart-gap rules | 94,450 | `concept/callbacks.py:5030 · pi_engine/tools_data.py:349–366` | LD5-VENT-V301 withdrawn | 71.3% [71.0, 71.7] · neg <10 → not measured (raw chartevents adapter needs settings and oxygen-device normalization, class priority and episode endpoints) | D1 fixed | S2 PEEP/mPaw primary · S3 SOFA respiration |
| Ventilation · class | Chart device and mode priority | 94,450 | `concept/callbacks.py:5030 · pi_engine/tools_data.py:349–366` | LD5-VENT-V301 withdrawn | 87.2% [86.9, 87.6] · neg <10 → not measured (raw chartevents adapter needs settings and oxygen-device normalization, class priority and episode endpoints) | D1 fixed | S2 PEEP/mPaw primary · S3 SOFA respiration |
| L1 builder gaps | Positive-only sepsis labels, vaso indicator availability and ventilation window tables | 94,450 for vaso indicator | `pi_engine/tools_data.py:349–366` | Lane B C200/G4b and WF1–10 | D1 vaso indicator 25.2% L1 and 97.8% L2 → not measured (builder outside this replay) | D1 reporting only | S3 SOFA/sepsis · S4 vasopressor/NEE · S2 PEEP/mPaw for ventilation |

## Suspected infection

| Intervention | Same-background comparison | After agreement · neg | Changed on fixed D1 union | Fixed n change · new only · abstained |
| --- | --- | --- | --- | --- |
| Custom loader with the native SI inputs | D1 combined channels | non-circular (EasyICU inputs) · 74.4% [74.1, 74.8] · neg <10 | <10 | 0 · new only <10 · abstained <10 |
| Antibiotics from prescriptions only | Native SI input control | non-circular (EasyICU inputs) · 74.7% [74.4, 75.1] · neg <10 | 380 | 0 · new only <10 · abstained <10 |
| Antibiotics from inputevents only | Native SI input control | non-circular (EasyICU inputs) · 75.7% [75.4, 76.1] · neg <10 | 8,180 | 0 · new only <10 · abstained <10 |
| Exclude eye, ear, topical and null routes on prescriptions | D1 with both channels | non-circular (EasyICU inputs) · 74.4% [74.1, 74.8] · neg <10 | <10 | 0 · new only <10 · abstained <10 |
| Replace prescription positive-name pattern | D1 with native formulation exclusions and both channels | non-circular (EasyICU inputs) · 74.4% [74.1, 74.8] · neg <10 | 30 | 0 · new only <10 · abstained <10 |
| Require a non-null specimen type before native pairing | D1 specimen rows | non-circular (EasyICU inputs) · 74.4% [74.1, 74.8] · neg <10 | <10 | 0 · new only <10 · abstained <10 |
| Exclude date-only specimen evidence | D1 nominal-noon fallback | non-circular (EasyICU inputs) · 74.4% [74.1, 74.8] · neg <10 | <10 | 0 · new only <10 · abstained <10 |
| Calendar-day matching for date-only specimens | D1 nominal-noon fallback | not measured (native sampling discards the timestamp-precision flag before pairing) | not measured | D1 fixed |
| Strict > in both order branches | D1 inclusive order with identical outer bounds | non-circular (EasyICU inputs) · 74.4% [74.1, 74.8] · neg <10 | 30 | 0 · new only <10 · abstained <10 |

Keep `susp_inf_definition=easyicu_v1`. `strict_pair_order_v1` is selectable on `susp_inf` and returns `susp_inf`. The clinical pairing windows follow Seymour. On the fixed D1 union, channel selection changed the most labels among the measured SI rules. Exact ties affected fewer labels than either single-channel comparison. The route and name probes work on prescriptions while holding the administered channel fixed. The specimen probe filters before native pairing. The reference groups by specimen and ranks candidates before testing the selected specimen type. [Seymour et al., JAMA 2016](https://doi.org/10.1001/jama.2016.0288) · [Pinned antibiotic SQL](https://github.com/MIT-LCP/mimic-code/blob/c7e07560dc847e32cbb0b2890213e8e7cbd8bc7e/mimic-iv/concepts_duckdb/medication/antibiotic.sql#L317-L344) · [Pinned SI SQL](https://github.com/MIT-LCP/mimic-code/blob/c7e07560dc847e32cbb0b2890213e8e7cbd8bc7e/mimic-iv/concepts_duckdb/sepsis/suspicion_of_infection.sql#L13-L95)

## Sepsis-3

### Classification

| Intervention | Same-background comparison | After agreement · neg | Changed on fixed D1 union | Fixed n change · new only · abstained |
| --- | --- | --- | --- | --- |
| Any qualifying suspected infection | D1 first SI and cumulative minimum | non-circular (EasyICU inputs) · 83.4% [83.2, 83.8] · neg <10 | 4,760 | 0 · new only <10 · abstained <10 |
| Existing baseline_sofa=zero | D1 first SI and cumulative minimum | non-circular (EasyICU inputs) · 75.7% [75.4, 76.1] · neg <10 | 13,100 | 0 · new only <10 · abstained <10 |
| Reference pair tie-breaker | D1 first SI and earliest qualifying SOFA clock | not measured (a candidate-pair adapter retaining antibiotic and culture clocks was outside this replay) | not measured | D1 fixed |

### Onset on the fixed D1 union

| Intervention | Same-background comparison | After agreement · neg | Changed on fixed D1 union | Fixed n change · new only · abstained |
| --- | --- | --- | --- | --- |
| Any qualifying suspected infection | D1 first SI | non-circular (EasyICU inputs) · 29.7% [29.3, 30.2] · neg 1,530 | 2,870 | 0 · new only 1,880 · abstained <10 |
| Existing baseline_sofa=zero | D1 cumulative minimum | non-circular (EasyICU inputs) · 21.7% [21.3, 22.2] · neg 1,060 | 15,900 | 0 · new only 810 · abstained 1,230 |
| Reference pair tie-breaker | D1 onset clock | not measured (no native candidate-pair adapter) | not measured | D1 fixed |

**D-SEP-CUMMIN · Keep and disclose.** EasyICU `easyicu_v1` uses an acute SOFA increase of at least two from the cumulative-minimum baseline and starts with the first suspected-infection anchor. Its onset is the earliest qualifying SOFA clock. Stock evaluates any qualifying SI against absolute SOFA and orders candidate pairs by suspected infection, antibiotic, culture, then SOFA end time. Users can choose the existing `si_window="any"` or `baseline_sofa="zero"` independently. Singer et al. permit zero when pre-existing organ dysfunction is unknown. [Singer et al., JAMA 2016](https://doi.org/10.1001/jama.2016.0287) · [Pinned Sepsis-3 SQL](https://github.com/MIT-LCP/mimic-code/blob/c7e07560dc847e32cbb0b2890213e8e7cbd8bc7e/mimic-iv/concepts_duckdb/sepsis/sepsis3.sql#L15-L54)

Affected on the fixed flag union under `baseline_sofa="zero"` · 13,100. Under `si_window="any"` · 4,760. Onset differences are counted using the D1 ±1 h tolerance.

## Norepinephrine rate

| Intervention | Same-background comparison | After agreement · neg | Changed on fixed D1 union | Fixed n change · new only · abstained |
| --- | --- | --- | --- | --- |
| Native hourly maximum | D1 active-time hourly mean | non-circular (EasyICU inputs) · 97.9% [97.6, 98.3] · neg <10 | 5,600 | 0 · new only <10 · abstained <10 |
| Registered recorded-row peak | Native peak reduction | non-circular (EasyICU inputs) · ≥98% · neg <10 | 5,570 | 0 · new only <10 · abstained <10 |
| Exclude Rewritten orders | Registered recorded-row peak | non-circular (EasyICU inputs) · ≥98% · neg <10 | <10 | 0 · new only <10 · abstained <10 |
| Require rate > 0 | Registered recorded-row peak | non-circular (EasyICU inputs) · ≥98% · neg <10 | <10 | 0 · new only <10 · abstained <10 |
| Apply normalized bounds [0,5] | Registered recorded-row peak | non-circular (EasyICU inputs) · 99.6% [99.5, 99.9] · neg <10 | 50 | 0 · new only <10 · abstained <10 |

**D-NE-RATE · Keep and disclose.** `norepi_rate` is the active-time hourly mean. `norepi_rate_max` is the hourly maximum. Native handling excludes Rewritten orders, requires a positive rate and applies the [0,5] plausibility range. The registered `norepi_rate_recorded_v301` concept reports a first-day peak of documented MIMIC-IV row rates and uses the pinned mg/kg/min conversion and recorded-weight sentinel. It retains recorded zeros and uses no status or [0,5] filter. Infusion rate is a distinct exposure in the VASST trial. The row treatment is an implementation choice for conformance. [Russell et al., NEJM 2008](https://doi.org/10.1056/NEJMoa067373) · [Pinned norepinephrine SQL](https://github.com/MIT-LCP/mimic-code/blob/c7e07560dc847e32cbb0b2890213e8e7cbd8bc7e/mimic-iv/concepts_duckdb/medication/norepinephrine.sql)

## Norepinephrine equivalent

| Intervention | Same-background comparison | After agreement · neg | Changed on fixed D1 union | Fixed n change · new only · abstained |
| --- | --- | --- | --- | --- |
| Raw normalized rows reduced to hourly active-time agent means | D1 native hourly intensity | non-circular (EasyICU inputs) · 44.1% [43.5, 44.9] · neg <10 | 330 | 0 · new only <10 · abstained <10 |
| Peak sum at concurrent interval boundaries | Raw hourly intensity with identical factors and item set | non-circular (EasyICU inputs) · 84.3% [83.8, 84.8] · neg <10 | 12,230 | 0 · new only <10 · abstained <10 |
| Sum of independent first-day drug peaks | Concurrent intervals | non-circular (EasyICU inputs) · 70.1% [69.5, 70.7] · neg <10 | 4,600 | 0 · new only <10 · abstained <10 |
| Change dopamine divisor from 150 to 100 | Concurrent intervals | non-circular (EasyICU inputs) · 89.8% [89.4, 90.2] · neg <10 | 1,420 | 0 · new only <10 · abstained <10 |
| Drop the two extra phenylephrine codes | Concurrent intervals | non-circular (EasyICU inputs) · 88.2% [87.7, 88.6] · neg <10 | 2,590 | 0 · new only <10 · abstained 1,580 |

**D-NEE · Keep and disclose.** The default `norepi_equiv` uses dopamine/150, retains the extra phenylephrine item codes 229630 and 229632, and sums hourly agent intensities. The selectable `norepi_equiv_interval_v1` preserves those factors and item coverage and reports the maximum sum of concurrently active components. Each stratum uses the maximum overlapping rate within a drug, and nonconcurrent drug peaks are tested separately. Stock uses an interval peak and dopamine/100. The vasopressin coefficient is equivalent after units/min and units/hour are normalized. The raw adapter guards division by zero recorded weight. ATHOS-3 used dopamine/150. Goradia et al. and Kotani et al. use dopamine/100 in their proposed equations. Kotani et al. document both factors. [Khanna et al., NEJM 2017](https://doi.org/10.1056/NEJMoa1704154) · [Goradia et al., J Crit Care 2021](https://doi.org/10.1016/j.jcrc.2020.11.002) · [Kotani et al., Crit Care 2023](https://doi.org/10.1186/s13054-023-04322-y) · [Pinned NEE SQL](https://github.com/MIT-LCP/mimic-code/blob/c7e07560dc847e32cbb0b2890213e8e7cbd8bc7e/mimic-iv/concepts_duckdb/medication/norepinephrine_equivalent_dose.sql)

Affected on the fixed D1 union under the interval option · 12,330. On the raw concurrent background, changing dopamine alone affects 1,420. Dropping extra phenylephrine affects 2,590, including 1,580 abstentions that remain in the union.

## SOFA respiration and total

| Intervention | Same-background comparison | After agreement · neg | Changed on fixed D1 union | Fixed n change · new only · abstained |
| --- | --- | --- | --- | --- |
| Widen FiO₂ match window with the same P:F contributors | D1 native P:F match | non-circular (EasyICU inputs) · 78.9% [78.6, 79.2] · neg 40 | 1,710 | 0 · new only <10 · abstained <10 |
| Same-specimen ABG priority versus charted FiO₂ fallback | D1 P:F source mix | not measured (needs raw blood-gas specimen grouping with chart oxygen lookback) | not measured | D1 fixed |
| Invasive chart support versus procedure-window vent_ind | D1 vent_ind | not measured (needs the raw ventilation adapter) | not measured | D1 fixed |
| Stock hour-end bucketing | D1 native hourly labels | not measured (needs unbinned component clocks with a verified boundary map) | not measured | D1 fixed |
| One-hour window | D1 rolling 24-hour component maximum | non-circular (EasyICU inputs) · 44.2% [43.9, 44.6] · neg 40 | 55,610 | 0 · new only <10 · abstained <10 |
| Require six observed rolling scores | D1 unobserved components contribute zero | non-circular (EasyICU inputs) · 14.2% [13.9, 14.5] · neg 5,720 | 74,230 | 0 · new only <10 · abstained 80 |

Keep `sofa_resp_pf="easyicu_v1"` and `sofa_missing="easyicu_v1"`. The `fio2_4h_v1` respiratory option changes the matching horizon upstream of `sofa_resp`. `complete_components_v1` applies a completeness condition after rolling the same six components. The reference uses arterial specimens and invasive chart ventilation when assigning the respiratory subscores. [Vincent et al., Intensive Care Med 1996](https://doi.org/10.1007/BF01709751) · [Pinned blood-gas SQL](https://github.com/MIT-LCP/mimic-code/blob/c7e07560dc847e32cbb0b2890213e8e7cbd8bc7e/mimic-iv/concepts_duckdb/measurement/bg.sql) · [Pinned SOFA SQL](https://github.com/MIT-LCP/mimic-code/blob/c7e07560dc847e32cbb0b2890213e8e7cbd8bc7e/mimic-iv/concepts_duckdb/score/sofa.sql)

**D-SOFA-NA · Keep and disclose.** An unobserved rolling component contributes zero to the EasyICU total. A total can represent partial organ assessment. The completeness option tests sensitivity to that convention. The original SOFA paper defines the organ scores, and the zero-fill rule is an implementation convention. [Vincent et al., Intensive Care Med 1996](https://doi.org/10.1007/BF01709751) · [Pinned SOFA aggregation](https://github.com/MIT-LCP/mimic-code/blob/c7e07560dc847e32cbb0b2890213e8e7cbd8bc7e/mimic-iv/concepts_duckdb/score/sofa.sql#L297-L314)

The superseded `neg 40 → 100` came from joining stock component scores onto EasyICU's existing scored hours. The left join floored reference end times onto the native grid and filled unmatched components with zero. A native hour without matching component scores could therefore produce a zero total for a stay with no D1 reference result. A reference zero with no EasyICU scored hour also counts as a negative mismatch. The withdrawn aggregate cannot resolve the two directions separately. No new component counterfactual uses those substituted scores.

## Ventilation and builder ownership

| Intervention | Clinical or technical mechanism | After | Thesis impact |
| --- | --- | --- | --- |
| Chart source | Decode raw ventilator settings and oxygen-delivery items before applying class priority | not measured (no verified raw adapter within the cap) | S2 PEEP/mPaw primary · S3 SOFA respiration |
| Gap and endpoint | Split episodes at 14 h or class changes, then handle transitions and singletons | not measured (depends on native raw chart decode) | S2 PEEP/mPaw primary · S3 SOFA respiration |
| Flag, duration and class reduction | Reduce reconstructed invasive intervals and support classes to the D1 windows | not measured (requires replay of the rebuilt episodes) | S2 PEEP/mPaw primary · S3 SOFA respiration |
| Builder window tables | Lane B WF1–10 owns `win_tbl` consumption. Lane D owns kernel episode derivation. | not measured (builder outside this replay) | S2 PEEP/mPaw primary · S3 SOFA respiration downstream |

Keep the procedure-based kernel default. A chart option needs separate raw `chartevents` adapters for the reviewed ventilator-setting and oxygen-delivery item sets, clock alignment, class priority, 14 h gaps, and endpoint rules. Expose its episode table as a versioned opt-in only after raw replay and default fingerprint verification. [Pinned ventilator-setting SQL](https://github.com/MIT-LCP/mimic-code/blob/c7e07560dc847e32cbb0b2890213e8e7cbd8bc7e/mimic-iv/concepts_duckdb/measurement/ventilator_setting.sql) · [Pinned oxygen-delivery SQL](https://github.com/MIT-LCP/mimic-code/blob/c7e07560dc847e32cbb0b2890213e8e7cbd8bc7e/mimic-iv/concepts_duckdb/measurement/oxygen_delivery.sql) · [Pinned episode SQL](https://github.com/MIT-LCP/mimic-code/blob/c7e07560dc847e32cbb0b2890213e8e7cbd8bc7e/mimic-iv/concepts_duckdb/treatment/ventilation.sql)

Lane B owns builder gaps at `src/easyicu/pi_engine/tools_data.py:349–366`. The D1 vaso indicator was 25.2% at L1 and 97.8% at L2. D1 L1 lacked a comparable onset or ventilation window-table result.

## Changes after Neon review

- Retracted the SI window-swap diagnosis and removed all stock-derived substitutions from the after columns.
- Withdrew LD5-SEP3-V301 and the stock-dependent ventilation prototype. Kept the Sepsis-3 and ventilation defaults, and documented the two ventilation thesis dependencies.
- Rebuilt retained proposals as standard three-context-line diffs against `3c135b3ee`. Ran `git apply --check`, applied each diff on a clean archive, ran `py_compile`, and compared synthetic default frames byte for byte by SHA-256.
- Froze every D1 observed union and restored the ±1 h onset comparison. Resolved the concept dictionary relative to the harness file. Rounded Wilson bounds outwards and omitted intervals for suppressed rates.

| Proposal | Selectable definition | Default proposal | Changelog |
| --- | --- | --- | --- |
| LD5-SI-V301 | `susp_inf_definition=easyicu_v1\|strict_pair_order_v1` | Keep `easyicu_v1` | Added an opt-in exact-tie exclusion for antibiotic–specimen pairing. |
| LD5-NE-RATE-V301 | `norepi_rate_recorded_v301` | Keep `norepi_rate` and `norepi_rate_max` | Added a recorded first-day norepinephrine peak on MIMIC-IV. |
| LD5-NEE-V301 | `norepi_equiv_interval_v1` | Keep `norepi_equiv` | Added a MIMIC-IV concurrent interval peak with the existing dopamine divisor. |
| LD5-SOFA-RESP-V301 | `sofa_resp_pf=easyicu_v1\|fio2_4h_v1` | Keep `easyicu_v1` | Added a four-hour FiO₂ matching option for P:F used by respiratory SOFA. |
| LD5-SOFA-TOTAL-V301 | `sofa_missing=easyicu_v1\|complete_components_v1` | Keep `easyicu_v1` | Added a total SOFA completeness sensitivity. |

| Proposal | Product LOC changed | Default SHA-256 on clean base | Default SHA-256 with diff |
| --- | ---: | --- | --- |
| LD5-SI-V301 | 14 | `db273d2dac367f61649ed9367dab76e77b5e9e4ce165684d91ad3a376768f4b8` | `db273d2dac367f61649ed9367dab76e77b5e9e4ce165684d91ad3a376768f4b8` |
| LD5-NE-RATE-V301 | 50 | `bcfbf2753cdaa2afb62d29341841abf65af1094aac46b9599a655c0ac0bcff6a` | `bcfbf2753cdaa2afb62d29341841abf65af1094aac46b9599a655c0ac0bcff6a` |
| LD5-NEE-V301 | 96 | `520adc2af40e20980b10bcf1c994ba4f346ce24f1dcff3f25fea7480d4dd2888` | `520adc2af40e20980b10bcf1c994ba4f346ce24f1dcff3f25fea7480d4dd2888` |
| LD5-SOFA-RESP-V301 | 9 | `732d9ee98397f1260da7b43f9d4d337e242e3f6aaa3cd44dd424d4bfa733a1fe` | `732d9ee98397f1260da7b43f9d4d337e242e3f6aaa3cd44dd424d4bfa733a1fe` |
| LD5-SOFA-TOTAL-V301 | 5 | `a5cb852cf9bcbd8d89ba8c0acfd2b36968f8d4972a0d2c0c1bdfa17ad5001b0c` | `a5cb852cf9bcbd8d89ba8c0acfd2b36968f8d4972a0d2c0c1bdfa17ad5001b0c` |

## Tests and mutation witnesses

- D2 replay and product mutations from outside the worktree, exit 0, `10 passed in 4.12s` (one file, `--basetemp=$TMPDIR/bt_7`).
- D1 sepsis, SOFA, ventilation and pressor regression, exit 0, `13 passed, 1 warning in 1.07s` (one file, `--basetemp=$TMPDIR/bt_2`).
- Demo SI replay from outside the worktree, exit 0.

| Mutation | Synthetic witness |
| --- | --- |
| SI order and option guards | Equal clocks qualify by default. Strict order rejects a tie, keeps both exact outer limits, and rejects unknown options, incompatible SI modes and continuity. |
| Raw SI read projection | Restricting one table adds the filter field only for that read and keeps the requested columns for the caller. |
| Recorded norepinephrine eligibility | Tested zero rate, recorded-weight sentinel, mg conversion, empty duration, and intervals ending or starting at the window boundary. Separate masks witness Rewritten, positivity and normalized bounds. Non-MIMIC use is rejected. |
| NEE weight and reduction | Zero recorded weight cannot create a phenylephrine dose. Dopamine factor, extra phenylephrine inclusion, concurrent sum, hourly mean and sum of peaks each change the synthetic result. Non-MIMIC use is rejected. |
| P:F option guards | Four-hour matching recovers a late gas with available FiO₂. Unknown option and conflicting match window raise. |
| SOFA completeness | An incomplete total becomes missing only under the completeness option. An unknown missingness option raises. |
| D1 estimator and Wilson | New-only results stay outside the denominator, and abstentions stay in it. Zero versus missing remains a negative mismatch. Whole-stay positives beyond ICU discharge are removed, and the onset comparator retains the ±1 h tolerance. Displayed points lie in their Wilson interval. Suppression removes the CI. |
