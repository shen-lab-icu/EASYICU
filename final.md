STATUS: RPLD5_DONE

Harness and tests committed as `881d8c3c6` and `eb8a99f4b` (250 harness LOC, 159 synthetic-test LOC). Seven private proposal diffs, each ≤100 product LOC. Product changes are in unapplied diffs.

Full aggregate report at `/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/laneD/results/d2_ld5/D2_REPORT.md`. Observed-union agreement and 95% Wilson CIs shown. `neg` counts assessable-negative mismatches.

| bucket | mechanism (by recomputation) | stays (r10) | owner file:line @3c135b3ee | proposal id / disclosure | agreement before → after (counterfactual) | thesis-relevant? |
| --- | --- | --- | --- | --- | --- | --- |
| Suspected infection · excess positives | Rebuilt stock prescription eligibility, specimen pairing and ICU attribution from raw source relations. | 24160 | src/easyicu/concept/callbacks.py:7051, src/easyicu/scores/sepsis.py:258 | LD5-SI-V301 | 74.4 [74.1,74.7] (94450) → ≥98 [100.0,100.0] (94450) · neg <10 → <10 | yes · S3 SOFA/sepsis |
| Suspected infection · pairing | With stock inputs fixed, separately swapped the timed windows, substituted EasyICU prescription names, removed route exclusions, and removed specimen type eligibility. | 14460 | src/easyicu/scores/sepsis.py:333, src/easyicu/concept/callback_apply.py:2583 | LD5-SI-V301 probes | Swap 74.4 [74.1,74.7] (94450) → 88.2 [88.0,88.5] (94450) | yes · S3 SOFA/sepsis |
| Sepsis-3 · value_large and unexplained | Applied absolute SOFA ≥2 to every qualifying SI, selected by SI and SOFA time. Native SI and SOFA used for this intervention. | 4470 | src/easyicu/scores/sepsis.py:522, :566, :588 | LD5-SEP3-V301 · D-SEP-CUMMIN | 82.4 [82.2,82.7] (94450) → 75.3 [75.1,75.6] (94450) · neg <10 → <10 | yes · S3 SOFA/sepsis |
| Sepsis-3 · source interaction | Rebuilt score qualification with stock SI and stock rolling SOFA. Counts include corrected reference-only and EasyICU-only positives. | 16570 | src/easyicu/concept/callbacks.py:6251, src/easyicu/scores/sepsis.py:447 | LD5-SI-V301 + LD5-SEP3-V301 + LD5-SOFA-TOTAL-V301 | 82.4 [82.2,82.7] (94450) → 99.9 [100.0,100.0] (94450) · neg <10 → <10 | yes · S3 SOFA/sepsis |
| Sepsis-3 · onset ±1 h | Compared SOFA timestamp and SI timestamp for the qualifying pair, including missed and extra onset observations. | 32720 | src/easyicu/scores/sepsis.py:588, :593 | LD5-SEP3-V301 and source alignment | 28.4 [28.0,28.9] (45750) → 99.9 [99.9,100.0] (40940) · neg 1530 → <10 | yes · S3 SOFA/sepsis |
| Norepinephrine rate · unexplained | Used the existing hourly peak, then independently reduced recorded inputevents rates by positive interval overlap and stock unit handling. | 5560 | src/easyicu/concept/callback_apply.py:3016, src/easyicu/concept/dose_rate.py:190 | LD5-NE-RATE-V301 · D-NE-RATE disclosure | 57.9 [57.1,58.8] (13240) → ≥98 [99.9,100.0] (13240) · neg <10 → <10 | yes · S4 vasopressor/NEE |
| Norepinephrine equivalent · unexplained, value_large, missing_ref_only | Summed drugs with simultaneous exposure on interval boundaries. Recomputed dopamine and vasopressin factors and tested nonconcurrent agent peaks. | 14240 | src/easyicu/concept/callbacks.py:2898 | LD5-NEE-V301 | 43.8 [43.3,44.5] (25390) → ≥98 [100.0,100.0] (23810) · neg <10 → <10 | yes · S4 vasopressor/NEE |
| Ventilation · first-day flag | Rebuilt chart-based episodes from settings and oxygen delivery, with stock class priority and a 14-hour split. | 8150 | src/easyicu/concept/callbacks.py:5037, src/easyicu/concept/callback_apply.py:3084 | LD5-VENT-V301 | 91.3 [91.2,91.5] (94450) → 99.9 [100.0,100.0] (94450) · neg <10 → <10 | unknown · none assigned by S2595 |
| Ventilation · duration | Rebuilt chart-based episodes from settings and oxygen delivery, with stock class priority and a 14-hour split. | 27070 | src/easyicu/concept/callbacks.py:5037, src/easyicu/concept/callback_apply.py:3084 | LD5-VENT-V301 | 71.3 [71.0,71.6] (94450) → ≥98 [100.0,100.0] (94450) · neg <10 → <10 | unknown · none assigned by S2595 |
| Ventilation · class | Rebuilt chart-based episodes from settings and oxygen delivery, with stock class priority and a 14-hour split. | 12050 | src/easyicu/concept/callbacks.py:5037, src/easyicu/concept/callback_apply.py:3084 | LD5-VENT-V301 | 87.2 [87.0,87.5] (94450) → ≥98 [100.0,100.0] (94450) · neg <10 → <10 | unknown · none assigned by S2595 |
| SOFA total [0,24) · respiratory | Substituted the stock rolling respiratory component on aligned ICU-relative hours, retaining five native components. | 8130 | src/easyicu/concept/callbacks.py:3420, :3540 | LD5-SOFA-RESP-V301 | 79.5 [79.3,79.8] (94440) → 87.9 [87.7,88.1] (94440) · neg 40 → 40 | yes · S3 SOFA/sepsis |
| SOFA total [0,24) · remaining components | Substituted each component and all six together before taking the maximum of the hourly sum. | 19160 | src/easyicu/concept/callbacks.py:2985, :3540 | LD5-SOFA-TOTAL-V301 · D-SOFA-NA | 79.5 [79.3,79.8] (94440) → 99.7 [99.7,99.8] (94440) · neg 40 → 100 | yes · S3 SOFA/sepsis |
| L1 builder gaps | D1 counted Sepsis-3 positive-only absence and vasopressor indicator absence. Ventilation requires builder window-table support. | ~50,870 Sepsis-3 | src/easyicu/pi_engine/tools_data.py:369 | Lane B C200/G4b and WF1-10 | Sepsis-3 and vent L1 outside this run. Vaso indicator L1 25.2%, L2 97.8%. | yes · S3/S4, vent unknown |

Tests exit 0 · `66 passed, 1 warning in 4.08s`. Proposal diffs passed `git apply --check --unidiff-zero`.

| Mutation witness | Expected result |
| --- | --- |
| Pressors | Changing row rate, units, recorded weight, zero inclusion, overlap or amount/duration changes the synthetic peak. |
| NEE | Factor changes, largest drug, and sum of peaks produce different equivalent doses. |
| Ventilation | Gap, terminal endpoint, singleton, tracheostomy, and HFNC mutations change episode outcomes. |
| Sepsis-3 | First versus any SI and absolute versus cumulative-minimum scoring change qualification. |
| Suspected infection | Swapped pairing, date-only exclusion, route, drug names and specimen eligibility change qualification. |
| SOFA and metric | Each component changes the sum. Grid, both-missing exclusion and negative mismatch are exercised. |

Open mechanisms include the remaining native antibiotic-channel and within-component SOFA differences. Additive adapters still need registry integration and full raw-input parity. Lane B owns the builder gaps.

Git remote `origin` points to `no_push`. The commits are local.
