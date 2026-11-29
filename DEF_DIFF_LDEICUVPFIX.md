# DEF_DIFF for eICU vasopressin units and infusion durations

The vasopressin rate helper reads the final nonempty parenthesized unit on the label. The duration helper checks the inclusive five-hour gap using timedeltas and converts episode endpoints to hours after grouping.

The package registrations dispatch both helpers only for eICU and eICU Demo. Duration callers are `dobu_dur`, `dopa_dur`, `epi_dur` and `norepi_dur`. Phenylephrine and vasopressin have no registered duration binding to this helper.

Audited baseline `b01e6d519b64c1eaf67e66ce7d6a94106e85ca2c` and implementation `1a3bf1f1cd03958cb8ae1aa5c8c6696934d279d7`.

Each cell gives baseline, fixed, and changed counts as rows / stays. Counts use r10, with counts below ten displayed as `<10`. Changes compare the stay and time row multisets, including value changes, additions and removals. The default-output gate uses exact changed rows and changed stays against their respective baseline denominators. A Demo threshold crossing is report-only.

S2945 flags use the exact change in positive-stay coverage, with a 0.5 percentage-point cohort threshold and a 1% baseline-relative threshold. The full-eICU score audit uses disjoint batches of up to 3,000 stays. Each native cell either reports an output comparison or names the error shared identically by both arms across every batch.

## Full eICU

| Concept | Default hourly | Native | Flags |
| --- | --- | --- | --- |
| `adh_rate` | 65080 / 2160 → 65080 / 2160 · <10 / <10 | 65080 / 2160 → 65080 / 2160 · <10 / <10 | — |
| `adh_rate_max` | 65080 / 2160 → 65080 / 2160 · <10 / <10 | 65080 / 2160 → 65080 / 2160 · <10 / <10 | — |
| `dobu_dur` | 3260 / 2000 → 3260 / 2000 · 20 / 10 | 3260 / 2000 → 3260 / 2000 · 20 / 10 | — |
| `dopa_dur` | 4700 / 3230 → 4700 / 3230 · 20 / 10 | 4700 / 3230 → 4700 / 3230 · 20 / 10 | — |
| `epi_dur` | 3030 / 2270 → 3030 / 2270 · <10 / <10 | 3030 / 2270 → 3030 / 2270 · <10 / <10 | — |
| `norepi_dur` | 44900 / 27030 → 44880 / 27030 · 130 / 80 | 44900 / 27030 → 44880 / 27030 · 130 / 80 | — |
| `dobu60` | 59040 / 1810 → 59110 / 1810 · 60 / 10 | 56410 / 1810 → 56470 / 1810 · 60 / 10 | — |
| `dopa60` | 82560 / 2880 → 82640 / 2880 · 70 / 10 | 78660 / 2880 → 78730 / 2880 · 70 / 10 | — |
| `epi60` | 12050 / 1350 → 12060 / 1360 · 10 / <10 | 10920 / 1330 → 10930 / 1330 · 10 / <10 | — |
| `norepi60` | 222490 / 10970 → 222670 / 10970 · 180 / 30 | 206490 / 10740 → 206670 / 10740 · 170 / 30 | — |
| `vaso_ind` | 1568050 / 36420 → 1568280 / 36420 · 220 / 50 | 1568050 / 36420 → 1568280 / 36420 · 220 / 50 | — |
| `norepi_equiv` | 463840 / 12460 → 463840 / 12460 · <10 / <10 | 463840 / 12460 → 463840 / 12460 · <10 / <10 | — |
| `sofa_cardio` | 12100690 / 195470 → 12100690 / 195470 · 300 / 60 | 12100690 / 195470 → 12100690 / 195470 · 300 / 60 | — |
| `sofa` | 15891080 / 198870 → 15891080 / 198870 · 400 / 30 | Both arms raised `ScoreGridUndeclaredError` | — |
| `sep3` | 22130 / 22130 → 22130 / 22130 · <10 / <10 | Both arms raised `ScoreGridUndeclaredError` | — |
| `vaso_ind` (SOFA-2 profile) | 1568050 / 36420 → 1568280 / 36420 · 220 / 50 | 1568050 / 36420 → 1568280 / 36420 · 220 / 50 | — |
| `sofa2_cardio` (SOFA-2 profile) | 12110800 / 195500 → 12110800 / 195500 · 300 / 60 | 12110800 / 195500 → 12110800 / 195500 · 300 / 60 | — |
| `sofa2` (SOFA-2 profile) | 16135020 / 199150 → 16135020 / 199150 · 350 / 30 | Both arms raised `SOFA2InputError` / `ScoreGridUndeclaredError` | — |
| `sep3_sofa2` (SOFA-2 profile) | 24130 / 24130 → 24130 / 24130 · <10 / <10 | Both arms raised `SOFA2InputError` / `ScoreGridUndeclaredError` | — |

## eICU Demo

| Concept | Default hourly | Native | Flags |
| --- | --- | --- | --- |
| `adh_rate` | 440 / 20 → 440 / 20 · <10 / <10 | 440 / 20 → 440 / 20 · <10 / <10 | — |
| `adh_rate_max` | 440 / 20 → 440 / 20 · <10 / <10 | 440 / 20 → 440 / 20 · <10 / <10 | — |
| `dobu_dur` | 20 / 10 → 20 / 10 · <10 / <10 | 20 / 10 → 20 / 10 · <10 / <10 | — |
| `dopa_dur` | 40 / 30 → 40 / 30 · <10 / <10 | 40 / 30 → 40 / 30 · <10 / <10 | `demo_gt1pct` (hourly) |
| `epi_dur` | 10 / 10 → 10 / 10 · <10 / <10 | 10 / 10 → 10 / 10 · <10 / <10 | — |
| `norepi_dur` | 420 / 260 → 420 / 260 · <10 / <10 | 420 / 260 → 420 / 260 · <10 / <10 | — |
| `dobu60` | 360 / 10 → 360 / 10 · <10 / <10 | 340 / 10 → 340 / 10 · <10 / <10 | — |
| `dopa60` | 430 / 20 → 430 / 20 · <10 / <10 | 390 / 20 → 400 / 20 · <10 / <10 | `demo_gt1pct` (hourly) |
| `epi60` | 30 / <10 → 30 / <10 · <10 / <10 | 30 / <10 → 30 / <10 · <10 / <10 | — |
| `norepi60` | 2030 / 100 → 2030 / 100 · <10 / <10 | 1890 / 100 → 1890 / 100 · <10 / <10 | — |
| `vaso_ind` | 11880 / 350 → 11880 / 350 · <10 / <10 | 11880 / 350 → 11880 / 350 · <10 / <10 | — |
| `norepi_equiv` | 3630 / 120 → 3630 / 120 · <10 / <10 | 3630 / 120 → 3630 / 120 · <10 / <10 | — |
| `sofa_cardio` | 131430 / 2430 → 131430 / 2430 · <10 / <10 | 131430 / 2430 → 131430 / 2430 · <10 / <10 | — |
| `sofa` | 180400 / 2480 → 180400 / 2480 · <10 / <10 | Both arms raised `ScoreGridUndeclaredError` | — |
| `sep3` | 220 / 220 → 220 / 220 · <10 / <10 | Both arms raised `ScoreGridUndeclaredError` | — |
| `vaso_ind` (SOFA-2 profile) | 11880 / 350 → 11880 / 350 · <10 / <10 | 11880 / 350 → 11880 / 350 · <10 / <10 | — |
| `sofa2_cardio` (SOFA-2 profile) | 131470 / 2430 → 131470 / 2430 · <10 / <10 | 131470 / 2430 → 131470 / 2430 · <10 / <10 | — |
| `sofa2` (SOFA-2 profile) | 183360 / 2480 → 183360 / 2480 · <10 / <10 | Both arms raised `SOFA2InputError` | — |
| `sep3_sofa2` (SOFA-2 profile) | 240 / 240 → 240 / 240 · <10 / <10 | Both arms raised `SOFA2InputError` | — |

## Presence comparator

| Projection | Baseline → fixed verdict | Fixed exact agreement |
| --- | --- | ---: |
| `adh_rate@v1` | MISMATCH → MISMATCH | 29.66% |
| `adh_rate_max@v1` | MISMATCH → MISMATCH | 29.66% |
| `epi_dur@v1` | MISMATCH → DD | 6.26% |

The comparator reuses the pinned eICU-code presence projection and the prior directional waterfall. The epinephrine exact-clock residual no longer blocks DD.

## Self-check (S3003)

Both implementation regressions fail at the base and pass at the fixed code. Each single-helper revert is caught by its regression. The base replay and registered definition digest tests passed. Registered callbacks, definition digests and LOCK files have no diff. No full-eICU concept triggered `default_gt1pct` or `INHERITOR_FLAG`.
