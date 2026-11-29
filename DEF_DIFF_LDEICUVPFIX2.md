# eICU vasopressor episode DEF_DIFF

Baseline `0d493616549dbce44d48bdee75a26aaa5435cf60`. The r3 hourly audit ran at `913da28562b5362d9851513ec7ccbeadc7613000`. The r4 audits use `3759d7a5d43ab2267d9d211eab993d3d773f9ed5`, which has the same implementation.

## Implementation fixes

- D-tie orders same-minute settings for each stay and drug label by ascending `infusiondrugid`. Later source entries are later states. All charted settings are retained. The pinned eICU-code infusion query groups presence by stay and minute and leaves episode tie order unspecified. [Pinned eICU-code query](https://github.com/MIT-LCP/eicu-code/blob/34cece8c70771a3fab48da84d4c47f0e133ca021/concepts/pivoted/pivoted-infusion.sql#L197-L220)
- The baseline loader returned the filtering scan's Parquet row order, which the duration helper's stable sort carried through within tied minutes. That order depended on storage and loading rather than on source-entry order. [Baseline Parquet scan](src/easyicu/datasource.py#L2085) · `src/easyicu/utils/callback_utils.py:931` at `0d4936165`
- D-clock reconstructs the exact source-minute start and duration before the eICU `*60` window and its end-exclusive join. Public durations are emitted in hours.

## Full eICU

The S2970 ruling accepts the observed `dobu_dur` and `norepi_dur` changes as the implementation effect of replacing incidental load order with source-entry order. Hourly and native reproduce the same r10 counts. `dobu_dur` changes 40 of 3,260 baseline rows across fewer than 10 stays. `norepi_dur` changes 560 of 44,880 baseline rows across 70 stays.

Reported counts use r10. The default-concept gate uses the unrounded counts to test for a change above 1%. The inheritor gates use absolute prevalence change above 0.5 percentage points or relative change above 1%.

### Hourly

| Concept | Baseline rows / stays | Candidate rows / stays | Changed rows / stays | Gate |
| --- | ---: | ---: | ---: | --- |
| `adh_rate` | 65080 / 2160 | 65080 / 2160 | &lt;10 / &lt;10 | Pass |
| `adh_rate_max` | 65080 / 2160 | 65080 / 2160 | &lt;10 / &lt;10 | Pass |
| `dobu_dur` | 3260 / 2000 | 3260 / 2000 | 40 / &lt;10 | S2970 exception |
| `dopa_dur` | 4700 / 3230 | 4700 / 3230 | &lt;10 / &lt;10 | Pass |
| `epi_dur` | 3030 / 2270 | 3030 / 2270 | &lt;10 / &lt;10 | Pass |
| `norepi_dur` | 44880 / 27030 | 44850 / 27030 | 560 / 70 | S2970 exception |
| `dobu60` | 59110 / 1810 | 59100 / 1810 | 30 / &lt;10 | Pass |
| `dopa60` | 82640 / 2880 | 82640 / 2880 | &lt;10 / &lt;10 | Pass |
| `epi60` | 12060 / 1360 | 12060 / 1360 | &lt;10 / &lt;10 | Pass |
| `norepi60` | 222670 / 10970 | 222680 / 10970 | 300 / 50 | Pass |
| `vaso_ind` | 1568280 / 36420 | 1568360 / 36420 | 90 / 20 | Pass |
| `norepi_equiv` | 463840 / 12460 | 463840 / 12460 | &lt;10 / &lt;10 | Pass |
| `sofa_cardio` | 12100690 / 195470 | 12100690 / 195470 | 190 / 40 | Pass |
| `sofa` | 15891080 / 198870 | 15891080 / 198870 | 70 / 10 | Pass |
| `sep3` | 22130 / 22130 | 22130 / 22130 | &lt;10 / &lt;10 | Pass |
| `vaso_ind` (SOFA-2) | 1568280 / 36420 | 1568360 / 36420 | 90 / 20 | Pass |
| `sofa2_cardio` | 12110800 / 195500 | 12110800 / 195500 | 190 / 40 | Pass |
| `sofa2` | 16135020 / 199150 | 16135020 / 199150 | 100 / 10 | Pass |
| `sep3_sofa2` | 24130 / 24130 | 24130 / 24130 | &lt;10 / &lt;10 | Pass |

### Native

| Concept | Baseline rows / stays | Candidate rows / stays | Changed rows / stays | Gate |
| --- | ---: | ---: | ---: | --- |
| `adh_rate` | 65080 / 2160 | 65080 / 2160 | &lt;10 / &lt;10 | Pass |
| `adh_rate_max` | 65080 / 2160 | 65080 / 2160 | &lt;10 / &lt;10 | Pass |
| `dobu_dur` | 3260 / 2000 | 3260 / 2000 | 40 / &lt;10 | S2970 exception |
| `dopa_dur` | 4700 / 3230 | 4700 / 3230 | &lt;10 / &lt;10 | Pass |
| `epi_dur` | 3030 / 2270 | 3030 / 2270 | &lt;10 / &lt;10 | Pass |
| `norepi_dur` | 44880 / 27030 | 44850 / 27030 | 560 / 70 | S2970 exception |
| `dobu60` | 56470 / 1810 | 56470 / 1810 | 30 / &lt;10 | Pass |
| `dopa60` | 78730 / 2880 | 78740 / 2880 | &lt;10 / &lt;10 | Pass |
| `epi60` | 10930 / 1330 | 10930 / 1330 | &lt;10 / &lt;10 | Pass |
| `norepi60` | 206670 / 10740 | 206670 / 10740 | 390 / 60 | Pass |
| `vaso_ind` | 1568280 / 36420 | 1568360 / 36420 | 90 / 20 | Pass |
| `norepi_equiv` | 463840 / 12460 | 463840 / 12460 | &lt;10 / &lt;10 | Pass |
| `sofa_cardio` | 12100690 / 195470 | 12100690 / 195470 | 190 / 40 | Pass |
| `sofa` | n/a | n/a | n/a | Matching `ScoreGridUndeclaredError` |
| `sep3` | n/a | n/a | n/a | Matching `ScoreGridUndeclaredError` |
| `vaso_ind` (SOFA-2) | 1568280 / 36420 | 1568360 / 36420 | 90 / 20 | Pass |
| `sofa2_cardio` | 12110800 / 195500 | 12110800 / 195500 | 190 / 40 | Pass |
| `sofa2` | n/a | n/a | n/a | Matching `SOFA2InputError`, `ScoreGridUndeclaredError` |
| `sep3_sofa2` | n/a | n/a | n/a | Matching `SOFA2InputError`, `ScoreGridUndeclaredError` |

All comparable full-eICU results passed the default and inheritor gates with the two S2970 exceptions above. The four native score requests marked with matching errors returned corresponding grid or input errors on both arms. The final SOFA-2 receipts verify those outcomes across every segment.

## eICU Demo

The Demo audit is report-only. Both grids remained within the reporting thresholds. Native score requests with unavailable grids produced matching typed errors.

### Hourly

| Concept | Baseline rows / stays | Candidate rows / stays | Changed rows / stays | Result |
| --- | ---: | ---: | ---: | --- |
| `adh_rate` | 440 / 20 | 440 / 20 | &lt;10 / &lt;10 | Within report thresholds |
| `adh_rate_max` | 440 / 20 | 440 / 20 | &lt;10 / &lt;10 | Within report thresholds |
| `dobu_dur` | 20 / 10 | 20 / 10 | &lt;10 / &lt;10 | Within report thresholds |
| `dopa_dur` | 40 / 30 | 40 / 30 | &lt;10 / &lt;10 | Within report thresholds |
| `epi_dur` | 10 / 10 | 10 / 10 | &lt;10 / &lt;10 | Within report thresholds |
| `norepi_dur` | 420 / 260 | 420 / 260 | &lt;10 / &lt;10 | Within report thresholds |
| `dobu60` | 360 / 10 | 360 / 10 | &lt;10 / &lt;10 | Within report thresholds |
| `dopa60` | 430 / 20 | 430 / 20 | &lt;10 / &lt;10 | Within report thresholds |
| `epi60` | 30 / &lt;10 | 30 / &lt;10 | &lt;10 / &lt;10 | Within report thresholds |
| `norepi60` | 2030 / 100 | 2030 / 100 | &lt;10 / &lt;10 | Within report thresholds |
| `vaso_ind` | 11880 / 350 | 11880 / 350 | &lt;10 / &lt;10 | Within report thresholds |
| `norepi_equiv` | 3630 / 120 | 3630 / 120 | &lt;10 / &lt;10 | Within report thresholds |
| `sofa_cardio` | 131430 / 2430 | 131430 / 2430 | &lt;10 / &lt;10 | Within report thresholds |
| `sofa` | 180400 / 2480 | 180400 / 2480 | &lt;10 / &lt;10 | Within report thresholds |
| `sep3` | 220 / 220 | 220 / 220 | &lt;10 / &lt;10 | Within report thresholds |
| `vaso_ind` (SOFA-2) | 11880 / 350 | 11880 / 350 | &lt;10 / &lt;10 | Within report thresholds |
| `sofa2_cardio` | 131470 / 2430 | 131470 / 2430 | &lt;10 / &lt;10 | Within report thresholds |
| `sofa2` | 183360 / 2480 | 183360 / 2480 | &lt;10 / &lt;10 | Within report thresholds |
| `sep3_sofa2` | 240 / 240 | 240 / 240 | &lt;10 / &lt;10 | Within report thresholds |

### Native

| Concept | Baseline rows / stays | Candidate rows / stays | Changed rows / stays | Result |
| --- | ---: | ---: | ---: | --- |
| `adh_rate` | 440 / 20 | 440 / 20 | &lt;10 / &lt;10 | Within report thresholds |
| `adh_rate_max` | 440 / 20 | 440 / 20 | &lt;10 / &lt;10 | Within report thresholds |
| `dobu_dur` | 20 / 10 | 20 / 10 | &lt;10 / &lt;10 | Within report thresholds |
| `dopa_dur` | 40 / 30 | 40 / 30 | &lt;10 / &lt;10 | Within report thresholds |
| `epi_dur` | 10 / 10 | 10 / 10 | &lt;10 / &lt;10 | Within report thresholds |
| `norepi_dur` | 420 / 260 | 420 / 260 | &lt;10 / &lt;10 | Within report thresholds |
| `dobu60` | 340 / 10 | 340 / 10 | &lt;10 / &lt;10 | Within report thresholds |
| `dopa60` | 400 / 20 | 400 / 20 | &lt;10 / &lt;10 | Within report thresholds |
| `epi60` | 30 / &lt;10 | 30 / &lt;10 | &lt;10 / &lt;10 | Within report thresholds |
| `norepi60` | 1890 / 100 | 1890 / 100 | &lt;10 / &lt;10 | Within report thresholds |
| `vaso_ind` | 11880 / 350 | 11880 / 350 | &lt;10 / &lt;10 | Within report thresholds |
| `norepi_equiv` | 3630 / 120 | 3630 / 120 | &lt;10 / &lt;10 | Within report thresholds |
| `sofa_cardio` | 131430 / 2430 | 131430 / 2430 | &lt;10 / &lt;10 | Within report thresholds |
| `sofa` | n/a | n/a | n/a | Matching `ScoreGridUndeclaredError` |
| `sep3` | n/a | n/a | n/a | Matching `ScoreGridUndeclaredError` |
| `vaso_ind` (SOFA-2) | 11880 / 350 | 11880 / 350 | &lt;10 / &lt;10 | Within report thresholds |
| `sofa2_cardio` | 131470 / 2430 | 131470 / 2430 | &lt;10 / &lt;10 | Within report thresholds |
| `sofa2` | n/a | n/a | n/a | Matching `SOFA2InputError` |
| `sep3_sofa2` | n/a | n/a | n/a | Matching `SOFA2InputError` |

## Presence re-gate

| Projection | Baseline | Candidate |
| --- | --- | --- |
| `dobu60@v2` | MISMATCH | DD |
| `dobu_dur@v1` | MISMATCH | MISMATCH |
| `dopa60@v1` | MISMATCH | DD |
| `dopa_dur@v1` | MISMATCH | DD |
| `epi60@v2` | MISMATCH | DD |
| `epi_dur@v1` | MISMATCH | DD |
| `norepi60@v2` | MISMATCH | DD |
| `norepi_dur@v1` | MISMATCH | MISMATCH |
