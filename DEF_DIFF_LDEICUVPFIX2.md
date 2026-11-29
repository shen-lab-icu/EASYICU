# eICU vasopressor episode DEF_DIFF

Baseline `0d493616549dbce44d48bdee75a26aaa5435cf60`. Audited implementation `913da28562b5362d9851513ec7ccbeadc7613000`.

**STOP `default_gt1pct`.** Full-eICU hourly `dobu_dur` and `norepi_dur` both exceeded the 1% changed-row limit. The r3 ruling applies the same gate to every default concept.

## Implementation fixes

- D-tie (`913da2856`) uses ascending `infusiondrugid` within a stay, drug label and minute. It retains each setting and keeps input order for callers that lack the source key. The pinned eICU-code infusion reference groups presence flags by stay and source minute and leaves same-minute episode ordering unspecified. The full-eICU audit confirmed that the key reaches the duration callback. Sorting by that key still changed the baseline results.
- D-clock (`47448b98c`) reconstructs the exact source-minute start and duration before the eICU `*60` window and its end-exclusive join. Public durations are emitted in hours.

## Full eICU default hourly

The table reports r10 aggregates. The gate uses unrounded internal counts.

| Concept | Baseline rows / stays | Candidate rows / stays | Changed rows / stays | Hourly gate |
| --- | ---: | ---: | ---: | --- |
| `adh_rate` | 65,080 / 2,160 | 65,080 / 2,160 | &lt;10 / &lt;10 | Pass |
| `adh_rate_max` | 65,080 / 2,160 | 65,080 / 2,160 | &lt;10 / &lt;10 | Pass |
| `dobu_dur` | 3,260 / 2,000 | 3,260 / 2,000 | 40 / &lt;10 | STOP |
| `dopa_dur` | 4,700 / 3,230 | 4,700 / 3,230 | &lt;10 / &lt;10 | Pass |
| `epi_dur` | 3,030 / 2,270 | 3,030 / 2,270 | &lt;10 / &lt;10 | Pass |
| `norepi_dur` | 44,880 / 27,030 | 44,850 / 27,030 | 560 / 70 | STOP |
| `dobu60` | 59,110 / 1,810 | 59,100 / 1,810 | 30 / &lt;10 | Pass |
| `dopa60` | 82,640 / 2,880 | 82,640 / 2,880 | &lt;10 / &lt;10 | Pass |
| `epi60` | 12,060 / 1,360 | 12,060 / 1,360 | &lt;10 / &lt;10 | Pass |
| `norepi60` | 222,670 / 10,970 | 222,680 / 10,970 | 300 / 50 | Pass |

The gate stopped the audit after the direct hourly concepts. Full-eICU native outputs, inheritor comparisons in both modes, the report-only Demo audit, the eight-row presence re-gate and the train-tip full-suite comparison remain pending.
