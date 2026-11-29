# eICU vasopressor episode DEF_DIFF

**STOP `default_gt1pct` on full-eICU hourly `norepi_dur`.** The exact changed-row ratio exceeded 1% of baseline. S2970 grants the exception for hourly `dobu_dur`.

Baseline `0d493616549dbce44d48bdee75a26aaa5435cf60`. Audited branch head `68596cd802186cb4cdea8cbb67eaf043a2225ec6`. The comparison reused the prior DEF_DIFF harness and `safe_compare`. Counts use r10. The gate uses exact changed rows and changed stays against their respective baseline denominators.

## Implementation fixes

- For each stay, drug label and source minute, a nonpositive or missing infusion setting takes priority. This follows the EasyICU hourly active-rate policy. The pinned eICU-code SQL groups drug-presence flags by stay and minute and leaves dose priority unspecified. [Pinned infusion.sql](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/laneD/codex_ldpgpart/tmp/eicu-code/infusion.sql:196) · [Hourly active rate](src/easyicu/concept/dose_rate.py#L152)
- eICU `dobu60`, `dopa60`, `epi60` and `norepi60` reconstruct episode starts and durations on the source-minute clock before the window merge and end-exclusive rate join. Public duration outputs remain in hours.

## Full eICU default hourly

| Concept | Baseline rows / stays | Fixed rows / stays | Changed rows / stays | Gate |
| --- | ---: | ---: | ---: | --- |
| `adh_rate` | 65080 / 2160 | 65080 / 2160 | <10 / <10 | Pass |
| `adh_rate_max` | 65080 / 2160 | 65080 / 2160 | <10 / <10 | Pass |
| `dobu_dur` | 3260 / 2000 | 3220 / 2000 | 30 / <10 | S2970 exception |
| `dopa_dur` | 4700 / 3230 | 4700 / 3230 | <10 / <10 | Pass |
| `epi_dur` | 3030 / 2270 | 3030 / 2270 | <10 / <10 | Pass |
| `norepi_dur` | 44880 / 27030 | 44390 / 27030 | 580 / 80 | **STOP `default_gt1pct`** |

S2970 records 38 changed rows for `dobu_dur` on the continuation audit. The previous result depended on incidental input order when same-minute settings conflicted. The fixed stop priority deterministically resolves those settings, which accounts for the accepted implementation change.

## Pending at stop

The remaining hourly `*60` and downstream comparisons, the native audit, the inheritor thresholds, the report-only eICU Demo audit and the eight-row presence re-gate remain pending. The guarded train-tip comparison was interrupted at the gate stop. The suite verdict remains pending.
