# DEF_DIFF for eICU vasopressor episode ties and clocks

**STOP `default_gt1pct`.** The first full-eICU hourly pass exceeded the 1% changed-row limit for `dobu_dur`. The audit exited at that row.

Baseline `0d493616549dbce44d48bdee75a26aaa5435cf60`. Audited implementation `47448b98c7bc0963bf2a06eba40e256a39ef54d7`.

At a tied source minute within a stay and drug label, a nonpositive or missing setting takes precedence. The pinned eICU-code SQL aggregates drug-name flags by stay and minute without considering dose, so it leaves conflicting settings unresolved. The stop priority follows EasyICU's hourly dose policy. [Pinned infusion SQL](https://github.com/MIT-LCP/eicu-code/blob/34cece8c70771a3fab48da84d4c47f0e133ca021/concepts/pivoted/pivoted-infusion.sql#L196) · [Hourly setting policy](src/easyicu/concept/dose_rate.py#L152)

The eICU `*60` dispatch restores whole source minutes before the duration-window merge and end-exclusive rate join. Published duration values remain in hours.

| Concept | Baseline rows / stays | Fixed rows / stays | Changed rows / stays | Gate |
| --- | ---: | ---: | ---: | --- |
| `adh_rate` | 65,080 / 2,160 | 65,080 / 2,160 | <10 / <10 | Pass |
| `adh_rate_max` | 65,080 / 2,160 | 65,080 / 2,160 | <10 / <10 | Pass |
| `dobu_dur` | 3,260 / 2,000 | 3,220 / 2,000 | 30 / <10 | `default_gt1pct` |

The gate uses exact counts. The table floors each count to ten independently. The stop left the other hourly rows, native audit, inheritor checks, Demo audit and presence re-gate pending.
