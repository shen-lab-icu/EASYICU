# Engine changelog

## 0.1.6

- **behaviour change: direct kdigo_creatinine baseline excludes same-time peers**.
  Both rolling windows use creatinine measurements taken strictly before the
  current timestamp. In the full MIMIC-IV serial comparison against
  `91bc23170`, baseline changed in 100 stays and stage changed in
  30 stays in the first 24 h. Over the whole stay, baseline changed in
  170 stays and stage changed in 40 stays. Counts are rounded
  down to the nearest 10 and nonzero counts below 10 are suppressed.
  See the lane D `d2_ld8k/measure.tsv` ledger.
  [KDIGO 2012, Kidney International Supplements 2(1), p. 19](https://doi.org/10.1038/kisup.2011.32).
  [Pinned MIMIC-IV DuckDB SQL, lines 29 and 42](https://github.com/MIT-LCP/mimic-code/blob/c7e07560dc847e32cbb0b2890213e8e7cbd8bc7e/mimic-iv/concepts_duckdb/organfailure/kdigo_creatinine.sql#L29-L42).
