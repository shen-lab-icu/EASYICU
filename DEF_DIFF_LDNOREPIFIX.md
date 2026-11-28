# DEF_DIFF for norepinephrine equivalents

S3017 ③. The additional hourly comparisons use base `7803db071` and the fixed product from `668da5dad`. The default recursive `norepi_equiv` calculation bypassed the registered inclusive 0–5 output check. The resolver now drops out-of-range computed rows before caching, after the per-drug contributions have been combined. The separately registered opt-in first-day interval-peak method retains its own route.

## Default hourly output

| Concept | Data source | Rows removed (r10) | Affected stays (r10) | Output digest equal | Result |
| --- | --- | ---: | ---: | :---: | --- |
| `norepi_equiv` | MIMIC-IV | 10 | <10 | N | Out-of-range recursive dose rows |
| `norepi_equiv` | eICU | 60 | 10 | N | Out-of-range recursive dose rows |
| `norepi_equiv` | HiRID | 10 | 10 | N | Out-of-range recursive dose rows |
| `norepi_equiv` | AUMC | 20 | <10 | N | Out-of-range recursive dose rows |
| `norepi_equiv` | SICdb | <10 | <10 | Y | No rows removed |
| `norepi_equiv` | MIMIC-IV Demo | <10 | <10 | Y | No rows removed |
| `norepi_equiv` | eICU Demo | <10 | <10 | Y | No rows removed |
| `norepi_equiv` | MIMIC-III | — | — | — | Out of scope under the CSV guard |
| `norepi_equiv` | MIMIC-III Demo | — | — | — | `not_installed` as columnar data |
| `norepi_equiv` | Jinhua | — | — | — | `not_installed` |
| `norepi_equiv` | NWICU | — | — | — | `not_installed` |
| `norepi_equiv` | Zhejiang eICU | — | — | — | `not_installed` |
| `norepi_equiv` | Zigong | — | — | — | `not_installed` |

MIMIC-IV and eICU carry forward the previous full-data audit against `61908e0b9`. The additional comparisons used the public `load_concepts` API with `interval="1h"` and local columnar files. The MIMIC-III CSV guard stayed enabled, and the local MIMIC-III Demo was available as an archive only. Counts are floored to tens, and `<10` includes zero.

For each additional comparison, HEAD had no out-of-range rows, and its output digest matched the base restricted to retained rows. The digest includes table metadata, column names and types, and canonicalized row content. Each checked database removed at most 1% of its baseline hourly rows. The retained rounded receipts also establish that limit for MIMIC-IV and eICU.


## Prior MIMIC-IV and eICU bound checks by mode

| Full source | Request | Base violations (r10) | Fixed violations | Affected stays (r10) | Output digest equal | Retained digest equal |
| --- | --- | ---: | ---: | ---: | :---: | :---: |
| MIMIC-IV | Hourly, `interval="1h"` | 10 | 0 | <10 | N | Y |
| MIMIC-IV | Native, `interval=None, aggregate=False` | 10 | 0 | <10 | N | Y |
| eICU | Hourly, `interval="1h"` | 60 | 0 | 10 | N | Y |
| eICU | Native, `interval=None, aggregate=False` | 60 | 0 | 10 | N | Y |

Each changed row is one baseline violation removed by this fix. The retained digest compares the fixed output with the baseline restricted to retained rows, including missing cells. The comparison binds the table class, column names and dtypes, identifiers, time axis, and row multiset. Zero denotes a verified empty violation set. Nonzero counts use r10.

## Inheritors and controls (S2945)

The effective dictionaries for every registered database and demo profile, including the SOFA-2 overlay, have zero downstream dependencies on `norepi_equiv` at both revisions. The audit checked the dependency entries for every concept, including SOFA cardiovascular, SOFA total, Sepsis-3, KDIGO, and the SOFA-2 cardiovascular, total, and Sepsis-3 variants. The concept digest lock is identical across revisions, and digest governance passed on both.

| Hourly control | Full source | Changed rows | Affected stays | Output digest equal |
| --- | --- | ---: | ---: | :---: |
| `vaso_ind` | MIMIC-IV | 0 | 0 | Y |
| `vaso_ind` | eICU | 0 | 0 | Y |
| `sofa_cardio` | MIMIC-IV | 0 | 0 | Y |
| `sofa_cardio` | eICU | 0 | 0 | Y |

The eICU cardiovascular control used full-cohort batches of 25,000 stays at the hourly interval. No inheritor crossed an S2945 flag threshold.

The resolver allow-list contains one concept. Together with the reverse-dependency audit, this limits the default output changes to the rows above.

## Self-check (S3003)

- The HiRID test preserves its legacy hourly `norepi_rate` and `norepi_rate_max` assertions. It covers both a dropped hour above 5 and a retained hour at exactly 5.
- The bound-disabled product fails at the new HiRID empty-output assertion. The base hourly file passes 92 tests and its digest governance file passes 15. The bounds file was introduced by the fix, and all eight cases fail when overlaid onto the base.
- The fixed product passes 92 hourly tests, eight bounds tests, and 15 digest governance tests. The coverage update changes only tests and documentation.
