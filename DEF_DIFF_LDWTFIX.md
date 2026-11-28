# Static weight source bounds

This comparison pairs base `19571eaf65ef8c59836d4f2ed48d05d79746b8a9` with the product candidate `fd4ea073da18ca9316b95e8f0572526b67c71f63`. The resolver applies the registered inclusive range of 1–500 kg to converted source observations before static channel selection and the stay median. The existing output bounds still apply. Missing observations stay missing, and an all-invalid stay has no usable scalar.

The public `load_concepts` replay uses local columnar data for the full installed cohorts, `merge=False`, and `r_compatible=False`. The default replay uses `interval="1h"` with admission alignment. The scalar replay uses `interval=None, aggregate=False` without alignment, matching the MIMIC-IV reference comparison. The digest covers the output schema, table metadata, and row multiset. Changed rows at the same key count as one removal and one addition. Counts are independently floored to tens, with `<10` covering counts below ten.

## Weight changes by database

| Database | Hourly removed / added / stays | Static scalar removed / added / stays |
| --- | ---: | ---: |
| MIMIC-IV | <10 / 20 / 20 | <10 / 20 / 20 |
| eICU | <10 / 40 / 40 | <10 / 40 / 40 |
| HiRID | Equal | Equal |
| AUMC | Equal | Equal |
| SICdb | <10 / 30 / 30 | <10 / 30 / 30 |
| SICdb 1.0.8 | <10 / 30 / 30 | <10 / 30 / 30 |
| MIMIC-IV Demo | Equal | Equal |
| eICU Demo | <10 / <10 / <10 | <10 / <10 / <10 |

Equal denotes identical schema and row digests in both arms. The local MIMIC-III data are outside the CSV guard comparison scope, and the MIMIC-III Demo has no local columnar install.

## S2945 inheritors and dose controls

Each cell shows removed rows / added rows / affected stays. Equal denotes identical digests. An em dash means the database has no mapping for that dose. The flag uses unrounded figures and fires when the absolute net row change exceeds 0.5 percentage points or the larger added or removed fraction exceeds 1% of base rows.

| Hourly concept | MIMIC-IV | eICU | HiRID | AUMC | SICdb | SICdb 1.0.8 | MIMIC-IV Demo | eICU Demo |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bmi` | <10 / <10 / <10 | <10 / <10 / <10 | Equal | Equal | Equal | Equal | Equal | Equal |
| `uo_6h` | 10 / 80 / <10 | <10 / <10 / <10 | Equal | Equal | Equal | Equal | Equal | Equal |
| `uo_6h_covered_h` | <10 / 70 / <10 | Equal | Equal | Equal | Equal | Equal | Equal | Equal |
| `uo_6h_partial_window` | <10 / 70 / <10 | Equal | Equal | Equal | Equal | Equal | Equal | Equal |
| `uo_12h` | <10 / 80 / <10 | <10 / <10 / <10 | Equal | Equal | Equal | Equal | Equal | Equal |
| `uo_12h_covered_h` | <10 / 70 / <10 | Equal | Equal | Equal | Equal | Equal | Equal | Equal |
| `uo_12h_partial_window` | <10 / 70 / <10 | Equal | Equal | Equal | Equal | Equal | Equal | Equal |
| `uo_24h` | <10 / 70 / <10 | <10 / <10 / <10 | Equal | Equal | Equal | Equal | Equal | Equal |
| `uo_24h_covered_h` | <10 / 70 / <10 | Equal | Equal | Equal | Equal | Equal | Equal | Equal |
| `uo_24h_partial_window` | <10 / 70 / <10 | Equal | Equal | Equal | Equal | Equal | Equal | Equal |

| Hourly dose | MIMIC-IV | eICU | HiRID | AUMC | SICdb | SICdb 1.0.8 | MIMIC-IV Demo | eICU Demo |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `angiotensin_ii_rate` | Equal | — | — | — | — | — | Equal | — |
| `angiotensin_ii_rate_max` | Equal | — | — | — | — | — | Equal | — |
| `dobu_rate` | Equal | Equal | Equal | Equal | Equal | Equal | Equal | Equal |
| `dobu_rate_max` | Equal | Equal | Equal | Equal | Equal | Equal | Equal | Equal |
| `dopa_rate` | Equal | Equal | — | Equal | Equal | Equal | Equal | Equal |
| `dopa_rate_max` | Equal | Equal | — | Equal | Equal | Equal | Equal | Equal |
| `enoximone_rate` | — | — | — | Equal | — | — | — | — |
| `enoximone_rate_max` | — | — | — | Equal | — | — | — | — |
| `epi_rate` | Equal | Equal | Equal | Equal | Equal | Equal | Equal | Equal |
| `epi_rate_max` | Equal | Equal | Equal | Equal | Equal | Equal | Equal | Equal |
| `milrinone_rate` | Equal | Equal | Equal | — | — | — | Equal | — |
| `milrinone_rate_max` | Equal | Equal | Equal | — | — | — | Equal | — |
| `norepi_equiv` | Equal | Equal | Equal | Equal | Equal | Equal | Equal | Equal |
| `norepi_rate` | Equal | Equal | Equal | Equal | Equal | Equal | Equal | Equal |
| `norepi_rate_max` | Equal | Equal | Equal | Equal | Equal | Equal | Equal | Equal |
| `phn_rate` | Equal | Equal | — | Equal | Equal | Equal | Equal | Equal |
| `phn_rate_max` | Equal | Equal | — | Equal | Equal | Equal | Equal | Equal |
| `propofol_rate` | Equal | Equal | Equal | Equal | Equal | Equal | Equal | Equal |
| `remifentanil_rate` | — | — | Equal | Equal | — | — | — | — |

All BMI and weight-normalized urine changes fall below the S2945 thresholds. The largest relative change reported among those metrics is 0.005% for MIMIC-IV BMI. The raw `height` and `urine` control digests match in every replayed dataset. MIMIC-IV and eICU dose sources obtain their denominators from source-specific inputs. The HiRID, AUMC, and SICdb per-kg routes include callbacks that resolve static weight. All 100 mapped per-kg rate cells and all eight norepinephrine-equivalent composite cells have matching digests.

## MIMIC-IV D1 re-gate

**DD** at **94.3%** exact agreement. The observed union covers 92,640 stays, and 87,370 agree exactly (r10). The replay uses the pinned mimic-code first-day admission-weight SQL and the saved stock scalar. The bounded candidate replaces the unbounded product witness from LDWTATTR. The product comparison has fewer than ten unexplained stays and the verdict predicate finds zero confirmed bounds-leak defects. The source fallback, time window, and reducer definitions still differ between EasyICU and the stock SQL.

## Self-check (S3003)

- The synthetic regression fails in all three cases on the base and passes on the candidate. Removing the upper mask makes all three fail. The cases exercise ranked admission and daily inputs, pounds and grams conversion, both inclusive endpoints, missing values, and all-invalid input.
- Definition rendering matches byte-for-byte for all 443 registered definitions, and the LOCK files match the base. Definition governance, registered output bounds, weight-dependent callback loading, and batch invariance tests pass.
- The single product branch is reached only during static weight resolution. The hourly replay covers BMI, each normalized urine window and its evidence fields, and each mapped per-kg dose rate. The independent source controls match the base.
- The full-data arms ran serially with the read guard on cores 72–75 after the 16 GiB gate. Peak sampled process-tree RSS was 9,667,496 KiB. The pinned base has no replay self-test file, so S3002 does not apply.
