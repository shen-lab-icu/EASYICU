# Native medication-rate bounds accounting

S3017 implementation fix against `2cbf67003`. Source callbacks own the legacy hourly bounds counts. The resolver records the finalized native rejections under `native_rate_output`, which is outside source-table QC warnings. No definition version changes.

## Full-data output comparison

The default hourly interval is one hour. Cells show changed rows / changed stays, rounded down to tens. Each cell compares exactly equal (`DEF_DIFF 0`).

| Database | Concept | Default hourly | Native |
| --- | --- | --- | --- |
| eICU | `adh_rate` | <10 / <10 | <10 / <10 |
| eICU | `adh_rate_max` | <10 / <10 | <10 / <10 |
| HiRID | `dobu_rate` | <10 / <10 | <10 / <10 |
| HiRID | `dobu_rate_max` | <10 / <10 | <10 / <10 |
| HiRID | `epi_rate` | <10 / <10 | <10 / <10 |
| HiRID | `epi_rate_max` | <10 / <10 | <10 / <10 |
| HiRID | `milrinone_rate` | <10 / <10 | <10 / <10 |
| HiRID | `milrinone_rate_max` | <10 / <10 | <10 / <10 |
| HiRID | `norepi_rate` | <10 / <10 | <10 / <10 |
| HiRID | `norepi_rate_max` | <10 / <10 | <10 / <10 |
| HiRID | `propofol_rate` | <10 / <10 | <10 / <10 |

`INHERITOR_FLAG=False` by identity (S2970). All 22 direct cells above are exactly equal to `2cbf67003`, so every inheritor receives identical inputs. The inheritor definitions and registered callbacks are unchanged. The lane D ruling therefore closes the inheritor gate by identity and skips the separate inheritor runs.
