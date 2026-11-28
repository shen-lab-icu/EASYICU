# DEF_DIFF for the MIMIC-III native signed urine clock

The comparison uses base `b01e6d519b64c1eaf67e66ce7d6a94106e85ca2c`. MIMIC-III native signed urine uses the full-precision ICU-relative timestamp for the stay/time sum and its receipts. The resolver publishes the relative minute after netting and applies the existing post-sum bounds to each native observation. The same correction covers the datetime and epoch-microsecond clock paths. The registered definition and version stay in place.

## Full-cohort public output

| Database | Concept | Request | Base rows / stays | Fixed rows / stays | Removed / added rows | Affected stays | DEF_DIFF |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| MIMIC-III | `urine` | Default hourly | 3,311,390 / 53,710 | 3,311,390 / 53,710 | 0 / 0 | 0 | 0 |
| MIMIC-III | `urine` | Native, timestamp projection | 3,361,220 / 53,710 | 3,361,220 / 53,710 | 203,280 / 203,280 | 45,650 | Receipt fields |
| MIMIC-III | `urine` | Native, epoch-microsecond projection | 3,311,390 / 53,710 | 3,361,220 / 53,710 | 3,305,810 / 3,355,640 | 53,690 | Time, net volume and receipts |
| MIMIC-IV | `urine` | Default hourly | 4,057,990 / 90,460 | 4,057,990 / 90,460 | 0 / 0 | 0 | 0 |
| MIMIC-IV | `urine` | Native | 4,124,820 / 90,460 | 4,124,820 / 90,460 | 0 / 0 | 0 | 0 |
| eICU | `urine` | Default hourly | 3,569,280 / 160,190 | 3,569,280 / 160,190 | 0 / 0 | 0 | 0 |
| eICU | `urine` | Native | 3,569,280 / 160,190 | 3,569,280 / 160,190 | 0 / 0 | 0 | 0 |

The public `load_concepts` calls used separate tables. Native requests use `interval=None` and the registered sum selected by the default `aggregate` argument. The MIMIC-III table projection uses SELECT-only PostgreSQL source rows for all stays and the registered urine item IDs. The epoch diagnostic encodes that projection's chart timestamps as epoch microseconds and omits store time. The timestamp projection's stay, published minute and net-volume columns match exactly. Base and fixed unaligned timestamp-projection requests reproduce the corresponding aligned native digests.

Rows are compared as multisets, including column order, dtypes and receipt fields. An updated row contributes one removal and one addition. Patient-level counts are floored to tens. A displayed zero denotes verified equality. MIMIC-IV uses the shared signed reducer. eICU uses the common resolver with its offset-based urine source.

## Inheritors (S2945)

The standard MIMIC-III timestamp projection gives matching row multisets for the following urine-derived outputs. Counts apply to both revisions. All measured default outputs have zero change.

| Database | Concept | Default rows / stays | Native rows / stays | Default / native DEF_DIFF |
| --- | --- | ---: | ---: | --- |
| MIMIC-III | `urine24` | 5,315,370 / 53,710 | 5,315,380 / 53,710 | 0 / 0 |
| MIMIC-III | `urine24_observed_ml` | 5,315,370 / 53,710 | 5,315,380 / 53,710 | 0 / 0 |
| MIMIC-III | `urine24_available_at` | 5,315,370 / 53,710 | 5,315,380 / 53,710 | 0 / 0 |
| MIMIC-III | `urine24_covered_h` | 5,315,370 / 53,710 | 5,315,380 / 53,710 | 0 / 0 |
| MIMIC-III | `urine24_est` | 5,315,370 / 53,710 | 5,315,380 / 53,710 | 0 / 0 |
| MIMIC-III | `urine24_est_available_at` | 5,315,370 / 53,710 | 5,315,380 / 53,710 | 0 / 0 |
| MIMIC-III | `urine24_uses_future` | 5,315,370 / 53,710 | 5,315,380 / 53,710 | 0 / 0 |

These comparisons give zero affected stays and no `INHERITOR_FLAG` at the 0.5 percentage point or 1% relative thresholds. The native identity for the stay, published minute and volume columns also covers the urine inputs selected by the fluid-balance callbacks. The renal SOFA dependency explicitly requests aggregation and gets the hourly urine input under both request modes.

## Self-check (S3003)

- The public regression separates two native times within one published minute and nets same-time irrigation input and output. Both native cases fail at the base and on the early-floor mutant. Both default hourly cases pass at every revision.
- All 91 registered callback ASTs, the live definition digest render and the three tracked LOCK files match across revisions.
- Full runs passed the 16 GiB gate and the guard self-check. The MIMIC-III MetaVision CSV guard remained active. PostgreSQL SELECTs used at most one connection. No credentialed row values or identifiers were emitted.
