# DEF_DIFF for MIMIC-IV native suspicion clocks

The implementation baseline is `b4695dc4290d2862c7aee5fe6b86943cce0c5f13`. Explicit native `susp_inf` requests (`interval=None, aggregate=False`) use the antibiotic and culture clocks delivered by the native MIMIC-IV resolver. Supplied intervals still use the registered dependency reducers on the supplied grid. The change applies to MIMIC-IV and MIMIC-IV Demo. The registered definitions and versions are unchanged.

## Public output comparison

The comparison requests each concept separately over all ICU stays in each data source. The hourly arms use the public default interval. The native arms set `interval=None, aggregate=False`. The row multiset check includes column order, dtypes, stay keys, clocks and concept values. An updated row contributes one removal and one addition. Counts are independently floored to tens, and equality indicates a matching schema and row multiset fingerprint.

| Database | Concept | Request | Base rows / stays | Head rows / stays | Removed / added rows | Affected stays | Result |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| MIMIC-IV | `susp_inf` | Hourly | 1,929,380 / 52,690 | 1,929,380 / 52,690 | <10 / <10 | <10 | Equal |
| MIMIC-IV | `sep3` | Hourly | 38,230 / 38,230 | 38,230 / 38,230 | <10 / <10 | <10 | Equal |
| MIMIC-IV | `susp_inf` | Native | 1,929,380 / 52,690 | 2,286,280 / 52,680 | 89,420 / 446,330 | 52,520 | Native clocks |
| MIMIC-IV | `sep3` | Native | — | — | — | — | Grid required in both arms |
| MIMIC-IV Demo 2.2 | `susp_inf` | Hourly | 3,050 / 80 | 3,050 / 80 | <10 / <10 | <10 | Equal |
| MIMIC-IV Demo 2.2 | `sep3` | Hourly | 60 / 60 | 60 / 60 | <10 / <10 | <10 | Equal |
| MIMIC-IV Demo 2.2 | `susp_inf` | Native | 3,050 / 80 | 3,680 / 80 | 150 / 780 | 80 | Native clocks |
| MIMIC-IV Demo 2.2 | `sep3` | Native | — | — | — | — | Grid required in both arms |
| eICU | `susp_inf` | Hourly | 97,440 / 30,050 | 97,440 / 30,050 | <10 / <10 | <10 | Equal |
| eICU | `sep3` | Hourly | 22,130 / 22,130 | 22,130 / 22,130 | <10 / <10 | <10 | Equal |
| eICU | `susp_inf` | Native | 97,440 / 30,050 | 97,440 / 30,050 | <10 / <10 | <10 | Equal |
| eICU | `sep3` | Native | — | — | — | — | Grid required in both arms |
| MIMIC-III projected | `susp_inf` | Hourly | 241,360 / 32,790 | 241,360 / 32,790 | <10 / <10 | <10 | Equal |
| MIMIC-III projected | `sep3` | Hourly | 18,360 / 18,360 | 18,360 / 18,360 | <10 / <10 | <10 | Equal |
| MIMIC-III projected | `susp_inf` | Native | 241,360 / 32,790 | 241,360 / 32,790 | <10 / <10 | <10 | Equal |
| MIMIC-III projected | `sep3` | Native | — | — | — | — | Grid required in both arms |

The Demo comparisons select the verified 2.2 data directory through the `miiv` API key. The MIMIC-III diagnostic uses all ICU stays in the typed PostgreSQL projection of ICU stays, charts, labs, outputs, admissions, prescriptions, cultures, MetaVision infusions and the item dictionary. Each projection query used one SELECT-only `pgq.sh` connection with the MetaVision CSV guard active.

The paired hourly outputs match with 2,048 versus 8,192 stays per batch for full MIMIC-IV and 8,192 versus 24,576 for eICU. The other comparisons use the same batch size on each side.

## Inheritors (S2945)

The default hourly `sep3` fingerprints match for each cohort. The 24-hour SOFA window requires a supplied grid for `sep3`. Its native request gives the same precondition outcome at both revisions. The direct `sep3` and `sep3_sofa2` dependency calls resolve `susp_inf` with the automatic reducer. The corrected branch requires an explicit native request and a disabled reducer. The measured default changes are 0 percentage points and 0% relative, with zero `INHERITOR_FLAG` findings.

## Self-check (S3003)

- The native synthetic public API case fails on the base and on a single-predicate mutant. The fixture covers antibiotic-first and culture-first pairs. Its default hourly and supplied two-hour controls pass on every arm.
- All 91 registered callback fingerprints, the live definition digest and the three tracked LOCK files match.
- The S3002 replay passed before the comparisons. The full-data commands passed gate 16 and the guard self-check. The full train 30 suite comparison has zero new failures after applying the guarded retry rule to one SICdb resource-budget note.
