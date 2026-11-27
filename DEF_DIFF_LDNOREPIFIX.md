# DEF_DIFF for norepinephrine equivalents

S3017 ③, base `61908e0b927481ea14b71c548e74e9377de9e913` versus the commit containing this report. The default recursive `norepi_equiv` calculation bypassed the registered inclusive 0–5 output check. The resolver now drops out-of-range computed rows before caching, after the per-drug contributions have been combined. The separately registered opt-in first-day interval-peak method retains its own route.

## Default hourly output

| Concept | Full source | Changed rows (r10) | Affected stays (r10) | Output digest equal | Defect removed |
| --- | --- | ---: | ---: | :---: | --- |
| `norepi_equiv` | MIMIC-IV | 10 | <10 | N | Out-of-range recursive dose rows |
| `norepi_equiv` | eICU | 60 | 10 | N | Out-of-range recursive dose rows |

## Bound check by mode

| Full source | Request | Base violations (r10) | Fixed violations | Affected stays (r10) | Output digest equal | Retained digest equal |
| --- | --- | ---: | ---: | ---: | :---: | :---: |
| MIMIC-IV | Hourly, `interval="1h"` | 10 | 0 | <10 | N | Y |
| MIMIC-IV | Native, `interval=None, aggregate=False` | 10 | 0 | <10 | N | Y |
| eICU | Hourly, `interval="1h"` | 60 | 0 | 10 | N | Y |
| eICU | Native, `interval=None, aggregate=False` | 60 | 0 | 10 | N | Y |

Each changed row is one baseline violation removed by this fix. The retained digest compares the fixed output with the baseline restricted to retained rows, including missing cells. The comparison binds the table class, column names and dtypes, identifiers, time axis, and row multiset. Zero denotes a verified empty violation set. Nonzero counts use r10.

## Inheritors and controls (S2945)

The effective MIMIC-IV and eICU dictionaries, including the SOFA-2 overlay, have no downstream dependency on `norepi_equiv`. The cardiovascular score uses arterial pressure and drug-specific rates and duration qualifiers. SOFA uses the cardiovascular component, and Sepsis-3 uses the SOFA total. KDIGO uses renal inputs. The same dependency audit covered the SOFA-2 cardiovascular component, SOFA-2 total, and SOFA-2 Sepsis-3 variant. All 443 registered concept definition digests are equal across revisions.

| Hourly control | Full source | Changed rows | Affected stays | Output digest equal |
| --- | --- | ---: | ---: | :---: |
| `vaso_ind` | MIMIC-IV | 0 | 0 | Y |
| `vaso_ind` | eICU | 0 | 0 | Y |
| `sofa_cardio` | MIMIC-IV | 0 | 0 | Y |
| `sofa_cardio` | eICU | 0 | 0 | Y |

The eICU cardiovascular control used full-cohort batches of 25,000 stays at the hourly interval. No inheritor crossed an S2945 flag threshold.

The resolver allow-list contains one concept. Together with the reverse-dependency audit, this limits the default output changes to the rows above.
