# LDVASOMERGE2 definition and output differences

The reviewed implementation on `b07b21c68` used `a14537325` as its base. The S3031 chain ports it onto `19571eaf6`. The [chain audit](RESEAL_CHAIN_S3031.md) records the same-version `vaso_ind@v2` digest transition authorized by S3017 ② and S3031.

The eICU duration callback resolves simultaneous source points before calculating the next-point span, giving a stop precedence. The legacy rate converter uses the largest numeric setting at a tied start. The vaso indicator parses both numeric hours and unit-bearing durations before choosing the longest shared-start span.

## Reviewed eICU hourly output changes

Counts are r10. A changed row is a published key with an added, removed, or changed output. Affected stays are counted across those keys. Counts below ten are suppressed as `<10`.

| Concept | Changed rows | Affected stays |
| --- | ---: | ---: |
| `dobu_dur` | 30 | <10 |
| `dopa_dur` | <10 | <10 |
| `epi_dur` | <10 | <10 |
| `norepi_dur` | 580 | 80 |
| `vaso_ind` | 180 | 30 |
| `dobu60` | 30 | <10 |
| `dopa60` | <10 | <10 |
| `epi60` | <10 | <10 |
| `norepi60` | 560 | 80 |
| `sofa_cardio` | 550 | 60 |
| `sofa2_cardio` | 550 | 60 |
| `sofa` | 600 | 20 |
| `sofa2` | 700 | 20 |

The reviewed hourly rates `dobu_rate`, `dopa_rate`, `epi_rate`, `norepi_rate`, `phn_rate`, `milrinone_rate`, `propofol_rate`, `midazolam_rate`, and `fentanyl_rate` retained their base digests. The six corresponding vaso maximum-rate outputs also matched. `norepi_equiv`, `sep3` (including the `sep3_sofa1` alias), `sep3_sofa2`, `circ_event`, and `circ_failure` retained their base digests.

The 25 directly replayed vaso and infusion outputs matched under native and reversed input order. No inheritor crossed the reviewed S2945 effect thresholds. The SOFA and SOFA-2 changes use their published hourly keys, including `charttime` for SOFA-2.
