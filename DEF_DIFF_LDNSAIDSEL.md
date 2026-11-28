# DEF_DIFF for NSAID selectors

S3025, base `61908e0b927481ea14b71c548e74e9377de9e913` versus the commit containing this report. The MIMIC-IV eMAR selector admitted aspirin into the registered non-aspirin `nsaid@v2` class. Removing that regex alternative corrects the implementation in place. [NSAID selector audit](NSAID_SELECTORS.md)

## Default hourly output

| Concept | Full source | Rows base → HEAD (r10) | Rows changed (r10) | Stays affected (r10) | Digest equal | Defect removed |
| --- | --- | ---: | ---: | ---: | :---: | --- |
| `nsaid@v2` | MIMIC-IV | 73,510 → 11,400 | 62,110 | 17,930 | N | Aspirin qualified as NSAID administration. |
| `vancomycin_piperacillin_tazobactam` | MIMIC-IV | 61,790 → 61,790 | 0 | 0 | Y | |
| `vancomycin_piperacillin_tazobactam` | eICU | 0 → 0 | 0 | 0 | Y | |

The guarded public loader evaluated `interval="1h"` on the full MIMIC-IV v3.1 cohort of 94,450 stays and the full eICU cohort of 200,850 stays. The row diff compares stay, hour and value. Output digests include table class, time column, column dtypes and the sorted row hashes in each identical cohort batch. All nonzero counts are rounded down to tens independently. The eICU `nsaid` mapping is unavailable on both revisions.

## Inheritors (S2945)

| Derivation | Full source | Positive stays base → HEAD (r10) | Stays losing positivity (r10) | Absolute change (pp) | Relative change | Flag |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `nsaid_24h` L1 | MIMIC-IV | 16,190 → 2,430 | 13,760 | −14.57 | −84.99% | `INHERITOR_FLAG` |
| `nsaid_24h` L2 | MIMIC-IV | 16,190 → 2,430 | 13,760 | −14.57 | −84.99% | `INHERITOR_FLAG` |
| `nsaid_24h` | eICU | Unavailable on both revisions | | | | |
| `vancomycin_piperacillin_tazobactam` | MIMIC-IV | 7,380 → 7,380 | 0 | 0.00 | 0.00% | |
| `vancomycin_piperacillin_tazobactam` | eICU | 0 → 0 | 0 | 0.00 | n/a | |

`nsaid_24h` is a conformance reduction of the public hourly concept. L1 uses the half-open first 24 hours. L2 also clips to ICU discharge. Each reduction has 13,760 changed stay-level positive statuses (r10), so equality is N in both layers. Percentage-point change uses the entire source cohort. Relative change uses the base positive count. The percentages were calculated before count rounding. [Conformance registration and window](tools/conformance/concepts_cov_ldcvm.py#L26) · [L2 reduction](tools/conformance/concepts_cov_ldcvm.py#L91)

The effective MIMIC-IV and eICU dictionary walk included the SOFA-2 overlay, recursive sub-concepts, declared dependencies and source-specific concept overrides. It found zero registered downstream consumers of `nsaid` or `nsaid_24h`, including SOFA, SOFA-2, KDIGO and both Sepsis-3 variants. The nephrotoxin module exports `nsaid` as a member. Its co-exposure concept uses `vancomycin_iv` and `piperacillin_tazobactam`. [Module membership](src/easyicu/concept/catalog.py#L881) · [Co-exposure dependencies](src/easyicu/data/concept-dict.json#L41815)

The registered-definition digest comparison covers 443 entries. Only `nsaid` changed, from `567c6763987f` to `553e34d11487`, under the same `nsaid@v2` identity.
