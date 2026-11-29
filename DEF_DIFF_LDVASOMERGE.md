# DEF_DIFF_LDVASOMERGE

Base `61908e0b927481ea14b71c548e74e9377de9e913`. HEAD `a1453732597a5cd2521718773132a2eb74ed56e3`. The r2 inheritor comparisons ran against product revision `07baa76cd6cc1a5723e02d39d639dabfe55b2275`, which has identical source and tests.

Full eICU, public `load_concepts`, default definition, explicit `interval="1h"`, native output. The digest hashes canonical sorted output rows. Counts are floored to ten and small cells are reported as `<10`.

| Database | Concept | Base rows | HEAD rows | Rows changed | Stays affected | Added | Removed | Digest equal | Defect removed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| eICU | `vaso_ind@v2` | 1,568,050 | 1,569,880 | 1,830 | 40 | 1,830 | <10 | N | A shorter same-start duration overwrote a longer duration for the same drug if it arrived last. Max by drug and normalized stay/start key preserves the covered hours. |

Reversing the incoming row order of each drug-duration component produced a digest equal to the ordinary-order HEAD output. The comparison originally ran at `51f993a0d3c186b88326d4e58755d8299812393f`. The final amend added only the changelog. The verification receipt confirms byte identity of product and tests across the amend. [Default comparison](default_vaso_ind.log) · [HEAD binding](verify.log)

The eICU D1 replay found `<10` uncovered hours across `1,569,880` union observations at its registered SOFA-2 adjunct stage. The prior run reported `1,830` uncovered at the same stage. The HEAD comparison stops at that stage before the keep-last diagnostic. [HEAD replay](closure.log) · [Prior replay](../codex_ldeuattr/run_vaso_ind.log)

## Inheritors (S2945)

The eICU dependency path is `vaso_ind` → `sofa_cardio` → `sofa` → `sep3`. The cardiovascular scorer uses the first edge for dependency ordering and drops the indicator before merging its score inputs. The registered dictionaries have no path from this indicator to KDIGO, SOFA-2 or `sep3_sofa2`.

| eICU 1h inheritor | Rows changed (r10) | Stays affected (r10) | Digest equal | Absolute / relative change | INHERITOR_FLAG |
| --- | ---: | ---: | --- | --- | --- |
| `sofa_cardio` | <10 | <10 | Y | 0 pp / 0% | None |
| `sofa` | <10 | <10 | Y | 0 pp / 0% | None |
| `sep3` | <10 | <10 | Y | 0 pp / 0% | None |

The 48 GiB slot completed the unbatched `sofa_cardio` base and HEAD runs. The other inheritors completed in-unit using the public loader's full-cohort in-process batching. All used native output, default definitions and an explicit 1h interval. Equal digests mean no output change and no flags at the >0.5 pp absolute or >1% relative thresholds. [Cardiovascular comparison](default_sofa_cardio.heavy48.log) · [SOFA and Sepsis-3 comparison](default_sofa_sep3.batched.log)
