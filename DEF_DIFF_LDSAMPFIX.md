# DEF_DIFF for MIMIC-III sampling clocks

Base `b4695dc4290d2862c7aee5fe6b86943cce0c5f13`, implementation `7606f49cdd2946a8be9a1c6b13f39b6337fc1811`. The resolver publishes the callback's timestamp for unaligned unbinned MIMIC-III `samp@v1` and calculates aligned unbinned time as exact elapsed hours from ICU admission. Date-only specimens still use the callback's chartdate plus 12 hours.

## Full-cohort public output

| Database | Concept | Request | Base rows / stays | Fixed rows / stays | Removed / added rows | Affected stays |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| MIMIC-III | `samp` | Default hourly | 202,780 / 48,990 | 202,780 / 48,990 | 0 / 0 | 0 |
| MIMIC-III | `samp` | Native aligned | 492,530 / 48,990 | 492,520 / 48,990 | 446,310 / 446,300 | 45,160 |
| MIMIC-III | `samp` | Native unaligned | 627,020 / 51,300 | 627,020 / 51,300 | 627,020 / 627,020 | 51,300 |
| MIMIC-IV | `samp` | Default hourly | 239,210 / 69,380 | 239,210 / 69,380 | 0 / 0 | 0 |
| MIMIC-IV | `samp` | Native aligned | 620,850 / 69,380 | 620,850 / 69,380 | 0 / 0 | 0 |
| MIMIC-IV | `samp` | Native unaligned | 838,580 / 73,750 | 838,580 / 73,750 | 0 / 0 | 0 |
| eICU | `samp` | Default hourly | 5,240 / 2,700 | 5,240 / 2,700 | 0 / 0 | 0 |
| eICU | `samp` | Native aligned | 14,890 / 2,700 | 14,890 / 2,700 | 0 / 0 | 0 |
| eICU | `samp` | Native unaligned | 16,990 / 2,920 | 16,990 / 2,920 | 0 / 0 | 0 |

Both arms used public `load_concepts`. Native requests used `interval=None` and `aggregate=False`. Comparisons used full row multisets and schema digests with a fixed Python hash seed. A retimed row contributes one removal and one addition. Counts use r10, and 0 denotes verified equality. The maximum measured default hourly change for `samp` is 0%.

## ldmiiiscore sampling comparator

| Arm | Verdict | Exact agreement | Union keys | Exact keys | Date-only witness | Uncovered |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Train30 | `MISMATCH` | 3.7692% | 359,510 | 13,550 | 8,830 | 337,130 |
| Fix | `DD` | 92.1239% | 194,180 | 178,880 | 15,290 | `<10` |

Exact agreement improves by 88.3547 percentage points. The existing comparator's head adapter subtracts ICU admission from the published absolute timestamp for its elapsed-second join. It uses the same stock SELECTs, inclusion rules, witnesses and 98% gate. The minute-floor witness decreases from 337,130 to `<10` disagreements. The date-only witness compares the stock midnight clock with the published noon fallback.

## Inheritors (S2945)

| Database | Concept | Request | Rows / stays per arm | Removed / added rows | Affected stays |
| --- | --- | --- | ---: | ---: | ---: |
| MIMIC-III | `susp_inf` | Default hourly | 241,360 / 32,790 | 0 / 0 | 0 |
| MIMIC-III | `susp_inf` | Native aligned | 241,360 / 32,790 | 0 / 0 | 0 |
| MIMIC-III | `susp_inf` | Native unaligned | 292,090 / 35,250 | 0 / 0 | 0 |

The direct inheritor's row and schema digests match in all three layouts. Measured change is 0 percentage points and 0% relative, so no S2945 flag fires. The registered `sep3` path receives sampling through `susp_inf`, with SOFA supplied independently.

## Self-check (S3003)

- The synthetic public regression failed both native layouts at the base. All three layouts passed at the implementation. The single-defect mutant failed the unaligned layout and passed the aligned unbinned and default hourly layouts.
- All 91 registered callback AST digests, the live definition digest render, and the three tracked LOCK files matched the base. The definition remains `samp@v1`.
- Both replay self-tests reported 438 populated, two intentional skips and zero failures. Full-data runs passed the read guard and 16 GiB gate. MIMIC-III used the projected-table diagnostic via SELECT-only `pgq.sh` with one connection at a time. Clinical output receipts contain aggregates only.
