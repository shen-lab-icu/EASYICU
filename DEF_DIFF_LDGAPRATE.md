# S2995 native medication-rate bounds

The resolver applies the registered inclusive limits to finalized native rate rows even when the source validated their legacy hourly coverage. The default 1-hour route keeps the existing source coverage and active-time aggregation.

The comparisons use merged base `a7413ed19` and implementation `517774ea6`. Both loads used the full local columnar sources for eICU and HiRID through the public concept API (`load_concepts(..., merge=False, r_compatible=False)`). Native requests used `interval=None` and hourly requests used `interval="1h"`. Both revisions used the same API and source options.

## Medication rates

Counts use r10. Totals and differences are rounded independently, with `<10` covering counts below ten. Each cell with a slash shows rows followed by distinct stays. Changed stays have at least one changed row. Every native head output matches the base output filtered to the registered inclusive limits.

| Database | Concept | Native base | Native head | Native changed | Default hourly base and head | Default hourly changed |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| eICU | `adh_rate` | 65,080 / 2,160 | 65,060 / 2,160 | 10 / 10 | 65,080 / 2,160 | Equal (`<10` / `<10`) |
| eICU | `adh_rate_max` | 65,080 / 2,160 | 65,040 / 2,160 | 30 / 20 | 65,080 / 2,160 | Equal (`<10` / `<10`) |
| HiRID | `dobu_rate` | 112,820 / 4,320 | 112,810 / 4,320 | `<10` / `<10` | 112,820 / 4,320 | Equal (`<10` / `<10`) |
| HiRID | `dobu_rate_max` | 112,820 / 4,320 | 112,790 / 4,320 | 20 / 20 | 112,820 / 4,320 | Equal (`<10` / `<10`) |
| HiRID | `epi_rate` | 45,240 / 2,640 | 45,240 / 2,640 | `<10` / `<10` | 45,240 / 2,640 | Equal (`<10` / `<10`) |
| HiRID | `epi_rate_max` | 45,240 / 2,640 | 45,220 / 2,640 | 10 / 10 | 45,240 / 2,640 | Equal (`<10` / `<10`) |
| HiRID | `milrinone_rate` | 18,070 / 860 | 18,060 / 860 | `<10` / `<10` | 18,070 / 860 | Equal (`<10` / `<10`) |
| HiRID | `milrinone_rate_max` | 18,070 / 860 | 18,060 / 860 | `<10` / `<10` | 18,070 / 860 | Equal (`<10` / `<10`) |
| HiRID | `norepi_rate` | 191,230 / 9,220 | 191,220 / 9,220 | `<10` / `<10` | 191,230 / 9,220 | Equal (`<10` / `<10`) |
| HiRID | `norepi_rate_max` | 191,230 / 9,220 | 191,170 / 9,220 | 60 / 60 | 191,230 / 9,220 | Equal (`<10` / `<10`) |
| HiRID | `propofol_rate` | 384,930 / 16,980 | 384,840 / 16,980 | 80 / 80 | 384,930 / 16,980 | Equal (`<10` / `<10`) |
| HiRID | `remifentanil_rate` (control) | 2,920 / 200 | 2,920 / 200 | Equal (`<10` / `<10`) | 2,920 / 200 | Equal (`<10` / `<10`) |
| eICU Demo 2.0.1 | `adh_rate` | 440 / 20 | 440 / 20 | Equal (`<10` / `<10`) | 440 / 20 | Equal (`<10` / `<10`) |
| eICU Demo 2.0.1 | `adh_rate_max` | 440 / 20 | 440 / 20 | Equal (`<10` / `<10`) | 440 / 20 | Equal (`<10` / `<10`) |

All default hourly rate outputs had equal row multisets (zero rows and zero stays changed; no full-database default output exceeds the >1% `default_gt1pct` threshold). The HiRID `remifentanil_rate` control and both eICU Demo 2.0.1 rates also had equal native row multisets. Demo comparisons are report-only.

## Inheritors

Inheritors evaluated on full eICU (`norepi_equiv`, `vaso_ind`, `sofa_cardio`) and full HiRID (`norepi_equiv`, `vaso_ind`, `dobu60`, `epi60`, `norepi60`, `sofa_cardio`) under both the default 1-hour route (`interval="1h"`) and the native route (`interval=None`). `INHERITOR_FLAG` is computed from unrounded counts and fires when the positive-row share shifts by >0.5 percentage points or positive-row count shifts by >1% relative.

| Database | Inheritor | Default hourly base and head | Default hourly changed | Native base and head | Native changed | `INHERITOR_FLAG` |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| eICU | `norepi_equiv` | 463,840 / 12,460 | Equal (`<10` / `<10`) | 463,840 / 12,460 | 10 / 10 | No |
| eICU | `vaso_ind` | 1,570,060 / 36,430 | Equal (`<10` / `<10`) | 1,570,060 / 36,430 | Equal (`<10` / `<10`) | No |
| eICU | `sofa_cardio` | 12,100,680 / 195,470 | Equal (`<10` / `<10`) | 12,100,680 / 195,470 | Equal (`<10` / `<10`) | No |
| HiRID | `norepi_equiv` | 224,970 / 10,180 | Equal (`<10` / `<10`) | 224,970 / 10,180 | Equal (`<10` / `<10`) | No |
| HiRID | `vaso_ind` | 322,610 / 12,180 | Equal (`<10` / `<10`) | 322,610 / 12,180 | Equal (`<10` / `<10`) | No |
| HiRID | `dobu60` | 112,350 / 4,220 | Equal (`<10` / `<10`) | 107,020 / 4,220 | Equal (`<10` / `<10`) | No |
| HiRID | `epi60` | 44,600 / 2,370 | Equal (`<10` / `<10`) | 42,070 / 2,370 | Equal (`<10` / `<10`) | No |
| HiRID | `norepi60` | 186,750 / 7,910 | Equal (`<10` / `<10`) | 173,680 / 7,910 | Equal (`<10` / `<10`) | No |
| HiRID | `sofa_cardio` | 1,798,470 / 33,890 | Equal (`<10` / `<10`) | 1,798,470 / 33,890 | Equal (`<10` / `<10`) | No |

All default hourly inheritor outputs on full eICU and full HiRID had equal row multisets. On the native route, only eICU `norepi_equiv` changed (`10` rows across `10` stays, r10), reflecting the bounded native `adh_rate` inputs; every other native inheritor had an equal row multiset. No inheritor triggered `INHERITOR_FLAG`, and no full-database default output changed.

## Definition identity and versioning

Registered callback ASTs, live definition digests (`6e2f3f703f3eeaa6400aac44e97560a3715bcec112b2c69a690517a85fd6bb13`), and LOCK are unchanged. `CHANGELOG.md` records the fix under `Definition changes / implementation fixes`.
