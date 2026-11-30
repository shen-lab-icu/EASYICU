# Evidence for definition differences

These summaries preserve the definition rules cited by Lane D D1/D4 Ledger 4 at EasyICU pin `8b66f486b`. The ledger line locates the full adjudication in that snapshot. Each section names the associated evidence report and includes the comparison rationale for this release bundle.

The stock comparisons use the Lane D mimic-code and eICU-code projections. Each rationale applies to the database and version shown. The rows document observed definition differences at the release pin. Clinical acceptance belongs to the expert review.

For implementation details at the release pin, see the [concept dictionary](../../src/easyicu/data/concept-dict.json), [channel selection](../../src/easyicu/concept/source_channel.py), [renal conformance rules](../../tools/conformance/concepts_renal.py), [medication conformance rules](../../tools/conformance/concepts_cov_ldcvm.py), and [respiratory conformance rules](../../tools/conformance/concepts_ldcov.py).

## d1-ldwitcarry

Lane D source `D1_LDWITCARRY.md`.
Related tracked evidence [NSAID_SELECTORS.md](../../NSAID_SELECTORS.md), [DEF_DIFF_LDNSAIDSEL.md](../../DEF_DIFF_LDNSAIDSEL.md).

| Ledger 4 line | Database | Registered definition | Definition difference |
| --- | --- | --- | --- |
| 17 | MIMIC-IV | `abx@v1` | EasyICU requires eligible antibacterial ICU items with positive amount or rate, or a route-eligible prescription with positive dose. It rolls onset across ICU stays, clips carry-in to admission and retains unknown exposure. The mimic-code projection assigns raw prescription starts within the ICU stay and produces a binary flag. |
| 34 | MIMIC-IV | `anion_gap@v2` | EasyICU uses the measured-gap draw clock and valid units, assigns the specimen to a stay and clips to its episode before taking the first-day minimum. The mimic-code SQL links by subject and takes the minimum of chemistry specimen maxima in its inclusive first-day window. |
| 235 | MIMIC-IV | `nsaid@v2` | EasyICU requires non-aspirin systemic administration through eMAR or qualifying ICU inputs. The mimic-code prescription comparator includes aspirin and does not require confirmed administration. |

## d4cov

Lane D source `D4_D4COV.md`.

| Ledger 4 line | Database | Registered definition | Definition difference |
| --- | --- | --- | --- |
| 144 | MIMIC-IV | `fio2_set@v1` | EasyICU uses eligible set-FiO₂ chart values, normalizes fractions to percent and reduces by hourly median. The mimic-code ventilator-settings pivot uses its native setting projection. |
| 246 | MIMIC-IV | `pafi@v1` | EasyICU pairs hourly arterial PaO₂ minima with normalized FiO₂ medians within two hours and bounds the ratio. The mimic-code arterial gas projection uses same-panel FiO₂ or eligible earlier chart FiO₂ at the gas draw. |
| 256 | MIMIC-IV | `peep@v1` | EasyICU reduces bounded set PEEP within the comparison windows. The mimic-code ventilator-settings comparator pools set and total PEEP. |

## d4cvm

Lane D source `D4_D4CVM.md`.

| Ledger 4 line | Database | Registered definition | Definition difference |
| --- | --- | --- | --- |
| 20 | MIMIC-IV | `adh_rate@v1` | EasyICU scales vasopressin to units per minute and computes an hourly active-time mean of concurrent infusions. The mimic-code comparison uses the eligible stock infusion segments and its native rate units. |
| 102 | MIMIC-IV | `dobu_rate@v2` | EasyICU normalizes eligible infusion settings and computes an active-time-weighted mean of the concurrent rates in each ICU-relative hour. The mimic-code projection uses native rate intervals and the stock timing window. |
| 105 | MIMIC-IV | `dopa_dur@v1` | EasyICU clips eligible duration intervals to ICU departure, unions overlapping order segments, bridges gaps up to five minutes and compares the longest first-day episode. The mimic-code duration reference sums link-order segments. |
| 106 | MIMIC-IV | `dopa_rate@v1` | EasyICU normalizes eligible infusion settings and computes an active-time-weighted mean of the concurrent rates in each ICU-relative hour. The mimic-code projection uses native rate intervals and the stock timing window. |
| 107 | MIMIC-IV | `dopa_rate_max@v1` | EasyICU takes the maximum concurrent rate over positive overlap with its admission-relative hour and applies its rate eligibility rules. The mimic-code comparison uses its stock rate segments and timing window. |
| 122 | MIMIC-IV | `epi_dur@v1` | EasyICU clips eligible duration intervals to ICU departure, unions overlapping order segments, bridges gaps up to five minutes and compares the longest first-day episode. The mimic-code duration reference sums link-order segments. |
| 123 | MIMIC-IV | `epi_rate@v2` | EasyICU normalizes eligible infusion settings and computes an active-time-weighted mean of the concurrent rates in each ICU-relative hour. The mimic-code projection uses native rate intervals and the stock timing window. |
| 124 | MIMIC-IV | `epi_rate_max@v2` | EasyICU takes the maximum concurrent rate over positive overlap with its admission-relative hour and applies its rate eligibility rules. The mimic-code comparison uses its stock rate segments and timing window. |
| 214 | MIMIC-IV | `milrinone_rate@v1` | EasyICU uses eligible milrinone settings with dose normalization and active-time averaging in the admission-relative hour. The mimic-code comparison uses the stock milrinone segments and their timing window. |
| 268 | MIMIC-IV | `phn_rate@v2` | EasyICU weight-normalizes eligible phenylephrine inputs and averages concurrent rates over active time. The mimic-code comparison uses its stock phenylephrine intervals and timing window. |
| 269 | MIMIC-IV | `phn_rate_max@v2` | EasyICU weight-normalizes phenylephrine and takes the peak concurrent rate within the admission-relative hour. The mimic-code comparison uses its stock rate intervals and timing window. |

## d4cvt

Lane D source `D4_D4CVT.md`.

| Ledger 4 line | Database | Registered definition | Definition difference |
| --- | --- | --- | --- |
| 117 | MIMIC-IV | `egcs@v1` | EasyICU uses a bounded native extremum for the individual GCS component. The mimic-code first-day SQL takes the component from a carried-forward assessment with a minimum total GCS. |
| 158 | MIMIC-IV | `height@v1` | The EasyICU comparison takes the earliest eligible converted height and applies registered bounds. The mimic-code first-day comparison takes the rounded mean after its own source precedence. |
| 165 | MIMIC-IV | `icp@v1` | EasyICU bounds eligible native ICP before taking the maximum in the ICU window. The mimic-code comparator takes the maximum of strictly positive observations in its pinned window. |
| 210 | MIMIC-IV | `mgcs@v1` | EasyICU uses a bounded native extremum for the individual GCS component. The mimic-code first-day SQL takes the component from a carried-forward assessment with a minimum total GCS. |
| 300 | MIMIC-IV | `rrt@v1` | EasyICU uses timed dialysis chart and non-cancelled procedure evidence. The mimic-code dialysis comparator includes explicit negative dialysis-active observations. |
| 335 | MIMIC-IV | `supp_o2@v1` | EasyICU combines timed ventilation, FiO₂ and oxygen-flow evidence. The mimic-code comparator uses overlap with chart-derived ventilation. |
| 388 | MIMIC-IV | `vent_end@v1` | EasyICU uses raw qualifying markers for ventilation edges. The mimic-code comparator uses the first or last chart-derived edge of an invasive episode. |
| 392 | MIMIC-IV | `vent_start@v1` | EasyICU uses raw qualifying markers for ventilation edges. The mimic-code comparator uses the first or last chart-derived edge of an invasive episode. |
| 393 | MIMIC-IV | `vgcs@v1` | EasyICU uses a bounded native extremum for the individual GCS component. The mimic-code first-day SQL takes the component from a carried-forward assessment with a minimum total GCS. |
| 397 | MIMIC-IV | `weight_admit_strict@v1` | EasyICU selects a single weight by admission source priority and allows converted pounds and chart fallback. The mimic-code first-day comparator averages eligible admission-tagged kg. |

## d4hc

Lane D source `D4_D4HC.md`.

| Ledger 4 line | Database | Registered definition | Definition difference |
| --- | --- | --- | --- |
| 85 | MIMIC-IV | `d_dimer@v1` | EasyICU additionally accepts D-dimer item 50915 and applies its bounds and stay attribution. The mimic-code coagulation comparison uses the pinned item 51196 and its specimen window. |
| 193 | MIMIC-IV | `lymph_abs@v1` | EasyICU accepts the unit-eligible direct count from registered lab and chart sources and bounds it. The mimic-code differential projection can derive an absolute count from the cell percentage and white-cell count. |
| 226 | MIMIC-IV | `neut_abs@v1` | EasyICU accepts the unit-eligible direct count from registered lab and chart sources and bounds it. The mimic-code differential projection can derive an absolute count from the cell percentage and white-cell count. |

## ldb01

Lane D source `D1_LDB01.md`.

| Ledger 4 line | Database | Registered definition | Definition difference |
| --- | --- | --- | --- |
| 19 | MIMIC-IV | `acute_rrt_input@2026-08-19` | EasyICU includes chart support and active RRT procedures. The mimic-code stage-3 criterion uses non-null CRRT mode at the eligible mode clock. |
| 77 | MIMIC-IV | `crrt_mode_input@d20b49a71ebb8cafc6febb0821432778592192d5` | EasyICU reports a logical mode marker from chart item 227290. The mimic-code CRRT pivot also includes settings-only clocks, where mode stays missing. |
| 174 | MIMIC-IV | `kdigo_creat@2012` | EasyICU stages its registered hourly creatinine using its baseline availability policy. The mimic-code stage uses strictly earlier 48-hour and seven-day minima from native lab means and emits zero when no prior baseline is available. |
| 176 | MIMIC-IV | `kdigo_uo@2012` | EasyICU uses valid urine coverage and one stay weight per episode. The mimic-code stage uses native signed outputs, timed weights, fixed-decimal rates and its own six-hour assessability and 12-hour anuria rules. |

## ldb07

Lane D source `D1_LDB07.md`.

| Ledger 4 line | Database | Registered definition | Definition difference |
| --- | --- | --- | --- |
| 457 | eICU | `dbp@v1` | EasyICU adds periodic arterial, aperiodic cuff and arterial-line chart feeds and prefers a usable invasive channel within the ICU hour. The eICU-code comparison prefers invasive pressure within each nursing entry and averages contributors at that entry. |
| 553 | eICU | `map@v1` | EasyICU adds periodic arterial, aperiodic cuff and arterial-line chart feeds and prefers a usable invasive channel within the ICU hour. The eICU-code comparison prefers invasive pressure within each nursing entry and averages contributors at that entry. |
| 656 | eICU | `sbp@v1` | EasyICU adds periodic arterial, aperiodic cuff and arterial-line chart feeds and prefers a usable invasive channel within the ICU hour. The eICU-code comparison prefers invasive pressure within each nursing entry and averages contributors at that entry. |
| 679 | eICU | `temp@v1` | EasyICU adds periodic temperatures and converts Fahrenheit-like values to Celsius. The eICU-code pivot uses nursing Celsius entries and averages by chart and entry minute. |

## ldb12

Lane D source `D1_LDB12.md`.

| Ledger 4 line | Database | Registered definition | Definition difference |
| --- | --- | --- | --- |
| 864 | MIMIC-III | `kdigo_urine_input@2026-08-19` | EasyICU uses ICU-relative minute eligibility and registered items, deduplicates signed terms and bounds the net. The mimic-code projection sums by native timestamp and caps individual output terms before netting. |

## ldclkre

Lane D source `D1_LDCLKRE.md`.

| Ledger 4 line | Database | Registered definition | Definition difference |
| --- | --- | --- | --- |
| 118 | MIMIC-IV | `egfr@v2` | EasyICU uses whole ICU-admission age and registered creatinine channels to compute CKD-EPI 2021 from hourly minima. The comparison uses fractional hospital-admission age, the principal 50912 assay and its specimen-maximum and attribution rules. |
| 389 | MIMIC-IV | `vent_ind@v1` | EasyICU uses positive overlap of invasive procedure windows clipped to ICU eligibility and expands them on the admission-relative hour grid. The mimic-code comparator uses chart episodes on its reference grid with a closed end. |
| 889 | MIMIC-III | `mech_vent@v1` | EasyICU adds invasive MetaVision procedure exposure, coalesces evidence and resets on oxygen-only or extubation markers. The mimic-code comparator builds chart episodes with its own split rule and unmodified bounds. |
| 925 | MIMIC-III | `pafi@v1` | EasyICU pairs hourly PaO₂ minima and FiO₂ medians under its ratio and FiO₂ bounds. The mimic-code ratio uses each arterial gas draw, gives same-panel FiO₂ precedence and permits a chart fallback up to four hours earlier. |

## ldcreare

Lane D source `D1_LDCREARE.md`.

| Ledger 4 line | Database | Registered definition | Definition difference |
| --- | --- | --- | --- |
| 536 | eICU | `kdigo_urine_input@2026-08-19` | EasyICU uses its registered urine cellpaths and deduplicates matching signed I/O events. The eICU-code pivot uses a different urine cellpath list. |

## ldcreattr

Lane D source `D1_LDCREATTR.md`.

| Ledger 4 line | Database | Registered definition | Definition difference |
| --- | --- | --- | --- |
| 712 | eICU | `urine@v1` | EasyICU uses registered signed urine cellpaths and deduplicates matching I/O events. The eICU-code pivot uses a different cellpath selector. EasyICU also excludes negative observations before its default hourly sum. |

## ldd1mva

Lane D source `D1_LDD1MVA.md`.

| Ledger 4 line | Database | Registered definition | Definition difference |
| --- | --- | --- | --- |
| 45 | MIMIC-IV | `bili@v1` | EasyICU includes charted bilirubin. The mimic-code enzyme projection uses positive total-bilirubin laboratory assays and takes the specimen maximum. |
| 151 | MIMIC-IV | `glu@v1` | EasyICU includes blood-gas glucose assays. The mimic-code chemistry projection takes glucose from the chemistry assay and reduces it by specimen maximum. |
| 191 | MIMIC-IV | `los_icu@v1` | EasyICU preserves elapsed-day precision. The mimic-code ICU stay projection rounds length of stay to two decimal places. |
| 296 | MIMIC-IV | `resp@v1` | EasyICU applies its own respiratory-rate bounds and keeps eligible native chart observations. The mimic-code vital pivot averages its selected total and spontaneous channels by timestamp. |
| 341 | MIMIC-IV | `temp@v1` | EasyICU applies its registered temperature conversion and native eligibility. The mimic-code pivot uses source-specific Fahrenheit and Celsius ranges and averages rounded Celsius values by timestamp. |

## ldd1mvscores

Lane D source `D1_LDD1MVSCORES.md`.

| Ledger 4 line | Database | Registered definition | Definition difference |
| --- | --- | --- | --- |
| 153 | MIMIC-IV | `hbco@v1` | EasyICU retains eligible individual co-oximetry assays without paired pO₂. The mimic-code BG pivot requires non-null pO₂ in the same specimen before publishing the analyte. |
| 207 | MIMIC-IV | `methb@v1` | EasyICU retains eligible individual co-oximetry assays without paired pO₂. The mimic-code BG pivot requires non-null pO₂ in the same specimen before publishing the analyte. |

## ldd1mvvenous

Lane D source `D1_LDD1MVVENOUS.md`.

| Ledger 4 line | Database | Registered definition | Definition difference |
| --- | --- | --- | --- |
| 182 | MIMIC-IV | `lact_venous@v1` | EasyICU uses explicit venous markers and accepts eligible native assay observations without paired pO₂. The mimic-code gas pivot requires paired pO₂ and selects a per-specimen maximum. |
| 238 | MIMIC-IV | `o2sat@v1` | EasyICU includes charted and confirmed arterial saturation. The mimic-code comparator uses venous laboratory saturation from the gas panel, a different specimen site. |
| 266 | MIMIC-IV | `ph_venous@v1` | EasyICU uses explicit venous markers and accepts eligible native assay observations without paired pO₂. The mimic-code gas pivot requires paired pO₂ and selects a per-specimen maximum. |

## ldd1mvvent

Lane D source `D1_LDD1MVVENT.md`.

| Ledger 4 line | Database | Registered definition | Definition difference |
| --- | --- | --- | --- |
| 387 | MIMIC-IV | `vent_breath_seq@v1` | EasyICU maps native modes to the breath-sequencing axis and adds the BiPap chart item. The mimic-code pivot returns native mode labels and pools by maximum. |
| 390 | MIMIC-IV | `vent_mode@v1` | EasyICU maps native labels to the breath-control axis and adds the BiPap chart item. The mimic-code pivot returns native mode labels and pools by maximum. |

## ldeicupre2

Lane D source `D1_LDEICUPRE2.md`.

| Ledger 4 line | Database | Registered definition | Definition difference |
| --- | --- | --- | --- |
| 403 | eICU | `adh_rate@v1` | EasyICU requires a convertible positive vasopressin setting, applies a rate ceiling and carries active settings into hourly bins. The eICU-code presence flag accepts the named observation regardless of its rate. |
| 404 | eICU | `adh_rate_max@v1` | EasyICU requires a convertible positive vasopressin setting, applies a rate ceiling and carries active settings into hourly bins. The eICU-code presence flag accepts the named observation regardless of its rate. |
| 570 | eICU | `milrinone_rate@v1` | EasyICU requires a convertible positive infusion setting, applies a rate ceiling and projects carried activity within its episode window. The eICU-code presence flag accepts named observations independent of the dose or usable weight. |
| 571 | eICU | `milrinone_rate_max@v1` | EasyICU requires a convertible positive infusion setting, applies a rate ceiling and projects carried activity within its episode window. The eICU-code presence flag accepts named observations independent of the dose or usable weight. |
| 620 | eICU | `phn_rate@v2` | EasyICU requires a convertible positive infusion setting, applies a rate ceiling and projects carried activity within its episode window. The eICU-code presence flag accepts named observations independent of the dose or usable weight. |
| 621 | eICU | `phn_rate_max@v2` | EasyICU requires a convertible positive infusion setting, applies a rate ceiling and projects carried activity within its episode window. The eICU-code presence flag accepts named observations independent of the dose or usable weight. |

## ldeicuvpfix2

Lane D source `DEF_DIFF_LDEICUVPFIX2.md`.
Related tracked evidence [DEF_DIFF_LDEICUVPFIX2.md](../../DEF_DIFF_LDEICUVPFIX2.md).

| Ledger 4 line | Database | Registered definition | Definition difference |
| --- | --- | --- | --- |
| 471 | eICU | `dobu60@v2` | EasyICU requires an infusion of at least 60 minutes with a positive minute-rate during the qualifying interval. The eICU-code presence bit needs a named observation at its recorded minute. |
| 473 | eICU | `dobu_rate@v2` | EasyICU converts eligible positive infusion settings to standardized rates and applies stop, carry and rate-bound rules. The eICU-code presence bit accepts a named observation independently of its dose. |
| 474 | eICU | `dobu_rate_max@v2` | EasyICU converts eligible positive infusion settings to standardized rates and applies stop, carry and rate-bound rules. The eICU-code presence bit accepts a named observation independently of its dose. |
| 475 | eICU | `dopa60@v1` | EasyICU derives duration from eligible administration episodes or order timing and places it at the episode start. The eICU-code presence bit reports any qualifying drug label at its observation minute. |
| 476 | eICU | `dopa_dur@v1` | EasyICU requires an infusion of at least 60 minutes with a positive minute-rate during the qualifying interval. The eICU-code presence bit needs a named observation at its recorded minute. |
| 477 | eICU | `dopa_rate@v1` | EasyICU converts eligible positive infusion settings to standardized rates and applies stop, carry and rate-bound rules. The eICU-code presence bit accepts a named observation independently of its dose. |
| 478 | eICU | `dopa_rate_max@v1` | EasyICU converts eligible positive infusion settings to standardized rates and applies stop, carry and rate-bound rules. The eICU-code presence bit accepts a named observation independently of its dose. |
| 486 | eICU | `epi60@v2` | EasyICU requires an infusion of at least 60 minutes with a positive minute-rate during the qualifying interval. The eICU-code presence bit needs a named observation at its recorded minute. |
| 487 | eICU | `epi_dur@v1` | EasyICU derives duration from eligible administration episodes or order timing and places it at the episode start. The eICU-code presence bit reports any qualifying drug label at its observation minute. |
| 488 | eICU | `epi_rate@v2` | EasyICU converts eligible positive infusion settings to standardized rates and applies stop, carry and rate-bound rules. The eICU-code presence bit accepts a named observation independently of its dose. |
| 489 | eICU | `epi_rate_max@v2` | EasyICU converts eligible positive infusion settings to standardized rates and applies stop, carry and rate-bound rules. The eICU-code presence bit accepts a named observation independently of its dose. |
| 589 | eICU | `norepi60@v2` | EasyICU requires an infusion of at least 60 minutes with a positive minute-rate during the qualifying interval. The eICU-code presence bit needs a named observation at its recorded minute. |
| 593 | eICU | `norepi_rate@v2` | EasyICU converts eligible positive infusion settings to standardized rates and applies stop, carry and rate-bound rules. The eICU-code presence bit accepts a named observation independently of its dose. |
| 594 | eICU | `norepi_rate_max@v2` | EasyICU converts eligible positive infusion settings to standardized rates and applies stop, carry and rate-bound rules. The eICU-code presence bit accepts a named observation independently of its dose. |

## ldeuattr

Lane D source `D1_LDEUATTR.md`.

| Ledger 4 line | Database | Registered definition | Definition difference |
| --- | --- | --- | --- |
| 443 | eICU | `co@v1` | EasyICU uses periodic monitor measurements at native minutes. The eICU-code pivot uses nursing entries with its own label and category rules and averages measurements by entry. |
| 493 | eICU | `etco2@v1` | EasyICU uses periodic monitor and respiratory chart channels at native minutes. The eICU-code oxygen pivot uses nursing entries. |
| 495 | eICU | `etco2_raw@v1` | EasyICU uses periodic monitor and respiratory chart channels at native minutes. The eICU-code oxygen pivot uses nursing entries. |
| 504 | eICU | `fio2@v1` | EasyICU normalizes laboratory FiO₂ fractions to percent, retains eligible assay events and prioritizes respiratory and nursing channels over lab FiO₂. The eICU-code blood-gas pivot pools lab revisions by minute. |
| 506 | eICU | `fio2_lab@v1` | EasyICU normalizes laboratory FiO₂ fractions to percent and retains eligible assay events. The eICU-code blood-gas pivot rounds and pools lab revisions by minute. |
| 576 | eICU | `motor_response@v1` | EasyICU admits alternate labels and coded motor responses and keeps native observations. The eICU-code nursing pivot uses the numeric Motor selector and a per-minute minimum. |
| 606 | eICU | `pap_dia@v1` | EasyICU uses periodic monitor measurements at native minutes. The eICU-code pivot uses nursing entries with its own label and category rules and averages measurements by entry. |
| 607 | eICU | `pap_mean@v1` | EasyICU uses periodic monitor measurements at native minutes. The eICU-code pivot uses nursing entries with its own label and category rules and averages measurements by entry. |
| 608 | eICU | `pap_sys@v1` | EasyICU uses periodic monitor measurements at native minutes. The eICU-code pivot uses nursing entries with its own label and category rules and averages measurements by entry. |
| 609 | eICU | `pawp@v1` | EasyICU uses periodic monitor measurements at native minutes. The eICU-code pivot uses nursing entries with its own label and category rules and averages measurements by entry. |
| 705 | eICU | `urine24@v1` | EasyICU constructs signed hourly collection intervals and requires complete coverage for the 24-hour total. The eICU-code first-day output uses a sum of signed increments. |
| 726 | eICU | `warfarin@v1` | EasyICU uses its medication selector, status and start-time rules and requires a positive dose. The eICU-code medication pivot uses its own name and HICL selectors and order eligibility. |

## ldeuattr2

Lane D source `D1_LDEUATTR2.md`.

| Ledger 4 line | Database | Registered definition | Definition difference |
| --- | --- | --- | --- |
| 415 | eICU | `anion_gap@v2` | EasyICU computes anion gap from eligible complete chemistry panels. The eICU-code pivot selects the measured anion gap. |
| 422 | eICU | `be@v1` | EasyICU uses arterial specimens and retains individual excess and sign-reversed deficit values. The eICU-code pivot pools them. |
| 423 | eICU | `bicar@v1` | EasyICU retains individual bicarbonate values and also admits HCO₃. The eICU-code lab pivot pools revisions. |
| 424 | eICU | `bicarb@v1` | EasyICU retains individual bicarbonate values and also admits HCO₃. The eICU-code lab pivot pools revisions. |
| 482 | eICU | `egcs@v1` | EasyICU admits alternate numeric labels and coded eye responses. The eICU-code nursing pivot uses a narrower selector with minute minima. |
| 524 | eICU | `icp@v1` | EasyICU adds the periodic ICP channel. The eICU-code pivot uses nursing ICP. |
| 566 | eICU | `mgcs@v1` | EasyICU admits alternate numeric labels and coded motor responses. The eICU-code nursing pivot uses a narrower selector with minute minima. |
| 595 | eICU | `o2_flow@v1` | EasyICU adds respiratory and lab oxygen-flow channels, parses nurse values separately and caps the mixed field at 15 L/min. The eICU-code pivot averages nursing entries. |
| 611 | eICU | `peep@v1` | EasyICU retains individual lab PEEP values and adds respiratory-chart PEEP and PEEP/CPAP. The eICU-code pivot pools lab values. |
| 725 | eICU | `vgcs@v1` | EasyICU admits alternate numeric labels and coded verbal responses. The eICU-code nursing pivot uses a narrower selector with minute minima. |

## ldgas

Lane D source `D1_LDGAS.md`.

| Ledger 4 line | Database | Registered definition | Definition difference |
| --- | --- | --- | --- |
| 263 | MIMIC-IV | `ph_mixed_venous@v1` | EasyICU accepts eligible mixed-venous pH without paired pO₂ and applies its specimen consensus and admission-aware assignment. The mimic-code gas pivot requires paired pO₂ and may select a concurrent panel before filtering for MIX. |
| 280 | MIMIC-IV | `po2_mixed_venous@v1` | EasyICU selects observations with a valid MIX specimen and registered mm Hg bounds. The mimic-code gas pivot chooses the panel before selecting MIX and can retain a different specimen at a shared time. |
| 677 | eICU | `svo2@v1` | EasyICU uses the registered mixed venous saturation nursing labels and retains individual native observations. The eICU-code pivot restricts the nursing category and label/name pairs, parses and bounds the value, and averages by entry. |

## ldgcsre

Lane D source `D1_LDGCSRE.md`.

| Ledger 4 line | Database | Registered definition | Definition difference |
| --- | --- | --- | --- |
| 511 | eICU | `gcs@v1` | EasyICU uses the registered total, falls back to a sum of components carried forward up to six hours, and applies missing-component defaults and RASS-based airway windows. The eICU-code pivot uses the charted numeric total. |

## ldhep

Lane D source `D1_LDHEP.md`.

| Ledger 4 line | Database | Registered definition | Definition difference |
| --- | --- | --- | --- |
| 519 | eICU | `heparin@v1` | EasyICU requires a finite positive infusion rate or an eligible IV order with a positive dose and applies its own selector and cancellation rules. The eICU-code pivots mark named infusion observations or medication orders with a non-null dosage. |

## ldkdigochain

Lane D source `D1_LDKDIGOCHAIN.md`.

| Ledger 4 line | Database | Registered definition | Definition difference |
| --- | --- | --- | --- |
| 173 | MIMIC-IV | `kdigo_aki@reference_and_source_native_v2` | EasyICU combines its component stages on its own hourly scaffold using broader acute RRT evidence. The mimic-code composite uses its native creatinine and urine stages, the stock anuria rule and CRRT criteria, and its reference hour spine and zero rule. |

## ldmiiibgattr

Lane D source `D1_LDMIIIBGATTR.md`.

| Ledger 4 line | Database | Registered definition | Definition difference |
| --- | --- | --- | --- |
| 835 | MIMIC-III | `fio2_set@v1` | EasyICU limits the isolated item-190 set-point route to an approved CareVue-only view and converts fractions to percent, including 1.0. The mimic-code comparator projects the item across the comparison database. |
| 940 | MIMIC-III | `ph_raw@v1` | EasyICU retains individual eligible pH assays and uses registered chart channels on ICU-relative minutes. The mimic-code gas pivot can infer arterial status and publishes values on the panel draw clock. |

## ldmiiifd2

Lane D source `D1_LDMIIIFD2.md`.

| Ledger 4 line | Database | Registered definition | Definition difference |
| --- | --- | --- | --- |
| 859 | MIMIC-III | `k@v1` | EasyICU uses the primary chemistry assay without the whole-blood channel, applies registered bounds and checks ICU-relative minute eligibility after assigning the event to one stay. The mimic-code first-day SQL pools chemistry and whole-blood assays over the native timestamp window. |

## ldmiiikdigoattr

Lane D source `D1_LDMIIIKDIGOATTR.md`.

| Ledger 4 line | Database | Registered definition | Definition difference |
| --- | --- | --- | --- |
| 860 | MIMIC-III | `kdigo_aki@reference_and_source_native_v2` | EasyICU combines its creatinine and urine stages with eligible active RRT. The MIMIC-III mimic-code stage combines creatinine and urine on their event grid without an RRT term. |
| 861 | MIMIC-III | `kdigo_creat@2012` | EasyICU uses registered lab and chart creatinine, its episode scope and its baseline availability rules. The mimic-code stage uses lab item 50912, strictly earlier 48-hour and seven-day baselines, and an inclusive −6 to 162 hour input window. |
| 863 | MIMIC-III | `kdigo_uo@2012` | EasyICU stages urine using valid collection coverage and a fixed stay weight. The mimic-code stage uses observed 5/11/23-hour ranges, adds one hour to the observed span, joins timed weights and applies a distinct anuria rule. |

## ldmiiinr1

Lane D source `D1_LDMIIINR1.md`.

| Ledger 4 line | Database | Registered definition | Definition difference |
| --- | --- | --- | --- |
| 747 | MIMIC-III | `anion_gap@v2` | EasyICU computes the gap from a matched chemistry panel within the hospital admission and assigns it to a stay. The mimic-code first-day SQL selects a measured gap. |
| 759 | MIMIC-III | `bnd@v1` | EasyICU admits zero band counts and allocates the assay to one ICU stay. The mimic-code SQL requires a positive result and applies its timestamp window independently to each stay. |
| 845 | MIMIC-III | `hct_raw@v1` | EasyICU restricts hematocrit to hematology and applies registered bounds and minute-based stay assignment. The mimic-code SQL also admits whole-blood hematocrit and filters native timestamps. |
| 905 | MIMIC-III | `na_raw@v1` | EasyICU uses the primary chemistry assay without the whole-blood channel, applies registered bounds and checks ICU-relative minute eligibility after assigning the event to one stay. The mimic-code first-day SQL pools chemistry and whole-blood assays over the native timestamp window. |

## ldmiiinr2

Lane D source `D1_LDMIIINR2.md`.

| Ledger 4 line | Database | Registered definition | Definition difference |
| --- | --- | --- | --- |
| 842 | MIMIC-III | `hbco@v1` | EasyICU admits zero co-oximetry values within the registered bounds. The mimic-code first-day blood-gas projection requires a positive value. |
| 891 | MIMIC-III | `methb@v1` | EasyICU admits zero co-oximetry values within the registered bounds. The mimic-code first-day blood-gas projection requires a positive value. |
| 1044 | MIMIC-III | `vgcs@v1` | EasyICU keeps the charted verbal component and represents airway status separately. The mimic-code GCS first-day SQL encodes ET or tracheostomy text in the verbal scoring rule. |

## ldmiiinr3

Lane D source `D1_LDMIIINR3.md`.

| Ledger 4 line | Database | Registered definition | Definition difference |
| --- | --- | --- | --- |
| 739 | MIMIC-III | `age@v1` | EasyICU uses completed calendar years, caps age at 90 and keeps stays without chart events. The mimic-code projection divides elapsed time by a 365.242-day year and filters on chart-event presence. |

## ldmiiiq2

Lane D source `D1_LDMIIIQ2.md`.

| Ledger 4 line | Database | Registered definition | Definition difference |
| --- | --- | --- | --- |
| 881 | MIMIC-III | `map@v1` | EasyICU uses registered chart items and bounds and gives usable invasive MAP priority within an ICU hour. The mimic-code first-day SQL takes extrema over its pooled item set on native timestamps. |

## ldmiiiventattr

Lane D source `final.md`.

| Ledger 4 line | Database | Registered definition | Definition difference |
| --- | --- | --- | --- |
| 1039 | MIMIC-III | `vent_end@v1` | EasyICU uses documented stop and qualifying start evidence, respectively, and coalesces chart and procedure markers. The mimic-code comparator derives both edges from positive chart-based invasive episodes. |
| 1043 | MIMIC-III | `vent_start@v1` | EasyICU uses documented stop and qualifying start evidence, respectively, and coalesces chart and procedure markers. The mimic-code comparator derives both edges from positive chart-based invasive episodes. |

## ldmiiivsattr

Lane D source `D1_LDMIIIVSATTR.md`.
Related tracked evidence [DEF_DIFF_LDMIIIUOFIX.md](../../DEF_DIFF_LDMIIIUOFIX.md).

| Ledger 4 line | Database | Registered definition | Definition difference |
| --- | --- | --- | --- |
| 1000 | MIMIC-III | `temp_raw@v1` | EasyICU admits additional charted temperature items, uses unit labels before Fahrenheit conversion and retains the raw range. The mimic-code first-day SQL applies its own numeric eligibility thresholds. |
| 1023 | MIMIC-III | `urine24@v1` | EasyICU requires 24 covered hours for publication at output hour 24. The mimic-code first-day comparator sums eligible native urine events inside its ICU admission window. |
| 1025 | MIMIC-III | `urine24_covered_h@v1` | EasyICU counts valid hours on the end-labelled 24-cell collection grid, including zero coverage. The mimic-code KDIGO comparator uses event-anchored elapsed spans. |
| 1028 | MIMIC-III | `urine24_observed_ml@v1` | EasyICU reports observed signed volume only when the 24-cell trailing collection window has positive valid coverage. The mimic-code comparator uses its native first-day urine sum. |

## ldmiiivsre

Lane D source `D1_LDMIIIVSRE.md`.
Related tracked evidence [DEF_DIFF_LDMIIIUOFIX.md](../../DEF_DIFF_LDMIIIUOFIX.md), [DEF_DIFF_LDWTFIX.md](../../DEF_DIFF_LDWTFIX.md).

| Ledger 4 line | Database | Registered definition | Definition difference |
| --- | --- | --- | --- |
| 786 | MIMIC-III | `dbp_invasive@v1` | EasyICU includes additional MetaVision arterial chart channels and applies the registered bounds before publication. The mimic-code first-day pressure selector uses a different item set and a native timestamp window. |
| 847 | MIMIC-III | `height@v1` | EasyICU takes the median of eligible stay measurements, applies a 10–230 cm bound and keeps directly charted centimetres. The mimic-code heightweight SQL takes the first ranked height under age-specific rules and includes calculated inches. |
| 974 | MIMIC-III | `sbp_invasive@v1` | EasyICU includes additional MetaVision arterial chart channels and applies the registered bounds before publication. The mimic-code first-day pressure selector uses a different item set and a native timestamp window. |
| 1013 | MIMIC-III | `uo_12h@v1` | EasyICU integrates signed collection intervals and uses actual coverage and static stay weight, publishing the rate at half-window coverage. The mimic-code KDIGO rate uses event-anchored whole gaps and timed weights. |
| 1014 | MIMIC-III | `uo_12h_covered_h@v1` | EasyICU sums valid overlapping collection time and can emit coverage without a usable weight. The mimic-code KDIGO field uses an event-anchored elapsed-span rule. |
| 1016 | MIMIC-III | `uo_24h@v1` | EasyICU integrates signed collection intervals and uses actual coverage and static stay weight, publishing the rate at half-window coverage. The mimic-code KDIGO rate uses event-anchored whole gaps and timed weights. |
| 1017 | MIMIC-III | `uo_24h_covered_h@v1` | EasyICU sums valid overlapping collection time and can emit coverage without a usable weight. The mimic-code KDIGO field uses an event-anchored elapsed-span rule. |
| 1019 | MIMIC-III | `uo_6h@v1` | EasyICU integrates signed collection intervals and uses actual coverage and static stay weight, publishing the rate at half-window coverage. The mimic-code KDIGO rate uses event-anchored whole gaps and timed weights. |
| 1020 | MIMIC-III | `uo_6h_covered_h@v1` | EasyICU sums valid overlapping collection time and can emit coverage without a usable weight. The mimic-code KDIGO field uses an event-anchored elapsed-span rule. |
| 1047 | MIMIC-III | `weight@v1` | EasyICU ranks admission weight, including converted pounds, ahead of daily or other chart sources and takes a bounded stay median. The mimic-code duration projection uses its first ranked interval and can include neonatal or echo weights. |

## ldnbre2

Lane D source `D1_LDNBRE2.md`.
Related tracked evidence [DEF_DIFF_NATBND.md](../../DEF_DIFF_NATBND.md), [DEF_DIFF_LDWTFIX.md](../../DEF_DIFF_LDWTFIX.md).

| Ledger 4 line | Database | Registered definition | Definition difference |
| --- | --- | --- | --- |
| 40 | MIMIC-IV | `be@v1` | EasyICU keeps eligible arterial base-excess assays without requiring paired pO₂ and can retain simultaneous observations. The mimic-code pivot applies a specimen maximum and selects a concurrent panel with eligible pO₂. |
| 55 | MIMIC-IV | `cai@v1` | EasyICU keeps individual eligible ionized calcium assays without requiring paired pO₂. The mimic-code gas pivot takes a specimen maximum and selects one eligible panel per subject and time. |
| 141 | MIMIC-IV | `fio2@v1` | EasyICU publishes independent chart and lab FiO₂ observations after percent normalization and bounds. The mimic-code gas pivot takes a specimen maximum on a shared panel clock and requires paired pO₂. |
| 175 | MIMIC-IV | `kdigo_creatinine_input@2026-08-20` | EasyICU retains native lab multiplicity and adds eligible creatinine lab items and chart fallback outside six hours of a usable lab, with a 0–25 mg/dL bound and rolling stay assignment. The mimic-code projection averages same-time main-assay values under its own ceiling and subject-linked window. |
| 305 | MIMIC-IV | `sao2@v1` | EasyICU requires confirmed arterial evidence, supports chart fallback outside six hours of an eligible lab and applies 50–100% bounds. The mimic-code pivot requires paired pO₂ and publishes the specimen maximum at the panel clock. |
| 596 | eICU | `o2sat@v1` | EasyICU takes periodic oxygen saturation and eligible arterial lab saturation within its episode window, with a 50–100% bound. The eICU-code vital pivot uses nursing chart saturation and pools entries. |
| 728 | eICU | `weight@v1` | EasyICU keeps the eligible original admission weight, then converts chart fallback pounds to kg, bounds them before ranking and takes a stay median. The eICU-code weight rule can swap admission and discharge weights and uses a different source tag. |
| 862 | MIMIC-III | `kdigo_creatinine_input@2026-08-20` | EasyICU assigns labs to one stay, uses native minute offsets and a 0–25 mg/dL bound, with chart fallback outside six hours of a usable lab. The mimic-code projection uses lab item 50912 and its subject-joined native timestamp window. |

## ldnbregate

Lane D source `D1_LDNBREGATE.md`.
Related tracked evidence [DEF_DIFF_NATBND.md](../../DEF_DIFF_NATBND.md).

| Ledger 4 line | Database | Registered definition | Definition difference |
| --- | --- | --- | --- |
| 47 | MIMIC-IV | `bmi@v2` | EasyICU computes BMI from bounded stay medians after converting height and ranking admission kg, admission lb and daily kg. The mimic-code comparison uses its first-day height and admission weight reductions. |
| 181 | MIMIC-IV | `lact@v1` | EasyICU accepts an eligible lactate assay without paired pO₂, retains observations at their own clocks and assigns them to a stay. The mimic-code blood-gas pivot requires eligible pO₂ and can choose one concurrent panel per subject and time. |
| 196 | MIMIC-IV | `map@v1` | EasyICU prioritizes usable invasive readings within each ICU hour and applies its bounds to the chosen feed. The mimic-code vital pivot pools eligible invasive and cuff readings by native timestamp. |
| 258 | MIMIC-IV | `peep_total@v1` | EasyICU selects chart item 224700 for total PEEP at the native stay clock. The mimic-code settings pivot pools set and total PEEP, uses a text gate and takes a per-subject chart-time maximum. |
| 307 | MIMIC-IV | `sbp@v1` | EasyICU prioritizes usable invasive readings within each ICU hour and applies its bounds to the chosen feed. The mimic-code vital pivot pools eligible invasive and cuff readings by native timestamp. |
| 348 | MIMIC-IV | `tidal_vol_spont@v1` | EasyICU selects spontaneous-volume items 224686 and 224421 in mL and bounds them. The mimic-code settings pivot applies different channel eligibility and takes a maximum per subject and chart time. |
| 752 | MIMIC-III | `be@v1` | EasyICU requires recorded arterial evidence, can admit an eligible assay without paired pO₂, and uses its chart channels with a six-hour lab priority rule. The mimic-code panel can infer arterial status, conditions the arterial pivot on eligible pO₂ and timestamps values at the gas draw. |
| 771 | MIMIC-III | `cl@v1` | EasyICU uses the registered chloride assay and bounds, assigning the sample to one ICU stay before the elapsed-minute window. The mimic-code first-day lab SQL uses its own assay list and applies the native timestamp window to each joined stay. |
| 785 | MIMIC-III | `dbp@v1` | EasyICU prioritizes a usable arterial channel over cuff pressure within the ICU hour and crops on elapsed minutes. The mimic-code first-day SQL pools its chart items and applies the window at the native timestamp. |
| 832 | MIMIC-III | `fio2@v1` | EasyICU emits chart FiO₂ at its measurement time, adds registered chart items and converts fractions to percent. The mimic-code arterial pivot can attach the latest chart FiO₂ from up to four hours before a gas draw. |
| 833 | MIMIC-III | `fio2_chart@v1` | EasyICU emits chart FiO₂ at its measurement time, adds registered chart items and converts fractions to percent. The mimic-code arterial pivot can attach the latest chart FiO₂ from up to four hours before a gas draw. |
| 840 | MIMIC-III | `glu@v1` | EasyICU uses registered laboratory glucose channels, stay allocation and minute-based eligibility. The mimic-code first-day vital projection uses chart glucose. |
| 843 | MIMIC-III | `hct@v1` | EasyICU restricts hematocrit to hematology and applies registered bounds and minute-based stay assignment. The mimic-code SQL also admits whole-blood hematocrit and filters native timestamps. |
| 903 | MIMIC-III | `na@v1` | EasyICU uses the primary chemistry assay without the whole-blood channel, applies registered bounds and checks ICU-relative minute eligibility after assigning the event to one stay. The mimic-code first-day SQL pools chemistry and whole-blood assays over the native timestamp window. |
| 917 | MIMIC-III | `o2_flow@v1` | EasyICU uses registered chart streams for the respiratory setting on its observation clock. The mimic-code blood-gas projection associates the compared field with laboratory panel draws. |
| 918 | MIMIC-III | `o2sat@v1` | EasyICU admits registered oxygen saturation chart channels and eligible arterial lab saturation, with lab priority. The mimic-code arterial gas comparison is on the gas draw clock. |
| 931 | MIMIC-III | `pco2@v1` | EasyICU requires recorded arterial evidence, can admit an eligible assay without paired pO₂, and uses its chart channels with a six-hour lab priority rule. The mimic-code panel can infer arterial status, conditions the arterial pivot on eligible pO₂ and timestamps values at the gas draw. |
| 932 | MIMIC-III | `peep@v1` | EasyICU uses the best usable registered ventilator channel within an ICU hour and applies its unit and bound rules. The mimic-code comparison uses the settings pivot and its chart items. |
| 936 | MIMIC-III | `ph@v1` | EasyICU requires recorded arterial evidence, can admit an eligible assay without paired pO₂, and uses its chart channels with a six-hour lab priority rule. The mimic-code panel can infer arterial status, conditions the arterial pivot on eligible pO₂ and timestamps values at the gas draw. |
| 951 | MIMIC-III | `po2@v1` | EasyICU requires recorded arterial evidence, can admit an eligible assay without paired pO₂, and uses its chart channels with a six-hour lab priority rule. The mimic-code panel can infer arterial status, conditions the arterial pivot on eligible pO₂ and timestamps values at the gas draw. |
| 952 | MIMIC-III | `potassium@v1` | EasyICU requires recorded arterial evidence, can admit an eligible assay without paired pO₂, and uses its chart channels with a six-hour lab priority rule. The mimic-code panel can infer arterial status, conditions the arterial pivot on eligible pO₂ and timestamps values at the gas draw. |
| 966 | MIMIC-III | `resp@v1` | EasyICU uses the primary chemistry assay without the whole-blood channel, applies registered bounds and checks ICU-relative minute eligibility after assigning the event to one stay. The mimic-code first-day SQL pools chemistry and whole-blood assays over the native timestamp window. |
| 972 | MIMIC-III | `sao2@v1` | EasyICU prioritizes a usable arterial channel over cuff pressure within the ICU hour and crops on elapsed minutes. The mimic-code first-day SQL pools its chart items and applies the window at the native timestamp. |
| 973 | MIMIC-III | `sbp@v1` | EasyICU requires recorded arterial evidence, can admit an eligible assay without paired pO₂, and uses its chart channels with a six-hour lab priority rule. The mimic-code panel can infer arterial status, conditions the arterial pivot on eligible pO₂ and timestamps values at the gas draw. |
| 997 | MIMIC-III | `tco2@v1` | EasyICU requires recorded arterial evidence, can admit an eligible assay without paired pO₂, and uses its chart channels with a six-hour lab priority rule. The mimic-code panel can infer arterial status, conditions the arterial pivot on eligible pO₂ and timestamps values at the gas draw. |
| 998 | MIMIC-III | `temp@v1` | EasyICU uses the best usable registered ventilator channel within an ICU hour and applies its unit and bound rules. The mimic-code comparison uses the settings pivot and its chart items. |
| 1004 | MIMIC-III | `tidal_vol@v1` | EasyICU uses registered chart streams for the respiratory setting on its observation clock. The mimic-code blood-gas projection associates the compared field with laboratory panel draws. |
| 1042 | MIMIC-III | `vent_rate@v1` | EasyICU admits extra respiratory-rate chart channels and applies the registered bounds and elapsed-minute window. The mimic-code vital SQL selects its own chart items within the native-time window. |

## ldnorepire

Lane D source `D1_LDNOREPIRE.md`.
Related tracked evidence [DEF_DIFF_LDNOREPIFIX.md](../../DEF_DIFF_LDNOREPIFIX.md).

| Ledger 4 line | Database | Registered definition | Definition difference |
| --- | --- | --- | --- |
| 232 | MIMIC-IV | `norepi_equiv@v2` | EasyICU sums potency-weighted active-time hourly component rates, uses dopamine divided by 150 and retains precision. The mimic-code comparison takes an hourly maximum of segments quantized to four decimals with dopamine divided by 100. |

## ldphmax

Lane D source `D4_PHMAX.md`.

| Ledger 4 line | Database | Registered definition | Definition difference |
| --- | --- | --- | --- |
| 260 | MIMIC-IV | `ph@v1` | EasyICU takes a bounded pH maximum from eligible arterial assays and chart fallback with admission-aware stay assignment. The mimic-code first-day gas comparator uses the specimen maximum, paired pO₂ and a subject-only join. |

## lduopart

Lane D source `D1_UOPART.md`.

| Ledger 4 line | Database | Registered definition | Definition difference |
| --- | --- | --- | --- |
| 592 | eICU | `norepi_order_dur@v1` | EasyICU computes positive stop-minus-start hours from order offsets and retains literal zero offsets. The eICU-code medication projection requires a non-null dose and maps zero start or stop offsets to missing. |

## lduore

Lane D source `D1_LDUORE.md`.
Related tracked evidence [DEF_DIFF_LDUOFIX3.md](../../DEF_DIFF_LDUOFIX3.md).

| Ledger 4 line | Database | Registered definition | Definition difference |
| --- | --- | --- | --- |
| 359 | MIMIC-IV | `uo_12h_covered_h@v1` | EasyICU sums valid overlap on the admission-relative hourly grid and breaks coverage after gaps over 12 hours. The mimic-code KDIGO coverage sums whole event gaps, including time before the trailing-window edge. |
| 360 | MIMIC-IV | `uo_12h_partial_window@v1` | EasyICU flags partial windows by valid collection overlap in a trailing elapsed-hour window. The mimic-code KDIGO flag compares native event-anchored whole-gap time with the nominal duration. |
| 362 | MIMIC-IV | `uo_24h_covered_h@v1` | EasyICU sums valid overlap on the admission-relative hourly grid and breaks coverage after gaps over 12 hours. The mimic-code KDIGO coverage sums whole event gaps, including time before the trailing-window edge. |
| 363 | MIMIC-IV | `uo_24h_partial_window@v1` | EasyICU flags partial windows by valid collection overlap in a trailing elapsed-hour window. The mimic-code KDIGO flag compares native event-anchored whole-gap time with the nominal duration. |
| 365 | MIMIC-IV | `uo_6h_covered_h@v1` | EasyICU sums valid overlap on the admission-relative hourly grid and breaks coverage after gaps over 12 hours. The mimic-code KDIGO coverage sums whole event gaps, including time before the trailing-window edge. |
| 368 | MIMIC-IV | `urine24@v1` | EasyICU publishes its measured volume at hour 24 only when all 24 collection hours are covered. The mimic-code first-day total sums native events over the inclusive admission-to-24-hour window. |
| 370 | MIMIC-IV | `urine24_covered_h@v1` | EasyICU counts valid covered hours across the trailing end-labelled collection grid. The mimic-code KDIGO field sums preceding event gaps on the urine chart clock. |
| 371 | MIMIC-IV | `urine24_est@v1` | EasyICU extrapolates volume to 24 hours when 18 to fewer than 24 hours are covered. The mimic-code SOFA projection selects the maximum eligible 22- to 30-hour urine candidate on its own hour grid. |
| 373 | MIMIC-IV | `urine24_observed_ml@v1` | EasyICU reports observed volume at any positive coverage over the trailing 24 collection cells. The mimic-code field reports the event-anchored sum on the urine chart clock. |

## lduore2

Lane D source `D1_LDUORE2.md`.
Related tracked evidence [DEF_DIFF_LDUOFIX3.md](../../DEF_DIFF_LDUOFIX3.md), [DEF_DIFF_LDWTFIX.md](../../DEF_DIFF_LDWTFIX.md).

| Ledger 4 line | Database | Registered definition | Definition difference |
| --- | --- | --- | --- |
| 358 | MIMIC-IV | `uo_12h@v1` | EasyICU apportions signed hourly urine to valid collection overlap, breaks coverage after a gap over 12 hours, and divides by actual coverage and a static stay weight. The mimic-code KDIGO rate uses event-anchored whole gaps, timed weights and fixed-decimal publication. |
| 361 | MIMIC-IV | `uo_24h@v1` | EasyICU apportions signed hourly urine to valid collection overlap, breaks coverage after a gap over 12 hours, and divides by actual coverage and a static stay weight. The mimic-code KDIGO rate uses event-anchored whole gaps, timed weights and fixed-decimal publication. |
| 364 | MIMIC-IV | `uo_6h@v1` | EasyICU apportions signed hourly urine to valid collection overlap, breaks coverage after a gap over 12 hours, and divides by actual coverage and a static stay weight. The mimic-code KDIGO rate uses event-anchored whole gaps, timed weights and fixed-decimal publication. |

## ldv1b

Lane D source `final.md`.

| Ledger 4 line | Database | Registered definition | Definition difference |
| --- | --- | --- | --- |
| 458 | eICU | `dbp_invasive@v1` | EasyICU adds periodic systemic pressure and arterial-line chart labels and preserves native observations. The eICU-code pivot uses a nursing-category allowlist and averages eligible readings by chart and entry minute. |
| 459 | eICU | `dbp_nibp@v1` | EasyICU adds aperiodic cuff measurements to the nursing chart channel and preserves native observations. The eICU-code pivot averages eligible nursing values by chart and entry minute. |
| 523 | eICU | `hr@v1` | EasyICU adds periodic monitor observations and applies channel priority based on usable values in the ICU hour. The eICU-code pivot keeps eligible nursing entries and averages by chart and entry minute. |
| 554 | eICU | `map_invasive@v1` | EasyICU adds periodic systemic pressure and arterial-line chart labels and preserves native observations. The eICU-code pivot uses a nursing-category allowlist and averages eligible readings by chart and entry minute. |
| 555 | eICU | `map_nibp@v1` | EasyICU adds aperiodic cuff measurements to the nursing chart channel and preserves native observations. The eICU-code pivot averages eligible nursing values by chart and entry minute. |
| 647 | eICU | `resp@v1` | EasyICU adds periodic monitor observations and applies channel priority based on usable values in the ICU hour. The eICU-code pivot keeps eligible nursing entries and averages by chart and entry minute. |
| 657 | eICU | `sbp_invasive@v1` | EasyICU adds periodic systemic pressure and arterial-line chart labels and preserves native observations. The eICU-code pivot uses a nursing-category allowlist and averages eligible readings by chart and entry minute. |
| 658 | eICU | `sbp_nibp@v1` | EasyICU adds aperiodic cuff measurements to the nursing chart channel and preserves native observations. The eICU-code pivot averages eligible nursing values by chart and entry minute. |
| 675 | eICU | `spo2@v1` | EasyICU adds periodic monitor observations and applies channel priority based on usable values in the ICU hour. The eICU-code pivot keeps eligible nursing entries and averages by chart and entry minute. |
| 681 | eICU | `temp_raw@v1` | EasyICU adds periodic temperatures and converts Fahrenheit-like values to Celsius. The eICU-code pivot uses nursing Celsius entries and averages by chart and entry minute. |

## ldvasoattr

Lane D source `D1_LDVASOATTR.md`.

| Ledger 4 line | Database | Registered definition | Definition difference |
| --- | --- | --- | --- |
| 100 | MIMIC-IV | `dobu60@v2` | EasyICU requires an eligible infusion interval lasting at least 60 minutes, bridges gaps up to five minutes, and takes the maximum eligible rate within the admission-relative hour. The mimic-code SOFA rate uses rates active at the stock hour endpoint. |
| 104 | MIMIC-IV | `dopa60@v1` | EasyICU requires an eligible infusion interval lasting at least 60 minutes, bridges gaps up to five minutes, and takes the maximum eligible rate within the admission-relative hour. The mimic-code SOFA rate uses rates active at the stock hour endpoint. |
| 121 | MIMIC-IV | `epi60@v2` | EasyICU requires an eligible infusion interval lasting at least 60 minutes, bridges gaps up to five minutes, and takes the maximum eligible rate within the admission-relative hour. The mimic-code SOFA rate uses rates active at the stock hour endpoint. |
| 230 | MIMIC-IV | `norepi60@v2` | EasyICU requires an eligible infusion interval lasting at least 60 minutes, bridges gaps up to five minutes, and takes the maximum eligible rate within the admission-relative hour. The mimic-code SOFA rate uses rates active at the stock hour endpoint. |
| 233 | MIMIC-IV | `norepi_rate@v2` | EasyICU averages summed concurrent norepinephrine rates over active time in the admission-relative hour after unit and order normalization. The mimic-code SOFA comparator uses the maximum rate active at the stock hour endpoint. |
| 234 | MIMIC-IV | `norepi_rate_max@v2` | EasyICU takes the concurrent norepinephrine peak over positive overlap with the admission-relative hour after unit and order normalization. The mimic-code SOFA comparator uses the maximum rate active at the stock hour endpoint. |

## ldventattr2

Lane D source `final.md`.

| Ledger 4 line | Database | Registered definition | Definition difference |
| --- | --- | --- | --- |
| 204 | MIMIC-IV | `mech_vent@v1` | EasyICU's default uses active invasive procedure intervals. The mimic-code chart comparator uses status episodes, splitting at changes or gaps of at least 14 hours and carrying the end to the next timely chart. |
| 257 | MIMIC-IV | `peep_set@v1` | EasyICU selects chart item 220339 for set PEEP at the native stay clock. The mimic-code settings pivot pools PEEP fields and reduces by subject and chart time. |
| 297 | MIMIC-IV | `resp_spont@v1` | EasyICU selects spontaneous-rate items 224689 and 224422 with registered units and bounds. The mimic-code settings pivot applies different channel eligibility and a maximum per subject and chart time. |

## ldweakdd

Lane D source `D1_LDWEAKDD.md`.

| Ledger 4 line | Database | Registered definition | Definition difference |
| --- | --- | --- | --- |
| 24 | MIMIC-IV | `age@v1` | EasyICU uses whole years at ICU admission and preserves the anchor-age top code. The mimic-code projection computes fractional age at hospital admission. |

## ldwgt

Lane D source `D1_LDWGT.md`.

| Ledger 4 line | Database | Registered definition | Definition difference |
| --- | --- | --- | --- |
| 398 | MIMIC-IV | `weight_admit_strict_source@v1` | EasyICU labels the selected reading by its specific ranked admission or daily chart channel, including pounds. The mimic-code weight-duration projection uses admission and generic charted kg labels and its earliest interval ordering. |
| 399 | MIMIC-IV | `weight_admit_strict_time_h@v1` | EasyICU reports the selected weight event's time from ICU admission. The mimic-code weight-duration comparator uses the selected interval start, which can be moved by admission anchoring or gap backfill. |
| 730 | eICU | `weight_admit_strict_source@v1` | EasyICU selects the original admission weight or a ranked intake/output weight by cell label, preferring the last pre-ICU fallback. The eICU-code comparison can swap admission and discharge weights and selects the earliest eligible patient or grouped intake/output offset with its own kg priority. |
| 731 | eICU | `weight_admit_strict_time_h@v1` | EasyICU assigns ICU hour zero to a static admission weight and reports the actual offset for a selected intake/output event. The eICU-code comparison uses the hospital-admission offset for patient weight and chooses the earliest eligible offset for its intake/output arm. |

## natbnd

Lane D source `d4-closure.tsv`.
Related tracked evidence [DEF_DIFF_NATBND.md](../../DEF_DIFF_NATBND.md).

| Ledger 4 line | Database | Registered definition | Definition difference |
| --- | --- | --- | --- |
| 86 | MIMIC-IV | `dbp@v1` | EasyICU prioritizes usable invasive readings within each ICU hour and applies its bounds to the chosen feed. The mimic-code vital pivot pools eligible invasive and cuff readings by native timestamp. |
| 142 | MIMIC-IV | `fio2_chart@v1` | EasyICU publishes chart FiO₂ on its own clock and converts fractions to percent before bounds. The mimic-code comparator anchors the prior chart projection to the gas draw. |
| 160 | MIMIC-IV | `hgb@v1` | EasyICU includes eligible chart hemoglobin and applies lab priority and stay assignment. The mimic-code CBC reference uses laboratory specimens under its first-day window. |

## rvldb02fix2

Lane D source `REVIEW_rvldb02fix2.md`.

| Ledger 4 line | Database | Registered definition | Definition difference |
| --- | --- | --- | --- |
| 98 | MIMIC-IV | `diastolic_shock_index@v1` | EasyICU applies registered operand bounds and prefers invasive pressure within the ICU hour before pairing observations at coincident timestamps. The mimic-code comparison takes ratios of the corresponding native timestamp means from its pooled vital-sign channels. |
| 217 | MIMIC-IV | `modified_shock_index@v1` | EasyICU applies registered operand bounds and prefers invasive pressure within the ICU hour before pairing observations at coincident timestamps. The mimic-code comparison takes ratios of the corresponding native timestamp means from its pooled vital-sign channels. |
| 315 | MIMIC-IV | `shock_index@v1` | EasyICU applies registered operand bounds and prefers invasive pressure within the ICU hour before pairing observations at coincident timestamps. The mimic-code comparison takes ratios of the corresponding native timestamp means from its pooled vital-sign channels. |

## rvldsampfix

Lane D source `REVIEW_rvldsampfix.md`.
Related tracked evidence [DEF_DIFF_LDSAMPFIX.md](../../DEF_DIFF_LDSAMPFIX.md).

| Ledger 4 line | Database | Registered definition | Definition difference |
| --- | --- | --- | --- |
| 971 | MIMIC-III | `samp@v1` | EasyICU publishes date-only culture collections at noon. The mimic-code microbiology projection uses the date at midnight for those collections. |

## rvldsuspfix

Lane D source `REVIEW_rvldsuspfix.md`.
Related tracked evidence [DEF_DIFF_LDSUSPFIX.md](../../DEF_DIFF_LDSUSPFIX.md).

| Ledger 4 line | Database | Registered definition | Definition difference |
| --- | --- | --- | --- |
| 336 | MIMIC-IV | `susp_inf@v2` | EasyICU pairs eligible administrations and collected specimens with its source windows and date-only fallback. The mimic-code suspicion SQL uses prescription starts, a subject-level specimen pivot, strict before/after pairing and midnight for date-only collections. |

## rvldwtfix

Lane D source `REVIEW_rvldwtfix.md`.
Related tracked evidence [DEF_DIFF_LDWTFIX.md](../../DEF_DIFF_LDWTFIX.md).

| Ledger 4 line | Database | Registered definition | Definition difference |
| --- | --- | --- | --- |
| 396 | MIMIC-IV | `weight@v1` | EasyICU converts pounds, ranks usable admission and daily chart channels, bounds values to 1–500 kg and takes the stay median. The mimic-code first-day projection takes the mean of admission-tagged kg. |

## mismatch-dispositions

These entries record the effective lane D disposition and its Ledger 4 source.

| Ledger 4 line | Database | Registered definition | Evidence unit | Disposition |
| --- | --- | --- | --- | --- |
| 312 | MIMIC-IV | `sep3@2016-v2` | rvldsuspfix | MISMATCH in Ledger 4. |
| 327 | MIMIC-IV | `sofa@v2` | rvldsofavar | Last landed default is MISMATCH. Candidate DD is provisional. |
| 328 | MIMIC-IV | `sofa_cardio@v2` | rvldsofavar | Last landed default is MISMATCH. Candidate DD is provisional. |
| 329 | MIMIC-IV | `sofa_cns@v1` | rvldsofavar | Last landed default is MISMATCH. Candidate DD is provisional. |
| 330 | MIMIC-IV | `sofa_coag@v1` | rvldsofavar | Last landed default is MISMATCH. Candidate DD is provisional. |
| 331 | MIMIC-IV | `sofa_liver@v1` | rvldsofavar | Last landed default is MISMATCH. Candidate DD is provisional. |
| 332 | MIMIC-IV | `sofa_renal@v1` | rvldsofavar | Last landed default is MISMATCH. Candidate DD is provisional. |
| 333 | MIMIC-IV | `sofa_resp@v1` | rvldsofavar | Last landed default is MISMATCH. Candidate DD is provisional. |
| 472 | eICU | `dobu_dur@v1` | ldeicuvpfix2 | MISMATCH in Ledger 4. |
| 590 | eICU | `norepi_dur@v1` | ldeicuvpfix2 | MISMATCH in Ledger 4. |
| 717 | eICU | `vaso_ind@v2` | ldeuattr | MISMATCH in Ledger 4. |
| 961 | MIMIC-III | `qsofa@v1` | ldmiiiscore | MISMATCH in Ledger 4. |
| 980 | MIMIC-III | `sirs@v1` | ldmiiiscore | MISMATCH in Ledger 4. |
| 989 | MIMIC-III | `sofa_coag@v1` | ldmiiiscore | MISMATCH in Ledger 4. |
| 990 | MIMIC-III | `sofa_liver@v1` | ldmiiiscore | MISMATCH in Ledger 4. |
| 991 | MIMIC-III | `sofa_renal@v1` | ldmiiiscore | MISMATCH in Ledger 4. |
