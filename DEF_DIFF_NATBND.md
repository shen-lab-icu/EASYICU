# S2995 native row bounds

Base `abedca82a`, product `6d560ece2c0d`. Native resolution uses `interval=None, aggregate=False`.

## U1 definition digests

The rendered U1 inventory has 443 entries at base and at HEAD. Zero entries were added, removed, or changed. The concept dictionaries and LOCK files have identical Git contents. The definition-digest governance check passed.

## Native effect by concept and data source

The shared resolver applies each registered inclusive row bound after unit conversion and before native channel selection. It retains the ICU clock, channel priorities, and the existing markers for rows already bounded in SQL.

The table covers 233 concepts and 1625 concept-source pairs reaching the shared row rule. Functional-item handlers and signed-volume reduction use their own paths. Derived outputs can also inherit changes through a bounded input. The full MIMIC-IV counts cover 195 concepts.

The synthetic rule check executes the shared filter with each source's registered bounds. It keeps the endpoints, drops values outside the bounds, and honors the SQL marker. The fixture cases additionally exercise the public resolver with MIMIC-IV-shaped data. [Core parity fixtures](tests/core/test_native_bounds_parity.py)

The full MIMIC-IV counts use the base native loader over the full cohort. The read-only v3.1 mirror supplies the stay roster for batched loads. Each count measures emitted native rows that fail the registered post-conversion predicate. A source channel can replace a rejected observation with an eligible one. Counts are floored to tens and values below ten are shown as `<10`. A dash marks a concept outside the MIMIC-IV shared-rule scope.

| Concept | Data sources | MIMIC-IV input tables | MIMIC-IV rows removed (r10) | Synthetic check |
| --- | --- | --- | ---: | --- |
| `abdominal_circumference` | `aumc` | — | — | Rule |
| `adh_rate` | `eicu`, `eicu_demo`, `hirid`, `miiv`, `mimic`, `mimic_demo`, `sic` | `inputevents` | `<10` | Rule |
| `adh_rate_max` | `eicu`, `eicu_demo`, `hirid`, `miiv`, `mimic`, `mimic_demo`, `sic` | `inputevents` | `<10` | Rule |
| `age` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu`, `zigong` | `patients` | `<10` | Rule |
| `alb` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu`, `zigong` | `labevents` | `<10` | Rule |
| `alp` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu`, `zigong` | `labevents` | `<10` | Rule |
| `alt` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu`, `zigong` | `labevents` | `<10` | Rule |
| `ammonia` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic` | `labevents` | `<10` | Rule |
| `amylase` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu` | `labevents` | `<10` | Rule |
| `angiotensin_ii_rate` | `miiv` | `inputevents` | `<10` | Rule |
| `angiotensin_ii_rate_max` | `miiv` | `inputevents` | `<10` | Rule |
| `anion_gap` | `aumc`, `eicu`, `eicu_demo`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `zigong` | `labevents` | `<10` | Rule |
| `apache_iv` | `eicu`, `eicu_demo` | — | — | Rule |
| `apache_iv_pred_hosp_mort` | `eicu`, `eicu_demo` | — | — | Rule |
| `ast` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu`, `zigong` | `labevents` | `<10` | Rule |
| `basos` | `aumc`, `eicu`, `eicu_demo`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu`, `zigong` | `labevents` | `<10` | Rule |
| `be` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `sic`, `zhejiang_eicu`, `zigong` | `labevents` | `400` | Rule |
| `be_venous` | `miiv` | `labevents` | `350` | Rule |
| `beta2_microglobulin_urine` | `aumc` | — | — | Rule |
| `bicar` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu`, `zigong` | `labevents` | `240` | Rule |
| `bicarb` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu`, `zigong` | `labevents` | `240` | Rule |
| `bili` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu`, `zigong` | `chartevents`, `labevents` | `10` | Rule |
| `bili_dir` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu`, `zigong` | `labevents` | `<10` | Rule |
| `bmi` | `jinhua` | — | — | Rule |
| `bnp` | `eicu`, `eicu_demo`, `jinhua`, `miiv`, `zigong` | `chartevents` | `100` | Rule |
| `bps` | `aumc` | — | — | Rule |
| `bun` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu`, `zigong` | `labevents` | `340` | Rule |
| `ca` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu`, `zigong` | `labevents` | `280` | Rule |
| `cai` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu`, `zigong` | `labevents` | `360` | Rule |
| `cai_ph74` | `aumc` | — | — | Rule |
| `cholesterol` | `aumc`, `eicu`, `eicu_demo`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu`, `zigong` | `labevents` | `<10` | Rule |
| `ci` | `aumc`, `miiv` | `chartevents` | `20` | Rule |
| `ck` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu`, `zigong` | `labevents` | `<10` | Rule |
| `ckmb` | `aumc`, `eicu`, `eicu_demo`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic` | `labevents` | `<10` | Rule |
| `ckmb_activity` | `aumc`, `sic` | — | — | Rule |
| `ckmb_hirid_raw` | `hirid` | — | — | Rule |
| `cl` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zigong` | `labevents` | `2550` | Rule |
| `co` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `miiv`, `mimic`, `mimic_demo` | `chartevents` | `20` | Rule |
| `co2_tidal` | `aumc` | — | — | Rule |
| `colloid_input_ml` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `miiv`, `sic` | `inputevents` | `<10` | Rule |
| `compliance` | `aumc`, `eicu`, `eicu_demo`, `miiv`, `mimic`, `mimic_demo`, `sic` | `chartevents` | `<10` | Rule |
| `cortisol` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `miiv`, `mimic`, `mimic_demo`, `nwicu` | `labevents` | `20` | Rule |
| `crea` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu`, `zigong` | `chartevents`, `labevents` | `80` | Rule |
| `crea_clearance_measured` | `aumc`, `miiv` | `labevents` | `<10` | Rule |
| `crp` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu`, `zigong` | `labevents` | `<10` | Rule |
| `crrt_blood_flow` | `aumc`, `miiv`, `sic` | `chartevents` | `120` | Rule |
| `crrt_blood_flow_set` | `aumc` | — | — | Rule |
| `crrt_citrate_flow` | `miiv` | `chartevents` | `90` | Rule |
| `crrt_dialysate_flow` | `miiv`, `sic` | `chartevents` | `10` | Rule |
| `crrt_replacement_flow` | `aumc`, `miiv` | `chartevents` | `60` | Rule |
| `crrt_replacement_flow_set` | `aumc` | — | — | Rule |
| `crrt_replacement_post_flow` | `miiv`, `sic` | `chartevents` | `<10` | Rule |
| `crrt_replacement_post_flow_set` | `aumc` | — | — | Rule |
| `crrt_replacement_pre_flow` | `miiv`, `sic` | `chartevents` | `30` | Rule |
| `crrt_replacement_pre_flow_set` | `aumc` | — | — | Rule |
| `crystalloid_input_ml` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `miiv`, `sic` | `inputevents` | `20` | Rule |
| `cvp_raw` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `miiv`, `mimic`, `mimic_demo`, `zhejiang_eicu`, `zigong` | `chartevents` | `14440` | Rule |
| `d_dimer` | `aumc`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `zhejiang_eicu`, `zigong` | `labevents` | `<10` | Rule |
| `dbp` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu`, `zigong` | `chartevents` | `1130` | Rule and fixture |
| `dbp_invasive` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `miiv`, `mimic`, `mimic_demo`, `sic` | `chartevents` | `820` | Rule |
| `dbp_nibp` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `miiv`, `mimic`, `mimic_demo`, `sic` | `chartevents` | `620` | Rule |
| `dex` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu`, `zigong` | `inputevents` | `<10` | Rule |
| `dobu_dur` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `miiv`, `mimic`, `mimic_demo`, `sic` | `inputevents` | `<10` | Rule |
| `dobu_rate` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `miiv`, `mimic`, `mimic_demo`, `sic` | `inputevents` | `<10` | Rule |
| `dobu_rate_max` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `miiv`, `mimic`, `mimic_demo`, `sic` | `inputevents` | `<10` | Rule |
| `dopa_dur` | `aumc`, `eicu`, `eicu_demo`, `miiv`, `mimic`, `mimic_demo`, `sic` | `inputevents` | `<10` | Rule |
| `dopa_rate` | `aumc`, `eicu`, `eicu_demo`, `miiv`, `mimic`, `mimic_demo`, `sic` | `inputevents` | `<10` | Rule |
| `dopa_rate_max` | `aumc`, `eicu`, `eicu_demo`, `miiv`, `mimic`, `mimic_demo`, `sic` | `inputevents` | `<10` | Rule |
| `ecmo_blood_flow` | `aumc`, `miiv` | `chartevents` | `30` | Rule |
| `ecmo_fio2` | `aumc`, `miiv`, `sic` | `chartevents` | `10` | Rule |
| `ecmo_pump_speed` | `aumc`, `miiv`, `sic` | `chartevents` | `<10` | Rule |
| `ecmo_sweep_flow` | `aumc`, `miiv` | `chartevents` | `<10` | Rule |
| `egcs` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `miiv`, `mimic`, `mimic_demo`, `zigong` | `chartevents` | `<10` | Rule |
| `enoximone_rate` | `aumc` | — | — | Rule |
| `enoximone_rate_max` | `aumc` | — | — | Rule |
| `eos` | `aumc`, `eicu`, `eicu_demo`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu`, `zigong` | `labevents` | `10` | Rule |
| `epi_dur` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `miiv`, `mimic`, `mimic_demo`, `sic` | `inputevents` | `<10` | Rule |
| `epi_rate` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `miiv`, `mimic`, `mimic_demo`, `sic` | `inputevents` | `<10` | Rule |
| `epi_rate_max` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `miiv`, `mimic`, `mimic_demo`, `sic` | `inputevents` | `<10` | Rule |
| `esr` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `miiv`, `mimic`, `mimic_demo`, `sic`, `zhejiang_eicu`, `zigong` | `labevents` | `<10` | Rule |
| `etco2` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `miiv`, `mimic`, `mimic_demo`, `sic` | `chartevents` | `1670` | Rule |
| `evlwi` | `aumc`, `miiv` | `chartevents` | `30` | Rule |
| `fentanyl_rate` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `miiv`, `mimic`, `mimic_demo` | `inputevents` | `<10` | Rule |
| `ferritin` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic` | `labevents` | `20` | Rule |
| `ffp_input_ml` | `aumc`, `eicu`, `eicu_demo`, `miiv` | `inputevents` | `<10` | Rule |
| `fgn` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zigong` | `labevents` | `<10` | Rule |
| `fio2` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu` | `chartevents`, `labevents` | `4620` | Rule |
| `fio2_chart` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `miiv`, `mimic`, `mimic_demo`, `sic` | `chartevents` | `3870` | Rule and fixture |
| `fio2_lab` | `eicu`, `eicu_demo`, `miiv`, `mimic`, `mimic_demo`, `sic` | `labevents` | `750` | Rule and fixture |
| `ft4` | `aumc`, `eicu`, `eicu_demo`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `zhejiang_eicu` | `labevents` | `<10` | Rule |
| `gedvi` | `aumc`, `miiv` | `chartevents` | `<10` | Rule |
| `gef` | `aumc` | — | — | Rule |
| `ggt` | `aumc`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu`, `zigong` | `labevents` | `<10` | Rule |
| `glu` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu`, `zigong` | `labevents` | `520` | Rule |
| `hba1c` | `aumc`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu` | `labevents` | `<10` | Rule |
| `hbco` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zigong` | `labevents` | `<10` | Rule |
| `hct` | `aumc`, `eicu`, `eicu_demo`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu`, `zigong` | `labevents` | `1010` | Rule |
| `hdl` | `aumc`, `eicu`, `eicu_demo`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu`, `zigong` | `labevents` | `<10` | Rule |
| `height` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu` | `chartevents` | `50` | Rule |
| `hgb` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu`, `zigong` | `chartevents`, `labevents` | `1240` | Rule and fixture |
| `hr` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu`, `zigong` | `chartevents` | `30` | Rule |
| `icp` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `miiv`, `mimic`, `mimic_demo` | `chartevents` | `1030` | Rule |
| `il6` | `sic` | — | — | Rule |
| `ins` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `miiv`, `mimic`, `mimic_demo`, `sic` | `inputevents` | `2800` | Rule |
| `insp_time` | `miiv` | `chartevents` | `60` | Rule |
| `intra_abdominal_pres` | `aumc` | — | — | Rule |
| `iron` | `aumc`, `eicu`, `eicu_demo`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic` | `labevents` | `<10` | Rule |
| `k` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zigong` | `labevents` | `<10` | Rule |
| `lact` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu`, `zigong` | `labevents` | `<10` | Rule |
| `lact_venous` | `hirid`, `miiv` | `labevents` | `<10` | Rule |
| `ldh` | `aumc`, `eicu`, `eicu_demo`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `sic`, `zhejiang_eicu`, `zigong` | `labevents` | `80` | Rule |
| `ldl` | `aumc`, `eicu`, `eicu_demo`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu`, `zigong` | `labevents` | `<10` | Rule |
| `lipase` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic` | `labevents` | `<10` | Rule |
| `loop_diuretic_furosemide_eq` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `miiv`, `mimic`, `mimic_demo`, `sic` | `emar`, `inputevents` | `<10` | Rule |
| `los_hosp` | `jinhua`, `zhejiang_eicu` | — | — | Rule |
| `lymph` | `aumc`, `eicu`, `eicu_demo`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu`, `zigong` | `labevents` | `<10` | Rule |
| `lymph_abs` | `aumc`, `miiv`, `sic` | `chartevents`, `labevents` | `<10` | Rule |
| `map` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `miiv`, `mimic`, `mimic_demo`, `sic`, `zigong` | `chartevents` | `6010` | Rule |
| `map_invasive` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `miiv`, `mimic`, `mimic_demo`, `sic` | `chartevents` | `10340` | Rule |
| `map_nibp` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `miiv`, `mimic`, `mimic_demo`, `sic` | `chartevents` | `320` | Rule |
| `mch` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu`, `zigong` | `labevents` | `<10` | Rule |
| `mchc` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu`, `zigong` | `labevents` | `<10` | Rule |
| `mcv` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu`, `zigong` | `labevents` | `<10` | Rule |
| `mean_airway_pres` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `miiv`, `mimic`, `mimic_demo`, `sic` | `chartevents` | `60` | Rule |
| `methb` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zigong` | `labevents` | `<10` | Rule |
| `mg` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zigong` | `labevents` | `650` | Rule |
| `mgcs` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `miiv`, `mimic`, `mimic_demo`, `zigong` | `chartevents` | `<10` | Rule |
| `midazolam_rate` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `miiv`, `mimic`, `mimic_demo`, `sic` | `inputevents` | `<10` | Rule |
| `milrinone_rate` | `eicu`, `eicu_demo`, `hirid`, `miiv` | `inputevents` | `<10` | Rule |
| `milrinone_rate_max` | `eicu`, `eicu_demo`, `hirid`, `miiv` | `inputevents` | `<10` | Rule |
| `minute_vol` | `aumc`, `eicu`, `eicu_demo`, `miiv`, `mimic`, `mimic_demo`, `sic`, `zhejiang_eicu` | `chartevents` | `120` | Rule |
| `minute_vol_spont` | `aumc` | — | — | Rule |
| `monos` | `aumc`, `eicu`, `eicu_demo`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu`, `zigong` | `labevents` | `<10` | Rule |
| `mpv` | `eicu`, `eicu_demo`, `jinhua`, `zhejiang_eicu`, `zigong` | — | — | Rule |
| `myoglobin` | `eicu`, `eicu_demo`, `jinhua`, `sic`, `zigong` | — | — | Rule |
| `na` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zigong` | `labevents` | `1120` | Rule |
| `neut` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu`, `zigong` | `labevents` | `<10` | Rule |
| `neut_abs` | `aumc`, `miiv` | `chartevents`, `labevents` | `<10` | Rule |
| `norepi_dur` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `miiv`, `mimic`, `mimic_demo`, `sic` | `inputevents` | `<10` | Rule |
| `norepi_order_dur` | `eicu`, `eicu_demo` | — | — | Rule |
| `norepi_rate` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `miiv`, `mimic`, `mimic_demo`, `sic` | `inputevents` | `<10` | Rule |
| `norepi_rate_max` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `miiv`, `mimic`, `mimic_demo`, `sic` | `inputevents` | `<10` | Rule |
| `ntprobnp` | `aumc`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic` | `labevents` | `<10` | Rule |
| `o2_flow` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `miiv`, `mimic`, `mimic_demo`, `sic` | `chartevents` | `480` | Rule |
| `o2sat` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu`, `zigong` | `chartevents`, `labevents` | `3620` | Rule |
| `osmolality` | `aumc`, `eicu`, `eicu_demo`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic` | `labevents` | `<10` | Rule |
| `other_output_ml` | `aumc`, `eicu`, `eicu_demo`, `miiv`, `mimic`, `mimic_demo`, `sic` | `outputevents` | `580` | Rule |
| `packed_rbc_input_ml` | `aumc`, `eicu`, `eicu_demo`, `miiv`, `sic` | `inputevents` | `<10` | Rule |
| `pap_dia` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `miiv`, `mimic`, `mimic_demo`, `sic` | `chartevents` | `210` | Rule |
| `pap_mean` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `miiv`, `mimic`, `mimic_demo`, `sic` | `chartevents` | `700` | Rule |
| `pap_sys` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `miiv`, `mimic`, `mimic_demo`, `sic` | `chartevents` | `80` | Rule |
| `parenteral_input_ml` | `aumc`, `miiv`, `sic` | `inputevents` | `<10` | Rule |
| `pawp` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `miiv`, `mimic`, `mimic_demo` | `chartevents` | `20` | Rule |
| `pc_above_peep_set` | `aumc`, `sic` | — | — | Rule |
| `pco2` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `sic`, `zhejiang_eicu`, `zigong` | `labevents` | `60` | Rule |
| `pco2_mixed_venous` | `miiv` | `labevents` | `<10` | Rule |
| `pco2_venous` | `miiv` | `labevents` | `20` | Rule |
| `pct` | `aumc`, `hirid`, `jinhua`, `sic`, `zhejiang_eicu` | — | — | Rule |
| `peep` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu` | `chartevents` | `20` | Rule |
| `peep_intrinsic` | `aumc` | — | — | Rule |
| `peep_set` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `miiv`, `mimic`, `mimic_demo`, `sic` | `chartevents` | `20` | Rule |
| `peep_total` | `aumc`, `hirid`, `miiv`, `mimic`, `mimic_demo` | `chartevents` | `70` | Rule |
| `ph` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu`, `zigong` | `chartevents`, `labevents` | `90` | Rule |
| `ph_mixed_venous` | `miiv` | `labevents` | `<10` | Rule |
| `ph_venous` | `miiv`, `sic` | `labevents` | `30` | Rule |
| `phn_rate` | `aumc`, `eicu`, `eicu_demo`, `miiv`, `mimic`, `mimic_demo`, `sic` | `inputevents` | `<10` | Rule |
| `phn_rate_max` | `aumc`, `eicu`, `eicu_demo`, `miiv`, `mimic`, `mimic_demo`, `sic` | `inputevents` | `<10` | Rule |
| `phos` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu`, `zigong` | `labevents` | `<10` | Rule |
| `pip` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `miiv`, `mimic`, `mimic_demo`, `sic`, `zhejiang_eicu` | `chartevents` | `60` | Rule |
| `plateau_pres_raw` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `miiv`, `mimic`, `mimic_demo` | `chartevents` | `600` | Rule |
| `platelet_input_ml` | `aumc`, `eicu`, `eicu_demo`, `miiv`, `sic` | `inputevents` | `<10` | Rule |
| `plt` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu`, `zigong` | `chartevents`, `labevents` | `320` | Rule |
| `po2` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `sic`, `zhejiang_eicu`, `zigong` | `labevents` | `120` | Rule |
| `po2_mixed_venous` | `miiv` | `labevents` | `10` | Rule |
| `po2_venous` | `miiv`, `sic` | `labevents` | `700` | Rule |
| `potassium` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zigong` | `labevents` | `<10` | Rule |
| `ppv` | `aumc` | — | — | Rule |
| `prealbumin` | `eicu`, `eicu_demo`, `jinhua`, `sic`, `zhejiang_eicu`, `zigong` | — | — | Rule |
| `propofol_rate` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `miiv`, `mimic`, `mimic_demo`, `sic` | `inputevents` | `<10` | Rule |
| `ps` | `aumc`, `eicu`, `eicu_demo`, `miiv`, `mimic`, `mimic_demo`, `sic`, `zhejiang_eicu` | `chartevents` | `10` | Rule |
| `pt` | `eicu`, `eicu_demo`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `zhejiang_eicu`, `zigong` | `labevents` | `<10` | Rule |
| `ptt` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu`, `zigong` | `labevents` | `<10` | Rule |
| `ramsay` | `aumc` | — | — | Rule |
| `rass` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `miiv`, `mimic`, `mimic_demo`, `sic`, `zigong` | `chartevents` | `<10` | Rule |
| `rbc` | `aumc`, `eicu`, `eicu_demo`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu`, `zigong` | `labevents` | `<10` | Rule |
| `rdw` | `aumc`, `eicu`, `eicu_demo`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu`, `zigong` | `labevents` | `<10` | Rule |
| `remifentanil_rate` | `aumc`, `hirid` | — | — | Rule |
| `renal_resistive_index` | `aumc` | — | — | Rule |
| `resp` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu`, `zigong` | `chartevents` | `250` | Rule |
| `resp_spont` | `aumc`, `eicu`, `eicu_demo`, `miiv`, `sic` | `chartevents` | `200` | Rule |
| `retic` | `aumc`, `eicu`, `eicu_demo`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `sic`, `zhejiang_eicu` | `labevents` | `<10` | Rule |
| `sao2` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu`, `zigong` | `chartevents`, `labevents` | `270` | Rule |
| `saps3` | `sic` | — | — | Rule |
| `sas` | `miiv` | `chartevents` | `<10` | Rule |
| `sbp` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu`, `zigong` | `chartevents` | `520` | Rule |
| `sbp_invasive` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `miiv`, `mimic`, `mimic_demo`, `sic` | `chartevents` | `370` | Rule |
| `sbp_nibp` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `miiv`, `mimic`, `mimic_demo`, `sic` | `chartevents` | `290` | Rule |
| `scvo2` | `aumc`, `hirid`, `miiv`, `mimic`, `mimic_demo` | `chartevents` | `<10` | Rule |
| `spo2` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu`, `zigong` | `chartevents` | `3250` | Rule |
| `svo2` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `miiv`, `mimic`, `mimic_demo` | `chartevents` | `10` | Rule |
| `svr` | `aumc` | — | — | Rule |
| `svv` | `aumc`, `miiv` | `chartevents` | `20` | Rule |
| `t4` | `eicu`, `eicu_demo`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `zhejiang_eicu` | `labevents` | `10` | Rule |
| `tco2` | `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu`, `zigong` | `labevents` | `140` | Rule |
| `temp` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu`, `zigong` | `chartevents` | `2590` | Rule |
| `tgcs` | `eicu`, `eicu_demo`, `mimic`, `mimic_demo` | — | — | Rule |
| `tibc` | `aumc`, `eicu`, `eicu_demo`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu` | `labevents` | `<10` | Rule |
| `tidal_vol` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu`, `zigong` | `chartevents` | `3930` | Rule |
| `tidal_vol_set` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `miiv`, `mimic`, `mimic_demo`, `zhejiang_eicu`, `zigong` | `chartevents` | `<10` | Rule |
| `tidal_vol_spont` | `eicu`, `eicu_demo`, `miiv` | `chartevents` | `960` | Rule |
| `tnt` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic` | `labevents` | `<10` | Rule |
| `tnt_hs` | `hirid`, `sic` | — | — | Rule |
| `total_input_ml` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `miiv`, `mimic`, `mimic_demo`, `sic` | `inputevents` | `30` | Rule |
| `total_protein` | `aumc`, `eicu`, `eicu_demo`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu`, `zigong` | `labevents` | `<10` | Rule |
| `transferrin` | `aumc`, `eicu`, `eicu_demo`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic` | `labevents` | `<10` | Rule |
| `transpulm_pres_exp` | `miiv` | `chartevents` | `<10` | Rule |
| `transpulm_pres_insp` | `miiv` | `chartevents` | `<10` | Rule |
| `tri` | `eicu`, `eicu_demo`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu`, `zigong` | `labevents` | `<10` | Rule |
| `trig` | `aumc`, `eicu`, `eicu_demo`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu`, `zigong` | `labevents` | `30` | Rule |
| `tsh` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu` | `labevents` | `10` | Rule |
| `uric_acid` | `aumc`, `eicu`, `eicu_demo`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zigong` | `labevents` | `<10` | Rule |
| `urine` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `sic`, `zhejiang_eicu`, `zigong` | — | — | Rule |
| `urine_cl` | `aumc`, `miiv` | `labevents` | `<10` | Rule |
| `urine_crea` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `miiv`, `mimic`, `mimic_demo`, `sic` | `labevents` | `<10` | Rule |
| `urine_k` | `aumc`, `miiv`, `sic` | `labevents` | `<10` | Rule |
| `urine_na` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `miiv`, `mimic`, `mimic_demo`, `sic` | `labevents` | `<10` | Rule |
| `urine_osm` | `aumc`, `eicu`, `eicu_demo`, `miiv`, `mimic`, `mimic_demo`, `sic` | `labevents` | `<10` | Rule |
| `urine_urea` | `aumc`, `hirid`, `miiv`, `mimic`, `mimic_demo`, `sic` | `labevents` | `<10` | Rule |
| `vco2` | `aumc` | — | — | Rule |
| `vent_rate` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `miiv`, `mimic`, `mimic_demo`, `sic`, `zhejiang_eicu`, `zigong` | `chartevents` | `150` | Rule |
| `vgcs` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `miiv`, `mimic`, `mimic_demo`, `zigong` | `chartevents` | `<10` | Rule |
| `wbc` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu`, `zigong` | `chartevents`, `labevents` | `20` | Rule |
| `weight` | `aumc`, `eicu`, `eicu_demo`, `hirid`, `jinhua`, `miiv`, `mimic`, `mimic_demo`, `nwicu`, `sic`, `zhejiang_eicu` | `chartevents` | `10` | Rule |

## Hourly byte parity

The module AST confirms the hourly route executes the same operations in the same order. The shared filter produced identical serialized hourly output at base and HEAD for every registered concept-source pair in the table. The resolver also produced identical Parquet bytes for the four family fixtures and a fifth synthetic concept with independent bounds. The fixtures cover chart FiO₂ percentage conversion and nonpositive values, attributed lab FiO₂, HGB endpoints, and invasive/cuff DBP selection.

## Full D4 ldcov closure

The private `FULL_ALL` replay used the `ldcov` harness at `b538afe7e` merged into scratch `c39cca5a9551` with the product runtime. The S2970 gate uses the original exact-agreement test and accepts documented definition differences with uncovered residual below ten.

The scoped L2 rows moved from **16 FAIL** to **4 ALIGNED** and **12 DEFINITION_DIFFERENCE**. All sixteen rows have an uncovered residual below ten.

The strict family matrix still has five failed L2 rows outside the scoped closure.

| L2 row | Before | After | Before uncovered (r10) | After uncovered (r10) |
| --- | --- | --- | ---: | ---: |
| `hgb_min` | FAIL | DEFINITION_DIFFERENCE | `30` | `<10` |
| `hgb_min_stock` | FAIL | DEFINITION_DIFFERENCE | `60` | `<10` |
| `hgb_max` | FAIL | DEFINITION_DIFFERENCE | `20` | `<10` |
| `hgb_max_stock` | FAIL | DEFINITION_DIFFERENCE | `80` | `<10` |
| `fio2_chart_min` | FAIL | DEFINITION_DIFFERENCE | `1050` | `<10` |
| `fio2_chart_min_stock` | FAIL | DEFINITION_DIFFERENCE | `1060` | `<10` |
| `fio2_chart_max` | FAIL | DEFINITION_DIFFERENCE | `100` | `<10` |
| `fio2_chart_max_stock` | FAIL | DEFINITION_DIFFERENCE | `90` | `<10` |
| `fio2_lab_min` | FAIL | ALIGNED | `280` | `<10` |
| `fio2_lab_min_stock` | FAIL | ALIGNED | `380` | `<10` |
| `fio2_lab_max` | FAIL | ALIGNED | `240` | `<10` |
| `fio2_lab_max_stock` | FAIL | ALIGNED | `310` | `<10` |
| `dbp_min` | FAIL | DEFINITION_DIFFERENCE | `120` | `<10` |
| `dbp_min_stock` | FAIL | DEFINITION_DIFFERENCE | `120` | `<10` |
| `dbp_max` | FAIL | DEFINITION_DIFFERENCE | `150` | `<10` |
| `dbp_max_stock` | FAIL | DEFINITION_DIFFERENCE | `150` | `<10` |

## Versioning

The changelog records S2995 and EasyICU 0.1.5 as the reproduction path for earlier native behavior. No definition IDs or seals changed.
