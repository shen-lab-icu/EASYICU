STATUS: DONE

### C175 runtime profile

Synthetic day-tied follow-up, about 70,000 patients and 15% events at full scale. H1 authority used a 24 h landmark, 28-day horizon, clustered Efron Cox, Schoenfeld audit, RMST, interval cuts at 7 and 14 days, and prevalence refits at 6 and 12 h. One numerical thread, as configured in `src/easyicu/research_agent/execution/runner.py:158`. Cells are wall seconds / sampled peak process RSS in MiB.

| Component | 10,000 base | 10,000 current | 30,000 base | 30,000 current | 94,458 base | 94,458 current |
|---|---:|---:|---:|---:|---:|---:|
| cox | 0.591 / 544.5 | 0.572 / 544.9 | 2.125 / 596.9 | 1.838 / 597.0 | 6.024 / 798.7 | 5.193 / 799.2 |
| robust | 0.502 / 544.5 | 0.005 / 544.9 | 3.996 / 596.9 | 0.015 / 597.0 | 37.902 / 796.8 | 0.046 / 797.2 |
| schoenfeld | 0.751 / 547.3 | 0.735 / 547.0 | 2.779 / 606.4 | 3.020 / 605.4 | 18.853 / 828.3 | 18.222 / 828.7 |
| time_varying | ~2,860 / 657.7 | 0.459 / 605.7 † | ~28,411 / 924.2 | 1.702 / 773.8 † | ~261,634 / 1,787.7 | 4.324 / 1,302.8 † |
| rmst | ~469 / 547.4 | 0.010 / 547.0 | ~4,276 / 599.5 | 0.022 / 600.6 | ~41,466 / 796.4 | 0.057 / 795.6 |
| km | 0.002 / 538.5 | 0.002 / 538.7 | 0.005 / 537.4 | 0.006 / 538.4 | 0.018 / 564.6 | 0.018 / 565.0 |
| prevalence | 3.406 / 592.2 | 2.624 / 565.4 | 15.767 / 673.6 | 10.410 / 633.6 | 84.348 / 988.2 | 37.980 / 913.6 |
| figure | 2.615 / 629.8 | 2.751 / 619.6 | 3.173 / 659.2 | 2.762 / 654.5 | 2.360 / 794.5 | 2.450 / 839.3 |
| suite | 11.898 / 657.7 | 5.195 / 605.7 | 46.167 / 924.2 | 19.519 / 773.8 | 211.063 / 1,787.7 | 73.224 / 1,302.8 |

`~` projects the full legacy delete-patient stage from a timed sample of 12 actual refits. Its RSS, the base suite total and the base figure are from the bounded profiling probe. † is the preliminary interval fit and budget decision. Cox wall time excludes the sandwich, and the prevalence row includes both refits and their PH tests. The figure is a separate signed step.

### Cause and changes

- The base RMST and interval models reran a full-cohort fit for each held-out patient. Both extrapolate beyond the budget at the larger scales. Base `execution/runners/survival_patient_intervals.py:32`, `methods/time_varying_cox.py:262` and `methods/patient_cluster_survival.py:77` (paths under `src/easyicu/research_agent`). The locked lifelines sandwich also repeatedly sums each risk-score prefix (`lifelines/fitters/coxph_fitter.py:2126`).
- The **3,600 s** limit is a configurable deterministic-executor default. The candidate loop passes it to the runner, where it can be capped by the provider deadline. `orchestration/config.py:290`, `execution/candidate_loop.py:779`, `pipeline.py:2176`, `execution/runner.py:3137`.
- `patient_cluster_survival.py` uses two prefix sums for the same lifelines sandwich. `survival_patient_intervals.py` subtracts each patient's counts and clipped times for the exact administrative-censoring RMST jackknife. Other censoring patterns retain their existing refits.
- `runner.py` passes the effective deadline. `landmark_survival_executor.py` records flushed component progress and receipt timings. `time_varying_cox.py` checks the projected deletion workload before starting it. An optional interval model can record `runner_budget_exceeded` with `edit_plan` while preserving the full primary Cox result. A required overrun leaves a registered stop and preserves the full-cohort Cox table as diagnostics.
- `executor_stop.py` and `screens-guided-pi-error-text.js` support the stop path. `executed_method_design.py`, `survival_scientific_claims.py` and `manuscript_method_facts.py` carry the optional diagnostic disposition into reporting.
- Both edited executor files are execution-kernel members, along with both edited methods and the four edited research-agent contract/authority files. Membership is unchanged and the lead needs to rebuild the runner image. Verified scoped paths with `git diff --name-only 2efcc8cd8`. No manuscript gate was added or tightened, so S2023 corpus replay is exempt.

### Equivalence and mutation proof

Full pre/post execution at 300 and 1,200 synthetic rows covered PH passing and crossing hazards. All CSVs matched at rtol 1e-12 and atol 1e-13. PH, interval Cox, KM, Table 1, risk-set and audit bytes matched. Cox, RMST and the 300-row prevalence CSV had floating-point serialization differences. The maximum absolute table delta was 3.197442310920451e-14. No bounded-mode estimates entered this comparison.

| New test case | Base failure | Guard removed in scratch | Mutation failure |
|---|---|---|---|
| Full cohort and figure | budget argument absent | refit projection reject | unbounded patient deletion refits started |
| Optional interval overrun | budget argument absent | refit projection reject | projected overrun did not stop refits |
| Required interval overrun | budget argument absent | refit projection reject | required interval overrun reached refits |
| Clustered Cox parity [240], [600] | quadratic path ran in both | prefix-score override | quadratic path sentinel in both |
| RMST deletion parity [240], [600] | helper absent in both | exact administrative-deletion path | `actual is not None` failed in both |
| In-flight deadline | progress owner absent | timer arming | expected typed exception was absent |

### Verification

`PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD ~/easyicu_dev9/venv311/bin/python -m pytest <one file> --basetemp=$TMPDIR/bt_<name> -q --tb=short`. Independent runs used the named files below. The module graph ran with `-m ""`. Parentheses are passed tests unless noted.

- Owner `test_landmark_survival_runtime_budget.py` (8). Ruff on touched Python, Node syntax check and `git diff --check` passed.
- Governance `test_static_architecture_policy` (2), `test_research_agent_module_graph` (16), `test_repository_hygiene` (5), `test_arch_measure` (35), `test_package_dependency_directions` (7), `test_execution_kernel_identity` (9).
- Methods `test_rmst` (10), `test_time_varying_cox` (5), `test_time_varying_runtime` (20), `test_time_varying_exposure` (3), `test_time_varying_exposure_cox` (5), `test_time_varying_execution_input` (5), `test_patient_survival_estimator_equivalence` (8), `test_patient_cluster_survival` (3), `test_survival_method_extensions` (16), `test_survival_primary_executor` (9), `test_rmst_executor` (16), `test_survival_reference_parity` (2), `test_analysis_method_suite` (19).
- Survival `test_signed_survival_keeps_patient_clusters` (2), `test_current_case_scientific_runtime_authority` (33), `test_web_landmark_survival_runtime_projection` (18), `test_a_rejected_ph_test_withholds_the_constant_hazard_ratio` (8), `test_pipeline_report_survival_integrity` (13), `test_manuscript_method_facts` (23), `test_the_rmst_horizon_reads_as_methods_states_it` (4).
- Suite `test_the_signed_survival_suite_{reports_an_interval_model_it_cannot_estimate,declares_its_reader_tables,owns_its_data_quality_audit,says_which_record_timed_its_exposure,closes_its_exposure_window_before_its_end}` (9/13/4/3/1), `test_the_survival_suite_{tests_its_prevalence_definition,projects_its_claims_where_the_writer_writes,states_the_design_it_executed}` (28/6/24), `test_the_signed_survival_figure_{draws_what_its_legend_states,keeps_its_labels_apart,carries_its_legend}` (4/6/2).
- Continuous `test_a_continuous_survival_suite_reports_what_it_can_estimate` (19 after scoping runtime-only wording), `test_a_continuous_exposure_has_a_sealed_landmark_survival_suite` (21), `test_a_continuous_survival_estimate_is_reported_per_step_and_by_its_spline` (27).
- Runner `test_runner_timeout_bytes` (11), `test_execution_timeout_terminal` (7), `test_docker_runner` (73), `test_runner` (48, 3 skipped), `test_a_standard_executor_names_its_stop` (36), `test_deterministic_runner_owns_contract` (14), `test_a_failed_closed_run_says_what_stopped_it` (36), `test_stop_next_actions` (123).
- Runner neighbors `test_host_descendant_cleanup` (8), `test_runtime_probe_mismatch` (6), `test_wave_artifact_authority` (9), `test_host_runner` (16), `test_docker_executable_resolution` (5), `test_docker_socket_mounts` (2).

Verification used the private workspace and synthetic cohorts. The full-scale profile ran in the pinned local environment. Full segmented suite and rebuilt-image replay remain merge-batch checks.
