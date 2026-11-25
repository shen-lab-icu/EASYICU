STATUS: DONE

### Estimator and scope

- `src/easyicu/research_agent/methods/patient_cluster_survival.py:69` owns the Efron score residuals for start/stop risk sets. For each tie, the event contribution averages the covariate minus the adjusted risk-set mean over all Efron substeps. Prefix sums integrate the expected score over each row's (start, stop] risk window, with fractional removal of tied failures. The model has no strata or offsets. Risk weights are scaled within each split interval.
- At `methods/patient_cluster_survival.py:122`, total each patient's score `U_g` across rows and intervals. With the inverse observed information `B` from the unchanged fit, `V = B (Σ_g U_g U_gᵀ) Bᵀ`. Use `cᵀ V c` for each contrast. Grouping comes from the same bound `group_derivation` as the primary Cox. Without a grouping declaration, each input episode supplies one cluster.
- `methods/time_varying_cox.py:51` defaults to the sandwich and accepts `delete_patient_jackknife`. `authority/current_case_scientific_runtime.py:2483` seals explicit binary-suite choices. Both the main and prevalence fits honor the choice. The opt-in still checks the deletion projection before refitting at `execution/runners/landmark_survival_executor.py:100`.
- The binary and continuous landmark executors record the actual estimator in the interval table and receipt. `contracts/executed_method_design.py` and `authority/manuscript_method_facts.py` produce its Methods wording. On the same synthetic input, the base and current interval coefficients, HRs and cutpoints matched exactly. The primary Cox and RMST tables were byte-identical.
- All edited product files above, including both landmark executors, are execution-kernel members. Membership matched the base. The lead owns the image rebuild. `git diff --name-only b6124688d` showed only scoped changes. No manuscript or claims gate changed. S2023 replay was unnecessary and `artifacts/corpus/` was absent. The remaining source references are relative to `src/easyicu/research_agent/`.

### Reference and agreement

`tests/research_agent/data/piecewise_cox/` includes the synthetic inputs, `reference.R` and the stored references. Offline regeneration with R 4.1.2 and survival 3.8.3 reproduced the CSV byte for byte. Pytest reads the CSV.

| Fixture | Max absolute coefficient delta vs R | Max absolute SE delta vs R |
|---|---:|---:|
| Tied multi-episode patients | 1.0547e-15 | 3.0033e-12 |
| Crossing hazards | 3.1117e-12 | 2.3016e-08 |

| Crossing fixture contrast | Max over intervals, abs(sandwich SE / jackknife SE − 1) |
|---|---:|
| Exposure | 2.016% |
| Adjustment | 2.117% |

Agreement tolerance was 8% because finite deletions change the risk sets and fitted information. Coefficients were identical for both variance options.

### Runtime

One numerical thread, clustered and day-tied synthetic cohorts, PH rejected at each scale. All suite components completed, including both prevalence refits. Peak interval RSS was sampled. The standard budget is 3,600 s (`orchestration/config.py:290`).

| Nominal rows | Interval wall s | Interval peak MiB | Suite wall s | Suite peak MiB |
|---:|---:|---:|---:|---:|
| 10,000 | 0.598 | 599.7 | 6.829 | 599.7 |
| 30,000 | 2.277 | 778.1 | 20.012 | 778.1 |
| 94,458 | 6.646 | 1324.4 | 84.220 | 1324.4 |

### Failing-first and S2015 mutation proof

All cases in `test_piecewise_cox_patient_variance.py` failed on base and passed on the committed code. The scratch mutations each reproduced the failure below.

| Test case | Base failure | Scratch mutation and observed failure |
|---|---|---|
| R match, tied episodes | SE tolerance | Removing Efron fractions or clustering by episode failed `se_error <= 1e-6`. Excluding interval stops raised typed invalid variance. |
| R match, crossing hazards | SE tolerance | Removing Efron fractions or clustering by episode failed `se_error <= 1e-6`. Excluding interval stops raised typed invalid variance. |
| Grouped jackknife agreement | Variance option absent | Route the opt-in to the sandwich. `0 < relative_difference.max()` failed. |
| Default receipt, table and Methods | Sandwich wording absent | Remove wording or receipt field independently. Wording assertion failed or receipt key was absent. |
| Opt-in receipt, table and Methods | Authority option absent | Remove wording or receipt field independently. Wording assertion failed or receipt key was absent. |
| Opt-in budget | Authority option absent | Bypass projection callback. The deletion sentinel failed before a typed budget stop. |
| Required interval at full scale | Typed budget stop | Route the default to deletion. The required interval hit the typed budget stop. |

### Verification

`PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD ~/easyicu_dev9/venv311/bin/python -m pytest <one file> --basetemp=$TMPDIR/bt_<case> -q -p no:cacheprovider`. The graph used `-m ""`. Ruff on touched Python, `git diff --check` and R fixture regeneration passed.

- Passed owner and method files `test_piecewise_cox_patient_variance`, `test_landmark_survival_runtime_budget`, `test_rmst`, `test_time_varying_{cox,runtime,exposure,exposure_cox,execution_input}`, `test_patient_{survival_estimator_equivalence,cluster_survival}`, `test_survival_{method_extensions,primary_executor,reference_parity}`, `test_rmst_executor`, `test_analysis_method_suite`.
- Passed survival and figure files `test_signed_survival_keeps_patient_clusters`, `test_current_case_scientific_runtime_authority`, `test_web_landmark_survival_runtime_projection`, `test_a_rejected_ph_test_withholds_the_constant_hazard_ratio`, `test_pipeline_report_survival_integrity`, `test_manuscript_method_facts`, `test_the_rmst_horizon_reads_as_methods_states_it`, `test_the_signed_survival_suite_{reports_an_interval_model_it_cannot_estimate,declares_its_reader_tables,owns_its_data_quality_audit,says_which_record_timed_its_exposure,closes_its_exposure_window_before_its_end}`, `test_the_survival_suite_{tests_its_prevalence_definition,projects_its_claims_where_the_writer_writes,states_the_design_it_executed}`, `test_the_signed_survival_figure_{draws_what_its_legend_states,keeps_its_labels_apart,carries_its_legend}`. All C175 continuous files passed.
- Passed runner and neighbor files `test_{runner_timeout_bytes,execution_timeout_terminal,docker_runner,runner,a_standard_executor_names_its_stop,deterministic_runner_owns_contract,a_failed_closed_run_says_what_stopped_it,stop_next_actions,host_descendant_cleanup,runtime_probe_mismatch,wave_artifact_authority,host_runner,docker_executable_resolution,docker_socket_mounts}`.
- Passed governance, kernel and dependency files `test_{static_architecture_policy,research_agent_module_graph,repository_hygiene,arch_measure,package_dependency_directions,execution_kernel_identity}`. Per-file commands and results for all adjacent checks are in `$TMPDIR/c175b-adjacent/{commands.txt,results-final.tsv}`.
- In the additional importer coverage, `test_host_runner_signed_parity.py::test_signed_suite_products_match[binary_survival]` reproduced on base and current. Its byte assertion at `tests/support/host_runner_parity.py:97` differs only on wall-clock component timings in the receipt and nested summary. This inherited failure is absent from `KNOWN_FAILURES.md`. The full segmented suite and this inherited red remain merge-batch work.
