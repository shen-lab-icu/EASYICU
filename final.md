STATUS: DONE

## Changes and live probe

- `execution/runners/landmark_spline_robustness_executor.py:686` resolves the covariate name from the digest-bound plan/context display owner. The specification label and notes use that name, with generic covariate wording when it resolves to a raw key. Evidence, specification and contrast IDs retain their values.
- `execution/runners/robustness_figure_executor.py:1149` and `figures/robustness.py:336` use the declared `spec_label` in forest and matrix coverage row labels. The existing grid already prefers `spec_label`. Older matrices without a display label retain their legacy text.
- `reporting/manuscript_figures.py:388` reassembles wrapped text in a typed data-quality y-tick within a single Matplotlib text group. The audit receives the full registered name and optional dagger. The existing gate catches bare codes and untyped fragments.
- Digest-verified historical `data_quality.svg` clears the `death` finding on both wrapped ticks. Historical `robustness_plot.svg` still triggers `age` on the raw text. Replacing the extracted prefix with `Age at admission` clears it. The producer regression verifies `Age at admission: RCS instead of linear adjustment`. The SVGs were opened read-only.
- `execution_kernel_relative_paths` returned identical membership before and after, with 578 paths. The kernel identity test passed.

## Offline corpus replay

`PY=~/easyicu_dev9/venv311/bin/python`, `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD`.
`CORPUS=~/workspace/claude-ws/_wt/s732c50/w/artifacts/corpus/corpus.json`.
`PROOFS=~/workspace/claude-ws/_data/v6_97f508c6/s732h2/tmp_c50cal/proofs`.

- Base and patched calibration passed with `$PY tools/calibrate_manuscript_replay.py --corpus "$CORPUS" --proof-root "$PROOFS" --scratch "$TMPDIR" --output "$TMPDIR/c75-<phase>.json" --explain --diagnostics "$TMPDIR/c75-<phase>-diagnostics.json" --compare replay_baseline.json`.
- Final independent replay passed with `$PY tools/replay_manuscript_gates.py --corpus "$CORPUS" --proof-root "$PROOFS" --scratch "$TMPDIR" --output "$TMPDIR/c75-final-gates.json" --explain --compare "$TMPDIR/c75-base.json"`. The touched gate is `MANUSCRIPT_REGISTERED_LABEL_LEAK` on figure text.
- 0 newly blocked against base. Per-record leak reason counts did not rise. Delivered outcomes were identical per record.

| Anonymous corpus record ordinals | Archived reference | Base | Patched |
|---|---:|---:|---:|
| 1, 2, 7, 8, 10, 16, 17 | 0 | 0 | 0 |
| 3, 5, 9, 11, 12, 13, 14, 15 | 1 | 1 | 1 |
| 4, 6 | 1 | 0 | 0 |

## Failing first and scratch mutations

The new tests failed on the base at the spec-label, forest text, coverage tick, and typed tick-audit assertions. All passed with the patch. Each scratch mutation below failed at the indicated assertion.

| Test and case | Guard removed | Failing assertion |
|---|---|---|
| `test_landmark_spline_robustness_reader_labels.py`, registered name | Bound target label passed to projector | `spec_label` equals registered name plus RCS wording |
| Same file, raw label | Raw-key rejection before generic fallback | `spec_label` equals generic covariate label plus RCS wording |
| Same file, both cases | Notes use reader name or generic subject | Notes start with expected reader wording |
| `test_robustness_specification_display_labels.py`, forest | Forest reads `spec_label` | Both registered labels appear in SVG |
| Same file, coverage | Matrix coverage carries `spec_label` | Displayed ticks equal declared labels |
| `test_c75_data_quality_tick_labels.py`, wrapped ticks | Typed tick reassembly | Audit of the typed ticks returns no findings |
| Same file, raw controls | Registered variable-token stop removed separately for `charlson_mean`, `sofa2_liver_max`, `death`, `death_time_hours`, and `age` | Each named code independently produces a blocking `MANUSCRIPT_REGISTERED_LABEL_LEAK` |
| Same file, category control | Raw category-coordinate stop | `adm=med` produces a blocking `MANUSCRIPT_REGISTERED_LABEL_LEAK` |

## Tests

One file per `$PY -m pytest -q -p no:cacheprovider --tb=short --show-capture=no --basetemp="$TMPDIR/bt_<n>" <file>`. Module graph also used `-m ""`.
- `tests/research_agent/execution/` passed. `test_ipw_missing_robustness_replay.py` `test_landmark_spline_robustness_reader_labels.py` `test_locked_cohort_robustness_replay_e2e.py` `test_runtime_robustness_panel.py`
- `tests/research_agent/figures/` passed. `test_c16_reader_figure_layout.py` `test_other_executors_long_label_visual_qa.py` `test_robustness_figure_evidences_every_parent_it_reads.py` `test_robustness_figure_executor.py` `test_robustness_figure_reads_its_own_producers_grid.py` `test_robustness_specification_display_labels.py` `test_u39_forest_axis_limits.py`
- `tests/research_agent/authority/` passed. `test_current_case_scientific_runtime_authority.py` `test_execution_kernel_identity.py` `test_model_contrast_scientific_claims.py` `test_robustness_display_authority.py`
- `tests/research_agent/reporting/` passed. `test_c11_reader_rendering_regressions.py` `test_c16_reader_labels.py` `test_c23_paper_language_concept_labels.py` `test_c31_manuscript_delivery.py` `test_c38_reader_label_surfaces.py` `test_c75_data_quality_tick_labels.py` `test_cohort_and_diagnostic_facts_c68.py` `test_editorial_critique_delivery.py` `test_manuscript_figures.py` `test_manuscript_finding_classes.py` `test_manuscript_reader_assembly.py` `test_prediction_manuscript_reporting.py` `test_reporting_write_phase_boundary.py` `test_revision_figures.py` `test_u32_pdf_language_and_source_name.py` `test_u33_manuscript_completeness_and_dedup.py` `test_u39_pdf_hygiene_and_table_one.py`
- `tests/research_agent/core/` passed. `test_package_dependency_directions.py`
- `tests/governance/` passed. `test_arch_measure.py` `test_repository_hygiene.py` `test_research_agent_module_graph.py` `test_static_architecture_policy.py`
- `ruff check --no-cache` passed on touched Python files. `git diff --check` passed.
- `tests/governance/test_figure2_versioned_ci.py::test_current_manifest_is_engineering_only_and_covers_delegated_owners` reports the pre-existing Figure 2 scorer tree digest mismatch. The full segmented suite is outside the unit's allowed pytest scope.
