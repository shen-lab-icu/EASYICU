STATUS: DONE
HUNKS: `src/easyicu/pi_engine/tools_data.py` `_terminal_series` and `_run_build_table` (lane B).
Per-build reuse retains the terminal loader result only for the same default column and fixed source/cohort; bt1 preflight remains. New synthetic test: `tests/pi_engine/test_s732_bt2_reuse.py`.
Logs below are under `/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_bt2`; each ends with the quoted exit line.
Demo: `readiness_final.log` (`exit 0`) verifies prepared raw and Parquet; `demo_preflight_final.log` (`command exit 0`) confirms `pe_column_unavailable`, unmapped payload shape and no loader.
Performance: `perf_final/summary.log` (`command exit 0`) gives each base/head table digest, median wall and median peak RSS; per-phase profiles and `/usr/bin/time -v` output are the adjacent case logs. Digests match for every request; case 1 exercises reuse.
Failing first: `mutation_base_final.log` (`pytest exit 1`), test `test_terminal_reuse_is_exact_and_run_local`, `assert len(calls) == expected + 1`.
Mutation proof for that test: `mutation_disabled_final.log` (`pytest exit 1`, same call-count assertion); `mutation_options_final.log` (`pytest exit 1`, call-count assertion); `mutation_key_final.log` (`pytest exit 1`, status assertion); `mutation_version_final.log` and `mutation_window_final.log` (`pytest exit 1`, call-count assertion). Removed guards: reuse, default options, concept identity, version pin, and window respectively.
Corpus: `replay_base_final.log`, `replay_head_final.log`, `replay_compare_final.log` (`exit 0`): standard replay, 17 entries, 0 newly blocked, 0 to 0 deliveries; no newly blocked manuscript.
Turn-1: `turn1_base_final.log`, `turn1_head_final.log` (`command exit 0`): system 27382 bytes and catalog 87220 bytes on each, descriptions match; growth 0 bytes.
Checks: `governance_final.log`, `direction_final.log`, `ruff_final.log`, `lint_final.log` (`exit 0`).
Adversarial pass: the key, options, version and window mutation probes reject incorrect reuse, and repeated synthetic builds each load independently.
BACKLOG_EXIT: profile remaining terminal clipping and mortality work (`perf_final/base_1_1.log`, `command exit 0`).
Deviation: an initial recursive search inadvertently entered `tools/evo`; subsequent searches excluded that directory.
| NOTES | Evidence |
| --- | --- |
| (i) Plan | `PLAN_LOC.md`; `fmtloc_final.log` (`command exit 0`): product net 59, tests 142. Test cut list: consolidate bt1/bt2 fixture and assertions after lead authorizes editing the earlier test. |
| (ii) Stop gate | The unit waives the product 90% stop; test overage is reported per the amendment. |
| (iii) Scope | No off-limits product surface was edited. |
| (iv) Broad suite | Each file below ran separately with the guard self-check, `timeout 900`, `-m ""`, and private basetemp; `suite_summary_final.log` ends `exit 0`. |
| Test file | Result; individual log |
| --- | --- |
| `tests/conformance/test_conformance_concepts.py` | 8 passed, 0 failed; `import_final/1.log` (`pytest exit 0`) |
| `tests/conformance/test_conformance_core.py` | 31 passed, 0 failed; `import_final/2.log` (`pytest exit 0`) |
| `tests/conformance/test_conformance_sepsis_sofa_vent_vaso.py` | 13 passed, 0 failed; `import_final/3.log` (`pytest exit 0`) |
| `tests/core/test_definition_versions_pinning.py` | 16 passed, 0 failed; `import_final/4.log` (`pytest exit 0`) |
| `tests/pi_engine/test_b3_replay_e2e.py` | 10 passed, 0 failed; `import_final/5.log` (`pytest exit 0`) |
| `tests/pi_engine/test_c187_absence_semantics.py` | 19 passed, 0 failed; `import_final/6.log` (`pytest exit 0`) |
| `tests/pi_engine/test_c195_definitions.py` | 19 passed, 0 failed; `import_final/7.log` (`pytest exit 0`) |
| `tests/pi_engine/test_c201_reporting.py` | 4 passed, 0 failed; `import_final/8.log` (`pytest exit 0`) |
| `tests/pi_engine/test_c204_snapshot_registry.py` | 46 passed, 0 failed; `import_final/9.log` (`pytest exit 0`) |
| `tests/pi_engine/test_c205_manifest_cache.py` | 18 passed, 0 failed; `import_final/10.log` (`pytest exit 0`) |
| `tests/pi_engine/test_c210_source_config_resolution.py` | 1 passed, 0 failed; `import_final/11.log` (`pytest exit 0`) |
| `tests/pi_engine/test_demo_profile_pi_dispatch.py` | 3 passed, 0 failed; `import_final/12.log` (`pytest exit 0`) |
| `tests/pi_engine/test_g3_rule_element_review.py` | 25 passed, 0 failed; `import_final/13.log` (`pytest exit 0`) |
| `tests/pi_engine/test_g3_rule_elements.py` | 8 passed, 0 failed; `import_final/14.log` (`pytest exit 0`) |
| `tests/pi_engine/test_g4_builder_options.py` | 15 passed, 0 failed; `import_final/15.log` (`pytest exit 0`) |
| `tests/pi_engine/test_g4b_assessable_negative.py` | 25 passed, 0 failed; `import_final/16.log` (`pytest exit 0`) |
| `tests/pi_engine/test_g5_cohort_record.py` | 19 passed, 0 failed; `import_final/17.log` (`pytest exit 0`) |
| `tests/pi_engine/test_g6a2_skill_pointer.py` | 24 passed, 0 failed; `import_final/18.log` (`pytest exit 0`) |
| `tests/pi_engine/test_im2_safeguards.py` | 33 passed, 0 failed; `import_final/19.log` (`pytest exit 0`) |
| `tests/pi_engine/test_m4_copilot.py` | 7 passed, 0 failed; `import_final/20.log` (`pytest exit 0`) |
| `tests/pi_engine/test_m4_registry.py` | 4 passed, 0 failed; `import_final/21.log` (`pytest exit 0`) |
| `tests/pi_engine/test_ntte_ccw.py` | 11 passed, 0 failed; `import_final/22.log` (`pytest exit 0`) |
| `tests/pi_engine/test_ntte_msm.py` | 10 passed, 0 failed; `import_final/23.log` (`pytest exit 0`) |
| `tests/pi_engine/test_overdecline_stay_outcome.py` | 20 passed, 0 failed; `import_final/24.log` (`pytest exit 0`) |
| `tests/pi_engine/test_pm1a_data.py` | 25 passed, 0 failed, 1 xfailed; `import_final/25.log` (`pytest exit 0`) |
| `tests/pi_engine/test_s732_advisories.py` | 23 passed, 0 failed; `import_final/26.log` (`pytest exit 0`) |
| `tests/pi_engine/test_s732_bt1_preflight.py` | 1 passed, 0 failed; `import_final/27.log` (`pytest exit 0`) |
| `tests/pi_engine/test_s732_lm1_landmark_guards.py` | 15 passed, 0 failed; `import_final/28.log` (`pytest exit 0`) |
| `tests/pi_engine/test_s732_m3win_window_guard.py` | 8 passed, 0 failed; `import_final/29.log` (`pytest exit 0`) |
| `tests/pi_engine/test_s732_rvx1_defaults.py` | 7 passed, 0 failed; `import_final/30.log` (`pytest exit 0`) |
| `tests/pi_engine/test_s732_rvx3_replay_definitions.py` | 9 passed, 0 failed; `import_final/31.log` (`pytest exit 0`) |
| `tests/pi_engine/test_s732_rvx3c_frozen_replication.py` | 7 passed, 0 failed; `import_final/32.log` (`pytest exit 0`) |
| `tests/pi_engine/test_srclabel_demo_binding.py` | 8 passed, 0 failed; `import_final/33.log` (`pytest exit 0`) |
| `tests/pi_engine/test_srclabel_review_regressions.py` | 13 passed, 0 failed; `import_final/34.log` (`pytest exit 0`) |
| `tests/pi_engine/test_xr_replicate.py` | 24 passed, 0 failed; `import_final/35.log` (`pytest exit 0`) |
| `tests/pi_engine/test_s732_bt2_reuse.py` | 1 passed, 0 failed; `import_final/36.log` (`pytest exit 0`) |
