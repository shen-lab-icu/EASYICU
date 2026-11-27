STATUS: STOP verified public demo unavailable; successful-build performance work and demo proof remain
HUNKS: `src/easyicu/pi_engine/tools_data.py` `_run_build_table` preflight; `tests/pi_engine/test_s732_bt1_preflight.py` synthetic contract.
Log root: `/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_bt1`. Plan: `/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_bt1/PLAN_LOC.md`.
Preflight rejects unambiguously unmapped ordinary dictionary leaves before stay selection; uncertain, event, special and pinned producers defer to execution.
Failing-first base: `base_test_latest.log` (`exit 1`, `assert not calls`); head: `import_final/27.log` (`exit 0`).
Mutations: `mutation_unmapped_latest.log` (`exit 1`, `assert not calls`); `mutation_event_latest.log` (`exit 1`, `assert result.status == "ok"`); `mutation_unknown_latest.log` (`exit 1`, `AttributeError`).
Synthetic cProfile, per-phase and RSS: `profile_base_verified.log`, `profile_head_verified.log`, `profile_stats_verified.log` (each `exit 0`); extraction is stubbed, so these do not establish demo performance.
Standard corpus replay: `replay_base_latest.log`, `replay_head_latest.log`, `replay_compare_latest.log` (each `exit 0`): 17 eligible, 0 newly blocked, deliveries 0 to 0.
Turn-1: `turn1_base_latest.log`, `turn1_head_latest.log` (each `exit 0`): system 27382 bytes, catalog 87220 bytes on both; descriptions match, delta 0 bytes.
Checks: `ruff_latest.log`, `lint_imports_latest.log`, `direction_latest.log`, `governance_latest.log` (each `exit 0`).
BACKLOG_EXIT: obtain verified public demo; measure request digests, median timing and peak RSS; implement and validate a safe successful-build cost reduction. `demo_readiness_latest.log` (`exit 0`) reports raw sources unready.
Adversarial pass: source-mapped, callback, event and unknown capability cases build; the ordinary unmapped case fails before loading. Criterion and composite availability remain deferred.

| NOTES | Evidence |
| --- | --- |
| (i) plan first | `PLAN_LOC.md`; product formatted nonblank delta 45 and tests 66, `fmtloc_latest.log` (`exit 0`). |
| (ii) stop gate | Unit explicitly waives the 90% product stop. |
| (iii) off-limits | No off-limits tracked surface edited. |
| (iv) broad suite last | Each importer below ran separately with `timeout 900`, guard self-check and private basetemp; logs quote `exit 0`. |

| Test file | Result | Log |
| --- | --- | --- |
| tests/conformance/test_conformance_concepts.py | 8 passed, 0 failed; `exit 0` | import_final/01.log |
| tests/conformance/test_conformance_core.py | 31 passed, 0 failed; `exit 0` | import_final/02.log |
| tests/conformance/test_conformance_sepsis_sofa_vent_vaso.py | 13 passed, 1 warning, 0 failed; `exit 0` | import_final/03.log |
| tests/core/test_definition_versions_pinning.py | 16 passed, 0 failed; `exit 0` | import_final/04.log |
| tests/pi_engine/test_b3_replay_e2e.py | 10 passed, 0 failed; `exit 0` | import_final/05.log |
| tests/pi_engine/test_c187_absence_semantics.py | 19 passed, 0 failed; `exit 0` | import_final/06.log |
| tests/pi_engine/test_c195_definitions.py | 19 passed, 0 failed; `exit 0` | import_final/07.log |
| tests/pi_engine/test_c201_reporting.py | 4 passed, 0 failed; `exit 0` | import_final/08.log |
| tests/pi_engine/test_c204_snapshot_registry.py | 46 passed, 0 failed; `exit 0` | import_final/09.log |
| tests/pi_engine/test_c205_manifest_cache.py | 18 passed, 0 failed; `exit 0` | import_final/10.log |
| tests/pi_engine/test_c210_source_config_resolution.py | 1 passed, 0 failed; `exit 0` | import_final/11.log |
| tests/pi_engine/test_demo_profile_pi_dispatch.py | 3 passed, 0 failed; `exit 0` | import_final/12.log |
| tests/pi_engine/test_g3_rule_element_review.py | 25 passed, 0 failed; `exit 0` | import_final/13.log |
| tests/pi_engine/test_g3_rule_elements.py | 8 passed, 0 failed; `exit 0` | import_final/14.log |
| tests/pi_engine/test_g4_builder_options.py | 15 passed, 0 failed; `exit 0` | import_final/15.log |
| tests/pi_engine/test_g4b_assessable_negative.py | 25 passed, 0 failed; `exit 0` | import_final/16.log |
| tests/pi_engine/test_g5_cohort_record.py | 19 passed, 0 failed; `exit 0` | import_final/17.log |
| tests/pi_engine/test_g6a2_skill_pointer.py | 24 passed, 0 failed; `exit 0` | import_final/18.log |
| tests/pi_engine/test_im2_safeguards.py | 33 passed, 0 failed; `exit 0` | import_final/19.log |
| tests/pi_engine/test_m4_copilot.py | 7 passed, 0 failed; `exit 0` | import_final/20.log |
| tests/pi_engine/test_m4_registry.py | 4 passed, 0 failed; `exit 0` | import_final/21.log |
| tests/pi_engine/test_ntte_ccw.py | 11 passed, 0 failed; `exit 0` | import_final/22.log |
| tests/pi_engine/test_ntte_msm.py | 10 passed, 0 failed; `exit 0` | import_final/23.log |
| tests/pi_engine/test_overdecline_stay_outcome.py | 20 passed, 0 failed; `exit 0` | import_final/24.log |
| tests/pi_engine/test_pm1a_data.py | 25 passed, 1 xfailed, 0 failed; `exit 0` | import_final/25.log |
| tests/pi_engine/test_s732_advisories.py | 23 passed, 0 failed; `exit 0` | import_final/26.log |
| tests/pi_engine/test_s732_bt1_preflight.py | 1 passed, 0 failed; `exit 0` | import_final/27.log |
| tests/pi_engine/test_s732_lm1_landmark_guards.py | 15 passed, 0 failed; `exit 0` | import_final/28.log |
| tests/pi_engine/test_s732_m3win_window_guard.py | 8 passed, 0 failed; `exit 0` | import_final/29.log |
| tests/pi_engine/test_s732_rvx1_defaults.py | 7 passed, 0 failed; `exit 0` | import_final/30.log |
| tests/pi_engine/test_s732_rvx3_replay_definitions.py | 9 passed, 0 failed; `exit 0` | import_final/31.log |
| tests/pi_engine/test_s732_rvx3c_frozen_replication.py | 7 passed, 0 failed; `exit 0` | import_final/32.log |
| tests/pi_engine/test_srclabel_demo_binding.py | 8 passed, 0 failed; `exit 0` | import_final/33.log |
| tests/pi_engine/test_srclabel_review_regressions.py | 13 passed, 0 failed; `exit 0` | import_final/34.log |
| tests/pi_engine/test_xr_replicate.py | 24 passed, 0 failed; `exit 0` | import_final/35.log |
