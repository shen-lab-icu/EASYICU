STATUS: DONE
Code commits: `933b700ece286ca099b7977aab5a82c678a14343`, `a9c54492029a0b981512ece672be209db94a0ea0`, and `011d5ddb83125bfcc2377ec88df53048f4053df8` (`release.log`: `release patch apply check: passed`).
Changed `src/easyicu/patient_filter.py` and `tests/core/test_demo_profile_dispatch.py`. PatientFilter owns schema dispatch because it also owns schema-specific reads; its public database identity and demo storage config stay intact.
Unsupported-source errors use an ASCII reason without changing the mask. MIMIC demo CSV filenames and identity columns follow their registered format; non-demo lookup is preserved.
All logs below are in `/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_demoprof/`; pytest logs include the guard self-check.
Failing first: `base.log` (`pytest exit 1`): both demo cohort cases, parent dispatch, and masked reason failed; every new case fails on base. Final test: `checks/tests_core_test_demo_profile_dispatch.py.log` (`pytest exit 0, 4 passed, 0 failed`).
Mutations, scratch copies only: `dispatch.log` (`pytest exit 1`): removing parent resolution breaks both demo cohort cases and the parent-loader assertion; `error.log` (`pytest exit 1`): removing ASCII reason fails the masked-cause assertion.
Additional adversarial mutations: `filenames.log` and `identity.log` (each `pytest exit 1`): removing uppercase CSV lookup or identity normalization breaks the MIMIC demo cohort test. No unresolved adversarial findings.
Release-line answer: yes. In `api/cohort.py:206`, the API preserves the explicit key, passed at `api/cohort.py:235` and `api/cohort.py:352`; `cohort_visualization.py:92` and `cohort_visualization.py:108` also pass it through. `webserver/dataio.py:1719` adapts the shipped demo keys before `webserver/dataio.py:2282`. Synthetic probe and clean patch application: `release.log` (`release patch apply check: passed`).
No manuscript gate was added or tightened, so corpus replay is not applicable. No tool descriptions were changed.
Lint: `ruff_check.log` (`ruff check exit 0`); `imports.log` (`lint-imports exit 0`). Full-file format check remains a baseline issue: `ruff_format.log` (`ruff format exit 1`) and `ruff_format_base.log` (`base ruff format exit 1`); reformatting the pre-existing file exceeds the unit scope.
NOTES | result
| --- | --- |
| (i) Plan | `PLAN_LOC.md` in private dir; `loc.log`: `fmtloc product: +25 -17, net 8; tests: 49`. |
| (ii) Stop gate | Product net LOC remained below the stop threshold (`loc.log`: `fmtloc product: +25 -17, net 8; tests: 49`). |
| (iii) Off-limits | No schema titles, Turn-1 surface, or concept catalog changed. |
| (iv) Broad suite | Each file is reported below; final-commit logs are HEAD-first. |
Per-file pytest results:
- `tests/core/test_demo_profile_dispatch.py`: `pytest exit 0, 4 passed, 0 failed` (`checks/tests_core_test_demo_profile_dispatch.py.log`).
- `tests/pi_engine/test_b3_replay_e2e.py`: `pytest exit 0, 10 passed, 0 failed` (`checks/tests_pi_engine_test_b3_replay_e2e.py.log`).
- `tests/pi_engine/test_c187_absence_semantics.py`: `pytest exit 0, 19 passed, 0 failed` (`checks/tests_pi_engine_test_c187_absence_semantics.py.log`).
- `tests/pi_engine/test_c195_definitions.py`: `pytest exit 0, 17 passed, 0 failed` (`checks/tests_pi_engine_test_c195_definitions.py.log`).
- `tests/pi_engine/test_c201_reporting.py`: `pytest exit 0, 4 passed, 0 failed` (`checks/tests_pi_engine_test_c201_reporting.py.log`).
- `tests/pi_engine/test_c204_snapshot_registry.py`: `pytest exit 0, 46 passed, 0 failed` (`checks/tests_pi_engine_test_c204_snapshot_registry.py.log`).
- `tests/pi_engine/test_c205_manifest_cache.py`: `pytest exit 0, 18 passed, 0 failed` (`checks/tests_pi_engine_test_c205_manifest_cache.py.log`).
- `tests/pi_engine/test_c210_source_config_resolution.py`: `pytest exit 0, 1 passed, 0 failed` (`checks/tests_pi_engine_test_c210_source_config_resolution.py.log`).
- `tests/pi_engine/test_g3_rule_element_review.py`: `pytest exit 0, 23 passed, 0 failed` (`checks/tests_pi_engine_test_g3_rule_element_review.py.log`).
- `tests/pi_engine/test_g3_rule_elements.py`: `pytest exit 0, 8 passed, 0 failed` (`checks/tests_pi_engine_test_g3_rule_elements.py.log`).
- `tests/pi_engine/test_g4_builder_options.py`: `pytest exit 0, 15 passed, 0 failed` (`checks/tests_pi_engine_test_g4_builder_options.py.log`).
- `tests/pi_engine/test_g4b_assessable_negative.py`: `pytest exit 0, 25 passed, 0 failed` (`checks/tests_pi_engine_test_g4b_assessable_negative.py.log`).
- `tests/pi_engine/test_g5_cohort_record.py`: `pytest exit 0, 19 passed, 0 failed` (`checks/tests_pi_engine_test_g5_cohort_record.py.log`).
- `tests/pi_engine/test_g6a2_skill_pointer.py`: `pytest exit 0, 24 passed, 0 failed` (`checks/tests_pi_engine_test_g6a2_skill_pointer.py.log`).
- `tests/pi_engine/test_im2_safeguards.py`: `pytest exit 0, 33 passed, 0 failed` (`checks/tests_pi_engine_test_im2_safeguards.py.log`).
- `tests/pi_engine/test_m4_copilot.py`: `pytest exit 0, 1 passed, 0 failed` (`checks/tests_pi_engine_test_m4_copilot.py.log`).
- `tests/pi_engine/test_pm1a_data.py`: `pytest exit 0, 19 passed, 0 failed` (`checks/tests_pi_engine_test_pm1a_data.py.log`).
- `tests/pi_engine/test_s732_m3win_window_guard.py`: `pytest exit 0, 8 passed, 0 failed` (`checks/tests_pi_engine_test_s732_m3win_window_guard.py.log`).
- `tests/pi_engine/test_s732_rvx3_replay_definitions.py`: `pytest exit 0, 9 passed, 0 failed` (`checks/tests_pi_engine_test_s732_rvx3_replay_definitions.py.log`).
- `tests/pi_engine/test_xr_replicate.py`: `pytest exit 0, 24 passed, 0 failed` (`checks/tests_pi_engine_test_xr_replicate.py.log`).
- `tests/core/test_api_cohort.py`: `pytest exit 0, 11 passed, 0 failed` (`checks/tests_core_test_api_cohort.py.log`).
- `tests/core/test_d2_storage_owner_decides_missing.py`: `pytest exit 0, 6 passed, 0 failed` (`checks/tests_core_test_d2_storage_owner_decides_missing.py.log`).
- `tests/core/test_patient_filter_correctness.py`: `pytest exit 0, 59 passed, 0 failed` (`checks/tests_core_test_patient_filter_correctness.py.log`).
- `tests/core/test_review_source_integrity.py`: `pytest exit 0, 19 passed, 0 failed` (`checks/tests_core_test_review_source_integrity.py.log`).
- `tests/core/test_storage_readers_validated.py`: `pytest exit 0, 14 passed, 0 failed` (`checks/tests_core_test_storage_readers_validated.py.log`).
- `tests/core/test_storage_seal_publication.py`: `pytest exit 0, 34 passed, 0 failed` (`checks/tests_core_test_storage_seal_publication.py.log`).
- `tests/core/test_the_patient_filter_counts_the_stays_each_criterion_excludes.py`: `pytest exit 0, 8 passed, 0 failed` (`checks/tests_core_test_the_patient_filter_counts_the_stays_each_criterion_excludes.py.log`).
- `tests/governance/test_static_architecture_policy.py`: `pytest exit 0, 2 passed, 0 failed` (`checks/tests_governance_test_static_architecture_policy.py.log`).
- `tests/governance/test_repository_hygiene.py`: `pytest exit 0, 5 passed, 0 failed` (`checks/tests_governance_test_repository_hygiene.py.log`).
- `tests/research_agent/core/test_package_dependency_directions.py`: `pytest exit 0, 7 passed, 0 failed` (`checks/tests_research_agent_core_test_package_dependency_directions.py.log`).
- `tests/pi_engine/test_t1_catalog_contract.py`: `pytest exit 0, 3 passed, 0 failed` (`checks/tests_pi_engine_test_t1_catalog_contract.py.log`).
