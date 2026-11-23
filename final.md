STATUS: DONE

## Fix and origin

- `src/easyicu/research_agent/reporting/manuscript_quality.py:145` ties `MANUSCRIPT_EMPTY_SENSITIVITY_CROSS_REFERENCE` to language that refers to a complete-case analysis result. The gate accepts a primary claim that names complete-case records and describes its robust variance estimator. Unsupported Writer cross-references still block with class `integrity`. The detector correction resolves the false positive before repair.
- `tests/research_agent/reporting/test_empty_sensitivity_cross_reference.py:39` expands a synthetic registered primary claim and checks both the claim alone and a Writer result reference beside it.
- Pre-existing at `e91fb89b4`. `43ccbc87225` introduced the population wording (`authority/model_contrast_scientific_claims.py:118` at that commit). `9f72929ba15` added the detector (`reporting/manuscript_quality.py:1767` at that commit). `64479883a4e` made it an integrity block (`reporting/manuscript_finding_classes.py:99` at that commit). Reclassifying the saved E2 excerpt with its bound markers at the last commit's parent and then at that commit yielded editorial and integrity, respectively.
- `e2g6rc3j/manuscript_audit_repair.json:446` records the final code. `tools/replay_manuscript_gates.py --audit-only` on the supplied archive reached its delivery stub. With the archived blocked candidate staged as the bound input, the tool reported this integrity code at `e91fb89b4` and `88c55c055` and cleared it with the patch. The export omits the run plan, successful steps, and evidence authority needed to verify full E2 delivery.

## Regression and mutation evidence

- Ran `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD ~/easyicu_dev9/venv311/bin/python -m pytest <file> -q --tb=short -p no:cacheprovider --basetemp=$TMPDIR/bt_<n>`, one file per command. The new file failed on both assertions at base (`bt_1`) and passed both tests after the fix (`bt_5`).
- Positive, `test_registered_primary_claim_can_name_complete_case_records` at line 40. Before the fix and with the old keyword co-occurrence predicate restored in a scratch module (`bt_6`), the no-findings assertion failed because the host claim was flagged.
- Negative, `test_writer_reference_to_missing_complete_case_results_is_blocking` at line 46. At base the exact-excerpts assertion failed because the host claim was also flagged. With the result-reference predicate disabled in a scratch module (`bt_7`), the same assertion failed because the Writer sentence was missing from the findings.
- Ruff passed for both Python files. Kernel membership was identical before and after (578 files). The sealed schema, binding and draft entry points, and C93 repair module have zero diff.

## Offline corpus comparison

- Accounted for all 83 manifest records. Replayed 69 attributed archives plus the candidate paths for 8 uncertain records. The remaining 6 records have no attributable archive.
- Ran `tools/replay_manuscript_gates.py --corpus <selection> --proof-root <archived-proofs> --scratch $TMPDIR --output <report>` at base and fixed, with `--compare <base-report>` on fixed. The private wrapper excluded run tables. The metadata-only base yielded zero deliveries.
- Attributed archives (69 archives). Passed 0→0, watermarked drafts 0→0, blocked 69→69, legacy-incompatible 0→0, Writer-required 0→0. Newly blocked 0, newly delivered 0. Target gate 3→2. All 20 other observed gate counts were stable.
- Uncertain candidates (8 archives). Passed 0→0, watermarked drafts 0→0, blocked 8→8, legacy-incompatible 0→0, Writer-required 0→0. Newly blocked 0, newly delivered 0. Target gate 0→0. All 13 other observed gate counts were stable.

## Adjacent test files

- All 41 adjacent files passed (802 tests passed). Same command template with basetemps indexed from `bt_101` in file order and `bt_150` for the replay tool. `tests/research_agent/reporting/test_` prefix and `.py` suffix omitted below. Values are passed-test counts.
- `post_binding_writer_recovery` used disjoint collected node selections from that single file and basetemps `bt_170` through `bt_181`.
- `a_citation_does_not_shield_an_orphaned_sentence` (15), `a_cohort_characteristics_keeps_its_own_facts` (6), `a_manuscript_repair_tells_the_writer_what_to_fix` (5), `a_repeated_or_valueless_sentence_is_flagged` (6)
- `a_restored_conclusion_states_every_primary_estimate` (12), `a_rule_outcome_fills_the_results_it_owns` (4), `a_stated_exclusion_is_not_part_of_the_adjustment_set` (4), `a_variable_name_reads_in_its_sentence` (15)
- `association_manuscript_reporting_contract` (10), `c31_manuscript_delivery` (10), `c42_prediction_evidence_refill` (5), `claim_placement_follows_plan_roles` (13)
- `descriptive_report_fact_reader_coordinates` (14), `descriptive_report_facts` (34), `editorial_critique_delivery` (17), `manuscript_baseline_coverage` (16)
- `manuscript_claim_policy` (107), `manuscript_editorial_draft_delivery` (6), `manuscript_policy_composition` (35), `manuscript_quality` (54)
- `manuscript_reader_coordinates` (8), `manuscript_sections` (39), `manuscript_surface` (8), `manuscript_truncation_and_baseline_host_fill` (9)
- `pdf_render` (9), `plan_driven_result_structure` (11), `plan_owned_manuscript_results` (3), `post_binding_writer_recovery` (208)
- `prediction_manuscript_reporting` (7), `publication_authority_limitations` (4), `registered_demo_manuscript_source` (3), `results_calls_each_declared_reader_table` (7)
- `structure_repair_keeps_claims_once_and_blocks_whole` (6), `the_survival_suite_states_its_landmark_cohort` (15), `u14_descriptive_manuscript_audit_and_repair` (4), `u32_pdf_language_and_source_name` (8)
- `u33_manuscript_completeness_and_dedup` (8), `u39_pdf_hygiene_and_table_one` (8), `writer_failure_recovery` (4), `writer_only_migration` (40)
- `replay_manuscript_gates` (5)
