STATUS: DONE

## Root causes and changes

- Defect 1. The base figure projection passed captions through a general label resolver (`src/easyicu/research_agent/reporting/manuscript_figures.py:368`). The registered label path had no derived-flag qualification. The resolver now combines binary metadata with `ConceptDescriptor.derived_from_concepts` (`src/easyicu/research_agent/schema.py:522`) or the concept dictionary's `concepts` and `outcome_type` (`src/easyicu/data/concept-dict.json:22179`, `:22184`). `manuscript_labels.py` qualifies Methods prose, captions and table labels. `bound_variable_display.py` and `missingness_measurement_figure_executor.py` qualify tick labels as recorded flag status.
- `manuscript_method_facts.py` binds the component and baseline policy from the verified context's `missingness_semantics` or `clinical_definition.ascertainment_limitations` (`src/easyicu/research_agent/schema.py:584`, `src/easyicu/research_agent/research_context/clinical_definition.py:28`). Missing or partial handling yields `derived_flag_missing_component_handling_unregistered`. `manuscript_finding_classes.py` and `manuscript_surface.py` register its editorial delivery and researcher instruction. Free-text policies with numeric literals require typed numeric authority.
- Defect 2. The base scanner graded verb patterns against evidence-linked effects (`src/easyicu/research_agent/review/causal_audit.py:448` at base). `causal_audit.py` now emits typed, local repairs for unsupported mechanism language and confounding claims about clustered variance. `write_phase.py` applies them after STRICT evidence and numeric screening. A verified cluster-robust plan contributes a source-bound sentence about within-patient dependence, uncertainty and confounding (`src/easyicu/research_agent/reporting/manuscript_method_facts.py:507`).

## Tests and mutation proof

- Used `~/easyicu_dev9/venv311/bin/python -m pytest -q --tb=no --basetemp="$TMPDIR/bt_<n>" <one-file>` with the mandated `PYTHONPATH`. The module graph command included `-m ""`. The new `tests/research_agent/reporting/test_c129_recorded_flags_and_estimand.py` had 7 failures against the base and 7 passes after the patch.
- Governance passed for `test_static_architecture_policy.py`, `test_research_agent_module_graph.py`, `test_repository_hygiene.py`, `test_arch_measure.py`, `test_package_dependency_directions.py` and `test_execution_kernel_identity.py`. Ruff passed on touched Python files. The before/after kernel manifests have the same 578 paths. Both protected write-stage function lengths match the base.
- All adjacent files passed in the final segmented run. Results are recorded per file in private scratch under `$TMPDIR/adjacent-final-results.txt`, `$TMPDIR/adjacent-figure-results.txt` and `$TMPDIR/adjacent-ownership-results.txt`. The initial adjacent pass exposed a transient `test_u40_combined_e2_shape_all_attempts_rejected_converges_to_draft_with_open_items` failure. The selection passed on both base and tip in isolation, and the full U40 file passed in the final run.

| New test line | Guard removed in scratch | Red assertion | Restored |
|---|---|---|---|
| `test_c129_recorded_flags_and_estimand.py:67` | Recorded display projection, registered policy lookup, and missingness tick status qualifier, in separate mutations | `projected.count(...) == 2`, `POLICY.rstrip(".") in bound`, `figure_labels[VARIABLE] == "Recorded Syndrome X flag status"` | Pass |
| `:97` | Emit the missing-policy open item | `[item.code for item in feedback] == [OPEN_ITEM]` | Pass |
| `:115` | Require a derived flag for policy binding | `_method_projection(METHODS, observed) == (METHODS, ())` | Pass |
| `:124` | Find speculative mechanism clauses | Typed `untested_mechanism_explanation` finding | Pass |
| `:136` | Restrict mechanism repair to descriptive and association designs | `_repair(source, family="causal_inference") == (source, ())` | Pass |
| `:142` | Find clustering overclaims and bind the registered variance explanation, in separate mutations | Typed clustering finding and `CORRECT.rstrip(".") in bound` | Pass |
| `:166` | Preserve an explicitly negated confounding claim | `_repair(correct + explicit_denial) == (correct + explicit_denial, ())` | Pass |

## Offline corpus replay

Replayed `artifacts/corpus/corpus.json` with `tools/replay_manuscript_gates.py` and `tools/calibrate_manuscript_replay.py`, `--explain`, the supplied `--proof-root`, `--scratch "$TMPDIR"`, `--output` into private scratch, and `--compare` against each pre-change report. The tool selected about 20 resolvable records from `corpus83`, about 20 of which reached adjudication. Selection is limited to mapped prior deliveries and records marked for draft recovery. Same-tip calibration succeeded. `replay_llm_call_required` is treated as a replay limit.

| Check | Base | Tip | Per-record comparison |
|---|---|---|---|
| Blocked | ~20 | ~20 | No newly blocked records |
| Passed and draft deliveries | Suppressed | Suppressed | No newly passed records or drafts and no lost deliveries |
| `MANUSCRIPT_REGISTERED_LABEL_LEAK` | Suppressed | Suppressed | Identical |
| `MANUSCRIPT_PRIMARY_RESULT_COVERAGE_INCOMPLETE` | Suppressed | Suppressed | Identical |
| `MANUSCRIPT_UNVERIFIED_EVIDENCE` | Suppressed | Suppressed | Identical |
| `MANUSCRIPT_METHOD_RECORD_CONTRADICTION` | Suppressed | Suppressed | Identical |

## C99 and C100 coverage

- C99 covers registered primary aims in the Abstract and Conclusion (`src/easyicu/research_agent/reporting/manuscript_answer_coverage.py:234`). Its timing projection binds aggregate findings and can open a handling item (`:342`, `:480`). It relies on a single registered `handling_rule` field (`:297`), so the base does not independently require separate early-death, discharge and mortality follow-up rules.
- C100's caption describes the observed, unadjusted comparison (`src/easyicu/research_agent/execution/runners/exposure_outcome_distribution_render.py:1161`). Saved legacy contrast captions use the equivalent reader projection (`src/easyicu/research_agent/reporting/manuscript_figures.py:351`). C100 tests cover label projection, category definitions, figure order and deduplication (`tests/research_agent/reporting/test_c100_reader_hygiene.py:20`, `:72`, `:90`, `:129`).
- The reviewed RC3k archive could not be matched to the supplied corpus, so the E1 manuscript's exact labels and timing text could only be assessed from the supplied review. Full-suite verification remains with the merge-batch owner under the unit's per-file test restriction.
