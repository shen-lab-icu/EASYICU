STATUS: DONE

## Diagnosis and changes

With the original tests, every scoped case passed at `91f95e9af` and the reported failures reproduced at `7e2479fe1`. Each introducing commit below failed its affected cases with the same test expectations that passed on its parent. Each failure came from a test pinned to an earlier contract.

| Changed file under `tests/research_agent/planning/` | Affected test | Introducing commit | Intentional change and updated expectation |
| --- | --- | --- | --- |
| `test_deliverable_acceptance.py` | `test_unsplit_pdf_clause_gets_named_stop` (article, both languages) | `9ca657629` | C13 judges each clause independently. Article review credits the PDF owner and names the unresolved clinical clause. Both tiers still block approval and Writer handoff. |
| `test_governed_plan_repair.py` | `test_host_delivery_depends_on_the_current_plan_owner` (owner present, both languages) | `9ca657629` | C13 requires typed sensitivity ownership. The fixture declares the replay product and its complete-case specification. |
| `test_governed_plan_repair.py` | `test_generic_deliverables_use_their_typed_owners` (both languages) | `9ca657629` | The sensitivity fixture supplies the typed replay contract. The test still checks the exact owner of each requested deliverable. |
| `test_governed_plan_repair.py` | `test_review_rechecks_a_removed_host_deliverable_owner` | `9ca657629` | The starting plan has typed sensitivity ownership. Removing the step still blocks approval even though its robustness specification remains in the plan. |
| `test_plan_scientific_review.py` | `test_controlled_ordered_analysis_counts_both_typed_outcomes` | `d381f3bc6` | C10 credits both outcomes when the ordered adapter can bind to the primary model. The fixture now declares ordinal exposure coding and a supported logistic estimator. |
| `test_step_materialization_feedback_names_the_allowed_fields.py` | `test_forbidden_scope_shapes_keep_their_recorded_diagnostics` (all variants) | `252408063` | The retry renderer intentionally redacts rejected input values. The test checks the complete redacted message and the structured field and error type. |
| `test_typed_question_requirement_shadow.py` | `test_same_18_parts_with_scripted_intake` | `a73167af4` | U37 leaves atomic non-methods quotes in the ordinary judgment path. External-validation prose provides an attestation, so the test drops its prose-coverage disagreement expectation and keeps the other checks. |

The intermediate C12/C13 merge `382129828` failed test collection. The C13 topic commit and the resolved integration at `d898f980a` both reproduced the delivery and sensitivity-owner failures. The detached bisect worktree was removed.

## Verification

Bisect probes used the same interpreter and environment with `-k` selecting the indicated test functions, one file per command. The updated full-file checks used this command with each path below and a distinct `run`.

```bash
export PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD"
export PYTHONDONTWRITEBYTECODE=1
"$HOME/easyicu_dev9/venv311/bin/python" -m pytest -q --tb=short --show-capture=no -p no:cacheprovider \
  "$test_file" --basetemp="$TMPDIR/bt_$run"
```

- PASS `tests/research_agent/planning/test_deliverable_acceptance.py`
- PASS `tests/research_agent/planning/test_governed_plan_repair.py`
- PASS `tests/research_agent/planning/test_plan_scientific_review.py`
- PASS `tests/research_agent/planning/test_step_materialization_feedback_names_the_allowed_fields.py`
- PASS `tests/research_agent/planning/test_typed_question_requirement_shadow.py`
- PASS `tests/governance/test_arch_measure.py`
- PASS `tests/governance/test_research_agent_module_graph.py`
- PASS `git diff --check`
