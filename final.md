STATUS: STOP existing U25 assertion conflicts with the requested forward action for every blocking card

Changed `src/easyicu/webserver/pi_copilot/question_requirement_notes.py` and added `tests/webserver/copilot/test_s732c3_requirement_forward_actions.py`.
The projection prioritizes capability-gap decisions over default handling when both kinds occur. If no ordinary action applies, it offers the existing non-waiving plan-revision prefill, including for exposure choices with no arrangement offer and unknown requirement kinds. No JS edits or new copy/vocabulary entries are needed; existing bilingual `regenerate_plan` copy is reused.

Artifact replay: loaded the saved plans and reviews through `_load_question_requirements` (including plan-digest binding), `build_research_workflow_snapshot`, `_enrich_plan_review`, and the arrangement projection. The actual StudyContext was unavailable, so replay used a complete synthetic study with no data source; roster/configuration-dependent offers may differ with the original context. The scientific review's `approval_allowed` alone is not the checkpoint approval. Both checkpoints block approval.

| Study / artifact | Gate | Approvable | RC2 card before (task report) | Current projected options |
| --- | --- | --- | --- | --- |
| M1 RC2 | `question_requirement_not_covered` | no | none | `adopt_default_record_limitation`, `regenerate_plan` |
| H1 RC2 | `question_requirement_not_covered` | no | none | `regenerate_plan`; `ROSTER_ARRANGEMENT_CHOICE`: `analyse_both`, `primary_and_secondary`, `use_first_only`, `use_second_only` |
| M1 run0 | `question_requirement_not_covered` | no | not captured | `adopt_default_record_limitation`, `regenerate_plan`; roster options as above |
| M1 run1 | `question_requirement_not_covered` | no | not captured | `adopt_default_record_limitation`, `regenerate_plan` |
| H1 run0 | `plan_scientific_changes_required`, `question_requirement_not_covered` | no | not captured | `adopt_default_record_limitation`, `regenerate_plan`; roster options as above; `SCIENTIFIC_CAPABILITY_NOT_REPORTABLE`: `downgrade_to_analysis_results_only`, `regenerate_with_registered_capability` |
| H1 run1 | `question_requirement_not_covered` | no | not captured | `adopt_default_record_limitation`, `regenerate_plan` |

On the parent commit, the RC2 replay already offered M1's listed requirement options and H1's roster options; H1's requirement projection had no forward decision. In H1 run0 the synthetic-context workflow selects `agent_plan_configuration_required`; the unsealed survival-owner finding is not emitted as a separate card in that state. When that finding is projected as a blocker, its options are `supply_survival_landmark_coordinates` and `use_alternative_outcome_design`, as verified by the synthetic regression and U37.

Failing-first: every new synthetic test failed against the parent projection and passed after the change. Before/after logs are in the designated private scratch directory as `s732c3_before.log` and `s732c3_after.log`.

Commands (each used `PYTHONPATH=$PWD/src:$PWD` and the specified interpreter):
- `python -m pytest -q --tb=no tests/webserver/copilot/test_s732c3_requirement_forward_actions.py --basetemp=$TMPDIR/bt_s732c3_before_final` — all failed before.
- `python -m pytest -q --tb=no tests/webserver/copilot/test_s732c3_requirement_forward_actions.py --basetemp=$TMPDIR/bt_s732c3_after_final` — all passed after.
- `python -m pytest -q tests/webserver/copilot/test_u37_capability_gap_and_arrangement_cards.py --basetemp=$TMPDIR/bt_s732c3_u37` — passed.
- `python -m pytest -q tests/webserver/copilot/test_u25_question_requirement_card_and_decision.py --basetemp=$TMPDIR/bt_s732c3_u25` — failed: its existing unknown-kind test explicitly requires no forward decision and no rendered decision button. The unit prohibits editing existing tests, while the user requires every blocking card to offer a typed forward action. Resolving that contradiction requires changing the old assertion or narrowing the requested invariant.
- `git diff --check` — passed.

No patient-level data were read, no network access was used, and no ratchets or JS files were changed. The artifact directories were pre-existing and remain untracked.
