STATUS: DONE

## Where the outcome was lost

The saved E3 review and context retained ICU length of stay. The final plan bound it to the ordered-stratified runner, and the writer digest carried its authorized continuous-outcome result block. Results in the draft, bound manuscript, and reader copy omitted it. A separate synthetic reproduction showed that a trend step with an unbound parent could also receive false planning credit.

## What changed

- `planning/scientific_review.py` and `planning/outcome_requirements.py` bind each requested outcome to executable owners. Ordered-stratified coverage uses the runner's own spec. Unowned outcomes become typed gaps. Confirmed omissions remain partial; analysis-only acceptance uses the existing delivery tier.
- `planning/question_requirements.py`, `planning/approval_stops.py`, `orchestration/workflow.py`, and `orchestration/scientific_plan_review_gate.py` bind scope to the exact plan and project it into the existing confirm, analysis-only, and revise actions. `pi_copilot/question_requirement_notes.py` keeps confirmed omissions visible without offering their decision again.
- `reporting/plan_review_limitations.py`, `reporting/write_phase.py`, and `reporting/writer_only_migration.py` require an owner-cited Results paragraph for each covered outcome and a review-cited Limitations sentence for each omission. The Abstract check rejects claims beyond the approved scope. The existing STRICT rules govern claim and numeric binding throughout.
- `tests/research_agent/planning/test_s732c10_requested_outcome_scope.py` covers unowned and owned outcomes, forward actions, confirmed omissions, Abstract scope, and other unanswered requirements in an approved review.

## Failing-first evidence

On base `7eb7350c3`, the unowned and confirmed variants found no missing outcome. The fully owned case had no typed outcome review record, and the generic omission case produced no partial-answer sentences. Each case failed before the source change and passed after it.

## Tests

Each invocation used `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD` and `~/easyicu_dev9/venv311/bin/python -m pytest`, with one file per invocation.

- `tests/research_agent/planning/test_s732c10_requested_outcome_scope.py -q --tb=short --basetemp=$TMPDIR/bt_112` — expected failures on base.
- `tests/research_agent/planning/test_s732c10_requested_outcome_scope.py -q --tb=short --basetemp=$TMPDIR/bt_118` — passed.
- `tests/research_agent/planning/test_u36_revision_requirement_carry_forward.py -q --tb=no --basetemp=$TMPDIR/bt_114` — passed.
- `tests/research_agent/planning/test_u37_requirement_judge_and_exposure_choice.py -q --tb=no --basetemp=$TMPDIR/bt_115` — passed.
- `tests/webserver/copilot/test_u37_capability_gap_and_arrangement_cards.py -q --tb=no --basetemp=$TMPDIR/bt_116` — passed.
- `tests/webserver/copilot/test_s732c3_requirement_forward_actions.py -q --tb=no --basetemp=$TMPDIR/bt_117` — passed.
- `git diff --check` — passed.

## UI copy and verification scope

The capability-gap row can distinguish the confirmed state with “Confirmed partial scope. This outcome was not analysed.” or “已确认部分回答。此结局未分析。” The existing card renders the capability gap and forward actions. The E3 check used saved plan and reporting artifacts, with no live cohort rerun.
