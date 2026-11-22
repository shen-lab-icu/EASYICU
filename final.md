STATUS: DONE

## C4 changes

- `scientific_runtime_projection.py:1610` raises the covariate stop. `agent_pipeline_runs.py:1910` persists it. `pi_copilot/plan_decisions.py:4330` and `pi_copilot/workflow.py:1716` project the exact missing adjustment names and a typed revision choice, including for a stop without a plan review summary.
- `pi_copilot/service.py` applies removal through the digest-bound click. `pi_copilot/tools.py` refuses provider calls for this action. When the stop identifies the primary exposure or outcome, the card offers revision alone.
- `study_contexts.py` persists the omitted names and resolution reason codes as server-owned scientific configuration. Removal preserves the order and authorship of the retained exact roster. It leaves the original question and its recorded adjustment statements intact.
- `study_scientific_configuration.py`, `research_pipeline_run_preparation.py`, `baseline_association_runtime_projection.py`, and `agent_pipeline_runs.py` carry the effective requirements into the new plan. The stored omission applies within the current question, source, primary-variable labels, and exact roster. Reinstating a covariate clears its omission.
- `planning/adjustment_authority.py` defines the omission coordinates. `planning/scientific_review.py:5731` records the limitation in the sealed review and `reporting/plan_review_limitations.py:48` states it in the manuscript. The revised configuration requires a fresh plan and approval.

## Failing-first evidence and verification

- Web/Copilot failed on the missing card, the missing revision-only primary-variable cards, and the absence of the digest-bound removal choice. All cases passed after implementation.
- Planning failed because the scientific review lacked the omission finding. It passed after implementation, including exact-roster validation, the writer's Limitations audit, and rejection of review reuse after deleting the omission authority.
- Logs are in `$TMPDIR/c4_web_before.log`, `$TMPDIR/c4_planning_before.log`, `$TMPDIR/c4_web_verified.log`, and `$TMPDIR/c4_planning_verified.log`. Tests used synthetic metadata and a schema-only fixture.

```bash
PYTHONPATH=$PWD/src:$PWD ~/easyicu_dev9/venv311/bin/python -m pytest -q --tb=short --basetemp="$TMPDIR/bt_1" tests/webserver/copilot/test_unoperationalizable_covariate_decision.py
PYTHONPATH=$PWD/src:$PWD ~/easyicu_dev9/venv311/bin/python -m pytest -q --tb=short --basetemp="$TMPDIR/bt_2" tests/research_agent/planning/test_covariate_operationalization_omission_review.py
PYTHONPATH=$PWD/src:$PWD ~/easyicu_dev9/venv311/bin/python -m pytest -q --tb=short --basetemp="$TMPDIR/bt_5" tests/webserver/copilot/test_unoperationalizable_covariate_decision.py
PYTHONPATH=$PWD/src:$PWD ~/easyicu_dev9/venv311/bin/python -m pytest -q --tb=short --basetemp="$TMPDIR/bt_6" tests/research_agent/planning/test_covariate_operationalization_omission_review.py
git diff --check
```

## Lead-owned frontend

- `screens-guided-pi-plan-decisions.js:86` already includes `plan_scientific_changes_required`. The server provides “Remove covariates and record a limitation” / “移除协变量并记录局限” and “Revise the question or covariates” / “修改研究问题或协变量”. The removal effect names the covariates.
- In `screens-guided-pi-plan-actions.js:1103`, handle `next_action: "revise_study"` by opening and focusing the composer with the localized `revision_draft`. Leave the draft for the researcher to edit and submit. Removal uses the existing `replan` transition.
- Frontend code and the existing stop checks were outside the change. Verification used synthetic fixtures.
