STATUS: DONE

## Changes

- `question_requirement_notes.py` projects the requirement wording and derives typed choices from the current plan-bound judgment. The card and confirmation routes use that judgment. A gap takes priority over default handling. Covered, resolved, stale and unknown-kind rows cannot authorize adoption.
- `plan_decisions.py` adds localized labels for pre-plan gap coordinates and shares decision authority with `service.py` and `tools.py`. Finding-only legacy reviews retain their existing authorization path.
- `workflow.py` projects the requirement descriptors and uses the same recorded runtime bucket as the execution-settings endpoint. The endpoint continues to verify source authority before applying settings.
- `tests/webserver/copilot/test_capability_gap_forward_decision_contract.py` exercises the workflow descriptors and both HTTP routes using synthetic studies.

## JavaScript payload

Read `workflow.plan_review_summary.requirements` for the inline list. Reviewed-plan rows have `id`, `kind`, `quote` and an optional `full_quote` when the inline quote is shortened. The same rows accompany `question_requirements.forward_decision.requirements`. A pre-plan gap row has `id`, `kind`, `label_en`, `label_zh` and optional `element`, `concept` and full localized labels. The row also appears on its `authorization_questions` item. Render quote or localized label as escaped text and make any full value expandable. Submit only displayed `kind: "decision"` options and echo the existing `decision_context.card_sha256` on a signed card. Prefill options open the composer.

## Verification

- Replaying the supplied defaults review metadata offered default handling before and after the fix. The endpoint response changed from `plan_decision_not_required_by_review` to `plan_decision_confirmed`. That archived review has an empty runtime bucket. A synthetic pair verified the settings offer and endpoint against present and absent runtime findings.
- The supplied gap archive contains a later human-review snapshot. The pre-plan stop was verified with a synthetic signed decision card.

```sh
export PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD"
~/easyicu_dev9/venv311/bin/python -m pytest tests/webserver/copilot/test_capability_gap_forward_decision_contract.py -q --tb=no --show-capture=no --basetemp="$TMPDIR/bt_6"
~/easyicu_dev9/venv311/bin/python -m pytest tests/webserver/copilot/test_capability_gap_forward_decision_contract.py -q --tb=no --show-capture=no --basetemp="$TMPDIR/bt_7"
```

The first run used the base implementation and failed all 10 cases. The second ran the same file with the fix and passed all 10 cases. `git diff --check` passed. JavaScript rendering is the lead's handoff.
