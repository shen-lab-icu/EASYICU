STATUS: DONE

## Changes

- `agents/progressive_planner.py` and `agents/progressive_foundation_repair.py` bound outline, foundation and step repair requests. The outline retry already omitted the model's reply. It grew by appending the validation rejection, a format reminder and the host's capability facts to the original request. Oversized retries now carry compact validator feedback. A current-step compiler repair can drop the rejected materialization from the prompt while keeping its finding. A targeted label repair sends the requested keys and sealed metadata instead of the full finding.
- `providers/structured_retry.py` and `providers/prompt_budget.py` measure the retry with its schema against the configured ceiling. If the compact request still exceeds it, `planning_repair_prompt_over_budget` stops before dispatch and records the request bytes, message characters, estimated tokens, token limit, attempt and lower-layer cause.
- `webserver/execution_failure.py`, `webserver/agent_pipeline_runs.py` and `webserver/stop_next_actions.py` classify the transport exception, persist the typed receipt and offer **Revise the research question** through the existing fresh-plan action.
- `tests/research_agent/planning/test_progressive_repair_prompt_budget.py` exercises the offline Planner and transport with synthetic inputs.

## Failing-first evidence

| Case | Base | Patched |
| --- | --- | --- |
| Oversized foundation-label repair | Transport rejected the full finding echo | Compact request arrived and the label patch passed validation |
| Capability-gap outline retry | Transport rejected the retry | Compact feedback arrived with the original contract and strict schema |
| Outline retry with no room for feedback | Untyped transport failure | Typed stop retained the rejection and repair attempt history |
| Oversized current-step compiler repair | `progressive_step_prompt_budget_exceeded` | Retry arrived with the finding and contract and omitted the prior step body |
| Impossible foundation repair | Untyped transport failure | Typed receipt held sizes and cause, and the gate offered a question edit |
| Bare transport budget refusal | `pipeline_operation_raised` | `prompt_transport_budget_exceeded` with `PromptTransportBudgetError` |

Both runs targeted the new file. The baseline run restored the base production files around the same test file. The patched run passed every case.

```sh
PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" PYTHONDONTWRITEBYTECODE=1 "$HOME/easyicu_dev9/venv311/bin/python" -m pytest tests/research_agent/planning/test_progressive_repair_prompt_budget.py --basetemp="$TMPDIR/bt_8" -p no:cacheprovider -q --tb=line > "$TMPDIR/c8-before-final.log" 2>&1
PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" PYTHONDONTWRITEBYTECODE=1 "$HOME/easyicu_dev9/venv311/bin/python" -m pytest tests/research_agent/planning/test_progressive_repair_prompt_budget.py --basetemp="$TMPDIR/bt_9" -p no:cacheprovider -q --tb=line > "$TMPDIR/c8-after-final.log" 2>&1
```

## Capability-gap assessment

The copied failure receipt records the rejected `capability_gap` coordinate and `progressive_capability_gap_claim_unverified` before the transport refusal. Replaying the host's longitudinal-representation check with the copied `research_context.json` found a supported metadata-to-trajectory path and returned `unverified` for a claim that longitudinal representation was unavailable. This points to a false model gap claim. The receipt omits the model's chosen gap subtype and rationale, so the exact claim could not be confirmed. The metadata check found no host verification gap.

## Client copy to add

The Python gate already supplies the question-edit action. Add localized detail copy in `screens-guided-pi-error-text.js` for the new reason codes.

| Code | English | Chinese |
| --- | --- | --- |
| `planning_repair_prompt_over_budget` | The planning repair exceeded the request size limit, so planning stopped. Revise the research question and generate a fresh plan. | 规划修复请求超出大小限制，规划已停止。请修改研究问题并重新生成计划。 |
| `prompt_transport_budget_exceeded` | The request exceeded the model transport size limit. | 请求超出模型传输大小限制。 |

Verification used copied diagnostics, planning metadata and offline synthetic fixtures. The original study was not rerun.
