STATUS: DONE

## Diagnosis and change

- The saved gate says `human_plan_review_required`. The manifest carries `population_criterion_decision_unconfirmed` and disallows approval (`artifacts/M3_noapprove/source_run_manifest.json:14`, `:20`). The recorded population criterion had no missing-value policy.
- Deliverables were confirmed with an empty `check` list (`artifacts/M3_noapprove/agent_plan.json:24`). Question coverage was complete, and the scientific review allowed approval without an authorization finding (`artifacts/M3_noapprove/question_requirements_review.json:3`, `artifacts/M3_noapprove/scientific_plan_review.json:2`). The population stop supplied the approval veto.
- `src/easyicu/webserver/pi_copilot/workflow.py:2169` routes this stop to the existing `plan_scientific_changes_required` card and preserves the population stop on the Plan stage. The card already reads `plan_review_summary.authorization_questions[].decision_context.options[]`. The new `prefill` option opens a conversation draft for missing-value handling and any applicable threshold units. `plan_execution_ready` stays false.
- `tests/webserver/copilot/test_plan_review_population_decision_forward.py:65` renders the snapshot through the existing JavaScript using synthetic inputs. It checks the revision button, the closed approval gate, and approval readiness on a newly reviewed candidate. JavaScript and ratchets were untouched.

## Verification

The recorded-input replay used the workflow builder and its enrichment step. Before the change the renderer showed neither approval nor a typed population action. After the change it showed the typed action while approval stayed closed. The replay substituted the captured study digest and used the manifest and checkpoint inputs because the capture lacks the live recovery configuration. No live resume or analysis was attempted.

Each row used this command with its own base directory and a single test file.

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" \
  ~/easyicu_dev9/venv311/bin/python -m pytest -qq -p no:cacheprovider --tb=short \
  --basetemp="$TMPDIR/bt_<n>" <file>
```

| Base | File | Result |
| --- | --- | --- |
| `bt_1` | `tests/webserver/copilot/test_plan_review_population_decision_forward.py` | Expected failure. Renderer returned `revision=false, approval=false`. |
| `bt_9` | `tests/webserver/copilot/test_plan_review_population_decision_forward.py` | Passed. Renderer returned `revision=true, approval=false` for the stopped candidate. |
| `bt_3` | `tests/webserver/copilot/test_plan_decision_robustness_e2e.py` | Passed |
| `bt_4` | `tests/webserver/copilot/test_a_plan_whose_population_refuses_approval_says_why.py` | Passed |
| `bt_5` | `tests/webserver/copilot/test_an_unapprovable_card_always_offers_a_forward_step.py` | Passed |
| `bt_6` | `tests/governance/test_research_agent_module_graph.py` | Passed |
| `bt_7` | `tests/governance/test_static_architecture_policy.py` | Passed |
| `bt_8` | `tests/governance/test_shared_owners_carry_no_benchmark_answers.py` | Passed |
