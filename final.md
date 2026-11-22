STATUS: DONE

## Changes

- `agents/progressive_planner.py`, `agents/progressive_prompt_contracts.py`, `planning/progressive_contract.py`, `planning/capability_gap.py`, and `providers/structured_diagnostics.py` now bind outline gaps to a matched question clause or a host-verified need. An ungrounded claim leaves a discard receipt and uses the existing bounded outline redraft. A gap-only response still needs executable steps before planning can succeed.
- `planning/adjustment_authority.py`, `webserver/scientific_runtime_projection.py`, and `webserver/agent_pipeline_runs.py` resolve Agent-proposed adjustments against the bound schema before runtime compilation. Unresolved optional terms leave the effective roster and reach scientific review and manuscript Limitations through the existing omission record. The approved execution retry checks the sealed roster and omission record.
- `webserver/pi_copilot/plan_decisions.py` requires question grounding for new capability-gap cards. Named adjustments retain typed signed actions. A unique verified first-value column with a matching registered default is marked on the card and requires a choice.
- Added the two synthetic regression files named below. The inspected planning snapshots show Agent authorship for the disputed adjustments and no matching stated adjustment.

## Failing first

- The new gap tests failed on the base. The redraft lacked a discard receipt, and the outline contract rejected clause references. Evidence is in `$TMPDIR/c32_before_1.log`.
- The new adjustment tests failed on the base because the resolver had no study authority input. A separate control against the base resolver produced `web_covariate_operationalization_required` for the synthetic roster and offered no typed default. Evidence is in `$TMPDIR/c32_before_2.log` and `$TMPDIR/c32_base_control.log`.

## Verification

Each pytest command used `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD` and `~/easyicu_dev9/venv311/bin/python -m pytest`.

| File and arguments | Result |
|---|---|
| `tests/research_agent/planning/test_s732c32_outline_gap_grounding.py -q --basetemp=$TMPDIR/bt_15` | 3 passed |
| `tests/webserver/test_s732c32_family_adjustment_operationalization.py -q --basetemp=$TMPDIR/bt_14` | 2 passed |
| `tests/research_agent/planning/test_unstated_adjustment_is_family_owned.py -q --basetemp=$TMPDIR/bt_5` | 41 passed, 2 warnings |
| `tests/governance/test_research_agent_module_graph.py -q --basetemp=$TMPDIR/bt_6` | 15 passed, 1 deselected |
| `tests/governance/test_arch_measure.py -q --basetemp=$TMPDIR/bt_10` | 35 passed |

`python3 tools/research_agent_module_graph.py --diff tools/arch_baselines/research_agent_module_graph.json` and `git diff --check` passed.

Verification used synthetic schemas, mocked Planner responses, and planning metadata. The supplied manifests end at human review and the earlier gap snapshot was absent. Live provider and patient-data execution were outside this verification. Strict outline checkpoints remain bound to their request schema.

Legacy fixtures outside this unit's test list still include confirmation cases with bare planner claims. The new card contract requires question grounding.
