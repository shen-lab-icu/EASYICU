STATUS: DONE

# C146 · Sealed baseline plan review

## Root cause
- Both archived runs selected `fixed_window_trajectory_suite` ([family route](src/easyicu/research_agent/planning/family_spec/request.py#L1094)). RC3m's reviewed candidate carried an auxiliary baseline summary (`agent_plan.json:237`). Its verified roster matches the failed run's metadata (`research_context.json:97`). The host rebinds such rows when continuing the exact compiled candidate ([continuity](src/easyicu/webserver/plan_change_requirements.py#L94), [roster projection](src/easyicu/webserver/plan_change_requirements.py#L199)).
- The signed trajectory suite has no Table 1. The request required its own Table 1 and stopped before the provider ([binder](src/easyicu/research_agent/planning/family_spec/request.py#L1655), RC3m `research_pipeline_failure.json:109`). RC3l's archived candidate supplied no baseline roster. Its request reached the provider and recorded `research_pipeline_plan_contract_exhausted` (`research_pipeline_failure.json:37`).
- Replayed both archived inputs at every first-parent tip from `941c0021731` through `80847cfcd16` using digest-matched StudyContexts and a local provider sentinel. Each fixed input kept the same route and outcome throughout. Rejudging the two saved candidate plans at the endpoints also gave the same requirement finding. The archive supports an inherited-roster difference. It cannot attribute the differing generated candidate content to an RC3m commit. [First-parent evidence](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_146/tmp/h3-first-parent.json).

## Fix
- Option (c) keeps the chosen signed design. The host rebuilds trajectory execution from its signed owners ([runtime binding](src/easyicu/research_agent/orchestration/scientific_runtime.py#L674)). Feasibility and landmark survival likewise prescribe their execution owners ([feasibility](src/easyicu/research_agent/authority/current_case_scientific_runtime.py#L2960), [survival](src/easyicu/research_agent/authority/current_case_scientific_runtime.py#L2814)).
- `family_spec/request.py` marks the signed-suite baseline conflict with the exact roster digest. This family-spec diff is limited to baseline binding.
- `agent_pipeline_runs.py`, `pi_copilot/baseline_plan_decision.py`, `workflow.py` and `service.py` project a pending review with a recommended confirmation. The card explains the missing table or row coverage. Confirmation binds the exact roster and study configuration for fresh planning. The new plan requires separate review before execution.
- Product and regression tests are in `362efa8636e`.

## Verification
- `test_sealed_baseline_review.py` failed on base at the pending-review assertion for each test. It passes at the product tip. [Base and mutation results](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_146/tmp/mutation-results.json).

| New test | Removed guard in private copy | Failing assertion |
|---|---|---|
| Trajectory roster | Route signed trajectory conflicts to review | Manifest status equals `plan_decision_pending` |
| Compatible survival roster | Match confirmation to the exact roster digest | Compatible roster is retained after confirming a different roster |
| Outside survival roster | Route signed survival roster conflicts to review | Manifest status equals `plan_decision_pending` |

- Ran each test file separately with `~/easyicu_dev9/venv311/bin/python -m pytest -q -p no:cacheprovider <file> --basetemp=<private bt directory> --tb=no`, using `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD`. [Owner files and results](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_146/tmp/owner-final/summary.json). All 301 direct-import adjacent files passed. [Adjacent files and results](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_146/tmp/c146-adjacent-results.json).
- Static architecture policy, research-agent module graph (`-m ""`), repository hygiene, architecture measure, package dependency directions and execution kernel identity passed. Kernel membership is 578 with the same file set as base. Ruff passed on all touched Python files. [Governance results](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_146/tmp/governance-final/summary.json).
- The first adjacent batch stopped after a timeout. The resumed batch used completed per-file receipts. The continuation files that hit the limit were verified across their full default collection in single-file selector groups.

## Offline replays
- RC3m H3 at tip recorded `plan_decision_pending`, with `analysis_started=false`. The recommended `continue_with_suite_baseline` confirmed fresh planning and reached the local provider sentinel. The archive ends before a provider response, so full plan generation could only be verified to that boundary. [H3 evidence](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_146/tmp/h3-tip-final.json).
- Ran `tools/replay_manuscript_gates.py --explain` and `tools/calibrate_manuscript_replay.py --explain` before and after, with the supplied proof root and post-change `--compare` to the matching pre-change replay.
- Replay resolved 17 of 83 source records. 17 reached a terminal gate verdict. Coverage depends on registered archive metadata and proofs. `replay_llm_call_required` is a replay limit.

| Corpus replay | Newly blocked | Newly delivered or converted to draft |
|---|---:|---:|
| Direct and calibrated | 0 | 0 |

- All replayed record outcomes and blocker reasons matched. Per-record counts for `MANUSCRIPT_REGISTERED_LABEL_LEAK`, `MANUSCRIPT_PRIMARY_RESULT_COVERAGE_INCOMPLETE`, `MANUSCRIPT_UNVERIFIED_EVIDENCE`, and `MANUSCRIPT_METHOD_RECORD_CONTRADICTION` matched before and after. [Calibrated per-record counts](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_146/tmp/calibration-per-record.json). [Direct per-record counts](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_146/tmp/direct-per-record.json).
- The merge-batch full segmented suite is tracked by the lead. This report covers the unit's owner, adjacent and governance files.
