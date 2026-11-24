STATUS: DONE

Merged C151 and C152 into RC3o and removed the imported unit reports. The workflow resolution keeps C141 rejudging restored requirements, C147 owner bindings, C151's confirmed open items, and C152's job-local, digest-verified literature cache. The Web runner preserves the partial-review handoff. The Copilot workflow keeps the C149 options and projects the C151 card. [workflow.py](src/easyicu/research_agent/orchestration/workflow.py#L2619) · [preplan_literature.py](src/easyicu/research_agent/planning/preplan_literature.py#L111) · [agent_pipeline_runs.py](src/easyicu/webserver/agent_pipeline_runs.py#L9708)

Changed files cover authority review and lifecycle, workflow and restore, planning requirements and literature, manuscript audit and draft delivery, Web runner and Copilot routes and cards, the walk driver, and the planning tests listed below. The full path list is in `$TMPDIR/changed-paths.txt`.

- H1's host-verified exposure arrangement blocked approval. The driver applies the current digest-bound recommendation and records SYSTEM provenance, including the choice carried to the next plan. Interactive mode waits. [question_requirements.py](src/easyicu/research_agent/planning/question_requirements.py#L2494) · [conversations.py](tools/walk/conversations.py#L226) · [service.py](src/easyicu/webserver/pi_copilot/service.py#L4506) · [agent_pipeline_runs.py](src/easyicu/webserver/agent_pipeline_runs.py#L6442)
- H3 had no executable primary trajectory in the recorded plan. The review established a registered fixed-window owner and verified grouping metadata. Its recommended host configuration seals that owner and binds patient clustering before replanning. The offline plan passed the scientific review. An unavailable owner offers a recommended narrowing action through the shared card registry, keeping the U37 projections consistent. A verified secondary method gap can be carried as a typed open item only with a bound, covered primary. That handoff delivers a watermarked draft. [scientific_review.py](src/easyicu/research_agent/planning/scientific_review.py#L3228) · [scientific_review.py](src/easyicu/research_agent/planning/scientific_review.py#L5223) · [plan_decisions.py](src/easyicu/webserver/pi_copilot/plan_decisions.py#L4063) · [plan_decisions.py](src/easyicu/webserver/pi_copilot/plan_decisions.py#L2131) · [workflow.py](src/easyicu/research_agent/orchestration/workflow.py#L603)
- RC3l and RC3m archived, attributable draft sequences show zero observed third-draft gate clearances. There are no qualifying run IDs. Receipt selection and the aggregate worksheet are in `$TMPDIR/third-draft-evidence.json`. The Web loop preserves the third draft for changing gaps. Identical normalized typed feedback triggers the earlier handoff, while a sealed-authority change goes straight to its typed refusal. [workflow.py](src/easyicu/research_agent/orchestration/workflow.py#L2291) · [agent_pipeline_runs.py](src/easyicu/webserver/agent_pipeline_runs.py#L1783)

| Recorded input | Offline planning result |
| --- | --- |
| E1 | System-confirmed covered portion with open items. |
| DE1 | System-confirmed covered portion with open items. |
| M1 | System-confirmed covered portion with open items. |
| M3 | Covered plan. |
| H1 | System-confirmed primary-and-secondary exposure arrangement with a replan action. |
| H3 | Registered trajectory and clustered repeated-stay plan passed scientific review. |

Zero blocked at planning. The replay verifies planning metadata and uses inert execution callbacks. H3 uses the signed owner's deterministic projection. Receipts are in `$TMPDIR/planning-final-summary.json` and `$TMPDIR/planning-enriched-final.json`.

## Verification

- `~/easyicu_dev9/venv311/bin/python -m pytest -q <file> --basetemp=$TMPDIR/bt_<n>` per file with the prescribed `PYTHONPATH`. C151 and the original C152 tests failed first on the base. The cap regression and C151b cases failed on the combined pre-fix tree. All pass on the candidate.
- C12, C130, C136, C141, C147, C149 typed defaults and target-trial cards, demo, walk and adjacent importer tests passed after isolated reruns for parallel timeouts and the FIFO timing check. The slow walk smoke used `-m ""`. C155's test is absent from this tree. The consolidated per-file index is `$TMPDIR/verified-test-results.tsv`.
- Static architecture, module graph (`-m ""`), repository hygiene, arch_measure, resource baseline, dependency directions and execution kernel identity passed. Ruff passed on the touched Python files. `tools/run_js_contracts.py` passed for the plan-decisions owner contracts, demo, turn layout, typed defaults and audit recovery. The full segmented merge-batch suite remains pending.

| Regression | Scratch mutation and failing assertion |
| --- | --- |
| C151 interactive exhaustion | Disable the handoff. The card must exist. Disable repeated-feedback cutoff. The receipt must say repeated failure. |
| C151 verified supplemental coverage | Remove the scientific omission allowlist. The bounded repair receipt must exist. |
| C151 driver approval | Remove driver forwarding or system provenance. The default flag and SYSTEM identity assertions fail respectively. |
| C151 hard refusal | Remove the concurrent-refusal veto. The original non-approvable request must remain. |
| C151 clean-audit draft | Remove draft conversion or exact-finding warning projection. The open-items appendix and finding assertions fail respectively. |
| C152 Web third draft | Reinstate the blanket short budget. The changed gap must get a third candidate. |
| C152 authority drift | Allow sealed drift to retry. The regeneration notices must remain empty. |
| C152 cache reuse | Disable cache hit or collapse the key. The identical-input and changed-input build-count assertions fail respectively. |
| C152 cache binding | Bypass byte verification. Tampered registered bytes must raise. |
| C151b interactive choice | Remove opt-in check. The interactive test must wait. |
| C151b system choice | Remove driver flag or default veto. The SYSTEM request and refusal assertions fail respectively. |
| C151b replanned provenance | Restore researcher attribution. The carried arrangement must say SYSTEM. |
| C151b unavailable primary | Remove the registry's default narrowing action. A typed default must be present. |
| C151b secondary method | Remove the independently covered primary guard. A plan without that owner must remain stopped. |

## Manuscript corpus

Replayed `artifacts/corpus/corpus.json` with the supplied proof root using `tools/replay_manuscript_gates.py --explain` and `tools/calibrate_manuscript_replay.py --explain --compare` against the frozen base replay. Producing-tip calibration passed. About 20 records resolved (rounded). Selection covers archived passes and expected drafts with attributable replay artifacts. [replay_manuscript_gates.py](tools/replay_manuscript_gates.py#L1497)
Zero newly blocked, newly passed, new drafts or lost deliveries. The reason counts for MANUSCRIPT_REGISTERED_LABEL_LEAK, MANUSCRIPT_PRIMARY_RESULT_COVERAGE_INCOMPLETE, MANUSCRIPT_UNVERIFIED_EVIDENCE and MANUSCRIPT_METHOD_RECORD_CONTRADICTION are flat for each record. Anonymized per-record outcomes and counts are in `$TMPDIR/corpus/per-record-comparison.json`.
No sealed paths in `git diff --name-only 7b49bff5c`. No scorer core member added.
