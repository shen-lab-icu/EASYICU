STATUS: DONE

C41 classifies manuscript statements before host source projection can overwrite them. It stops delivery on explicit registered-method, source name or version, cohort, and outcome conflicts and on clinical recommendations presented as study conclusions. In registered runs, uncited method statements use registered templates when they can be bound. Unresolved statements and unsupported background, discussion, or limitations prose produce per-change items in the audit appendix. Legacy drafts without registered authority use C40's Critic handling.

Files

- `reporting/manuscript_finding_classes.py` owns sentence classification, typed stop codes, and editorial item codes.
- `authority/manuscript_method_facts.py` and `reporting/manuscript_method_facts.py` expose verified plan and execution coordinates. Optional numeric timing templates use exact registered fields and existing STRICT binding.
- `reporting/manuscript_audit_repair.py`, `write_phase.py`, and `manuscript_draft_delivery.py` adjudicate before projection, preserve stale-citation checks, and record each editorial change. Critique finalization moves into a helper to meet the binding-stage size limit.
- `tests/research_agent/reporting/test_manuscript_registered_sentence_integrity.py` covers typed stops, replacements, numeric binding, and per-change items with synthetic inputs.

Test commands and results

`PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD ~/easyicu_dev9/venv311/bin/python -m pytest -q FILE --basetemp="$TMPDIR/bt_N" --tb=short`

| FILE | N | Result |
| --- | --- | --- |
| tests/research_agent/reporting/test_manuscript_registered_sentence_integrity.py | 426 | All 17 failed on the archived base source with the final test file. |
| Same file | 443 | All 17 passed on C41. |
| tests/research_agent/reporting/test_editorial_critique_delivery.py | 441 | All 17 passed. |
| tests/research_agent/reporting/test_manuscript_finding_classes.py | 430 | All 45 passed. |
| tests/research_agent/reporting/test_reporting_write_phase_boundary.py with `-k stages_bounded` | 434 | The base failed the binding-stage size assertion. |
| Same file, all tests | 435 | All 9 passed on C41. |
| tests/governance/test_research_agent_module_graph.py with `-m ''` | 437 | All 16 passed. |
| tests/governance/test_arch_measure.py | 438 | All 35 passed. |
| tests/governance/test_figure2_versioned_ci.py with the v4 digest rebound in an isolated scratch manifest | 444 | All 24 passed. |

`run_write_phase` is 299 physical lines and `_bind_and_review_manuscript` is 467 physical lines.

Mutation proof. Each row ran the named test against a separate scratch mutation and failed at the stated expectation.

| Test case | Guard removed | Failing assertion or expectation |
| --- | --- | --- |
| Integrity, covariates | Compare the named adjustment set | Expected `EvidenceEnforcementError` was absent. |
| Integrity, model | Compare the declared estimator | Expected `EvidenceEnforcementError` was absent. |
| Integrity, time-zero | Compare the time origin | Expected `EvidenceEnforcementError` was absent. |
| Integrity, window | Compare the named observation window | `code in stop.value.detail.get("reason_codes", ())` |
| Integrity, missing-data | Compare the missing-data strategy | Expected `EvidenceEnforcementError` was absent. |
| Integrity, design | Compare the declared design | Expected `EvidenceEnforcementError` was absent. |
| Integrity, sensitivity | Compare the sensitivity strategy roster | Expected `EvidenceEnforcementError` was absent. |
| Integrity, landmark | Compare the landmark coordinate | `code in stop.value.detail.get("reason_codes", ())` |
| Integrity, source-name | Compare the source name | Expected `EvidenceEnforcementError` was absent. |
| Integrity, source-version | Compare the registered release version | `code in stop.value.detail.get("reason_codes", ())` |
| Integrity, cohort | Return the cohort conflict stop | Expected `EvidenceEnforcementError` was absent. |
| Integrity, outcome | Return the outcome conflict stop | Expected `EvidenceEnforcementError` was absent. |
| Integrity, clinical-recommendation | Return the clinical recommendation stop | `code in stop.value.detail.get("reason_codes", ())` |
| Registered method rewrite | Substitute removal for the registered template | The bound complete-case template assertion failed. |
| Numeric template, window | Substitute removal for the registered template | `template in result.bound` |
| Numeric template, landmark | Substitute removal for the registered template | `template in result.bound` |
| Unsupported method and background | Remove the unsupported method deletion branch | `all(sentence not in result.bound for sentence in (first, second, background))` |
| Unsupported method and background | Remove the background deletion branch | The same sentence removal assertion failed. |

Archived replay remains pending because `tools/replay_manuscript_gates.py` is absent from this worktree. Replay the registered method, source, cohort, outcome, and clinical recommendation stops and the editorial method/background handling above. The corpus delivery delta is unmeasured.
