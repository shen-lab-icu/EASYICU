STATUS: DONE

## Diagnosis

- The supplied `run_status.json:513` records `ManuscriptSectionContractError` because Conclusion lacked its required section body. The plain-text Writer call is in `agents/reporting.py:369`. This is manuscript-section validation. The structured-response retry loop in `providers/structured_retry.py:718` is a different call path. The bundle contains no `audit_log.jsonl` to distinguish the initial structural check from the reader-quality rewrite.
- At the base, `reporting/manuscript_sections.py:1522` and `reporting/manuscript_sections.py:1640` could raise that error. `reporting/write_phase.py:2080` caught it, emptied the scaffold, and recorded a finding. The Web exception handler in `webserver/agent_pipeline_runs.py:1949` consequently never wrote the failure receipt. `run_status.json:520` records a downstream interactive-provenance error that also affected analysis readiness.

## Changes

- `agents/reporting.py`, `reporting/manuscript_sections.py`, `reporting/writer_stop.py`, `reporting/host_delivery_receipt.py`, and `reporting/write_phase.py` classify Writer stops, use the bounded section retry allowance, and write the shared redacted diagnostics receipt. The attempt count refers to the failing section's request or structural-repair sequence.
- `reporting/manuscript_host_convergence.py`, `reporting/manuscript_audit_repair.py`, `reporting/manuscript_draft_delivery.py`, `reporting/manuscript_finding_classes.py`, and `reporting/readiness.py` route the host scaffold through existing evidence, numeric, and editorial delivery checks. Methods use verified plan and method facts. Results, Abstract, and Conclusion use registered findings. Missing editorial and literature work remains open. Manuscript provenance remains a manuscript gate.
- `reporting/completion.py`, `webserver/agent_pipeline_runs.py`, `webserver/stop_next_actions.py`, and `webserver/pi_copilot/workflow.py` expose the Writer reason and retain exact-run report recovery. The lead should read `gate.manuscript_outcome.reason_code`, `gate.detail`, and `gate.next_actions`. The action is `regenerate_manuscript` with `params.route = report_only` and `requires_explicit_choice = true`. The fallback's open items are in `manuscript_audit_repair.json`.
- C40 exists in another ref and is outside this branch's pinned base. The tested entry point is `build_registered_writer_fallback` in `reporting/manuscript_host_convergence.py:234`, wired to the base's existing `maybe_deliver_editorial_draft`.

## Tests and mutation proof

Each row ran independently using `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD ~/easyicu_dev9/venv311/bin/python -m pytest <file> -q --basetemp="$TMPDIR/bt_<n>"`.

| Test file | Result |
| --- | --- |
| `tests/research_agent/reporting/test_writer_failure_recovery.py` | 4 failed on the base scratch copy. 4 passed on the patched branch. |
| `tests/research_agent/reporting/test_manuscript_sections.py` | 39 passed |
| `tests/research_agent/reporting/test_manuscript_truncation_and_baseline_host_fill.py` | 9 passed |
| `tests/research_agent/reporting/test_a_writer_transport_failure_names_its_stop.py` | 21 passed |
| `tests/research_agent/reporting/test_a_writer_failure_is_reported_as_its_own_cause.py` | 2 passed |
| `tests/research_agent/reporting/test_manuscript_editorial_draft_delivery.py` | 6 passed |
| `tests/webserver/test_c38_manuscript_critique_rewrite.py` | 3 passed |
| `tests/webserver/test_a_report_the_writer_never_reached_can_be_written_again.py` | 8 passed |
| `tests/webserver/test_a_failed_closed_run_says_what_stopped_it.py` | 36 passed |
| `tests/webserver/test_stop_next_actions.py` | 122 passed. The stop-card test also fails on the base at `manuscript_critique_blocked`. |
| `tests/governance/test_static_architecture_policy.py`, `test_arch_measure.py` | 2 and 35 passed, respectively |
| `tests/governance/test_research_agent_module_graph.py` | 16 passed with `-m ""` and the checked-in baseline. `run_write_phase` meets the function length limit. |
| `tests/governance/test_figure2_versioned_ci.py` | 24 passed with a rebound scratch manifest. The in-tree digest requires the lead's rebind. |

All mutations ran on a scratch copy of the product with the same new test file. Each selected case failed.

| New test case | Removed guard and observed failure |
| --- | --- |
| Provider timeout | Removed retry for provider outcomes. The attempt-count assertion failed at line 102. |
| Provider timeout | Removed the receipt write. The receipt read failed at line 103. |
| Provider timeout | Removed host-scaffold creation. The registered Methods assertion failed at line 112. |
| Empty output | Removed the cleaned-response empty check. The reason-code assertion failed at line 134. |
| Invalid section | Removed section validation from terminal receipt classification. The receipt read failed at line 133. |
| Report-only action | Restored the workflow veto for any existing draft. Rewrite availability failed at line 178. |

The archived run was diagnosed from metadata. No patient-level replay was performed. The V4 digest rebind and stop-card JS work remain with the lead.
