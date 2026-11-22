STATUS: STOP required manuscript tests remain failing under the completeness floor

| Test file | Reason | Fix or status |
| --- | --- | --- |
| tests/webserver/copilot/test_pi_copilot_provider_config.py | A | Mock a callable catalog, preserve explicit selection, check unset default. |
| tests/webserver/copilot/test_pi_copilot_provider_model_discovery.py | A | Check selection and recommendation fields, probe catalog, preserve stored choice. |
| tests/webserver/test_webserver_codex_account_sessions.py | A | Mock account probes; use reported catalogs and remove fallback expectations. |
| tests/research_agent/providers/test_codex_app_server_account_client.py | A | Check the executed model alongside token usage. |
| tests/research_agent/reporting/test_post_binding_writer_recovery.py | B | Expand shared prose; fix stub signature; preserve retry coverage and update the pinned code list. Full file still fails. |
| tests/research_agent/reporting/test_u31_manuscript_host_convergence.py | B | Unchanged; full file fails. |
| tests/research_agent/reporting/test_manuscript_editorial_draft_delivery.py | B | Unchanged; full file fails. |
| tests/research_agent/reporting/test_u40_host_convergence_and_claim_feedback.py | B | Unchanged; full file fails. |
| tests/webserver/test_webserver_provider_portability.py | A | Unchanged; passes. |
| tests/webserver/copilot/test_pi_copilot_contract.py | A | Unchanged; passes. |
| tests/webserver/copilot/test_pi_copilot_research_workflow.py | A | Unchanged; passes. |
| tests/webserver/copilot/test_pi_copilot_static.py | A | Unchanged; passes. |
| tests/webserver/copilot/test_pi_copilot_gateway.py | A | Unchanged; passes. |
| tests/webserver/copilot/test_pi_copilot_codex_gateway.py | A | Unchanged; passes. |
| tests/webserver/copilot/test_dynamic_model_recommendation.py | A | Unchanged; passes. |
| tests/js/guided_pi_model_menu_order.test.js | A | Unchanged; harness passes with its owner argument. |

Failing-first: all modified A files failed before editing and passed afterward.
The writer retry test failed before its subsection fixture change and passed afterward.
The structural-repair cases and the pinned audit-code list failed before the fixture/code-list changes and passed afterward.
The original full writer file timed out; a subsequent full run failed, and the full rerun after expanding its fixture also failed.
The last full writer run preceded small final edits to the empty-discussion fixture and a local-variable cleanup; their affected tests passed individually afterward.
No new test files or product changes were made.

Pytest commands used one file per process, with this form:
`PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" ~/easyicu_dev9/venv311/bin/python -m pytest <file-or-node> -q --tb=no --basetemp="$TMPDIR/bt_<unique>"`
Diagnostic reruns used `--tb=short` with the same interpreter and isolation.
`~/easyicu_dev9/venv311/bin/ruff check tests`: PASS.
`node tests/js/guided_pi_model_menu_order.test.js src/easyicu/webserver/static/js/screens-guided-pi-model-menu.js`: PASS.

The remaining failures were not exhaustively classified. Some original expectations directly conflict with the new stop rule: the test at tests/research_agent/reporting/test_u31_manuscript_host_convergence.py:508 expects a draft after removing the only Discussion sentence, and tests/research_agent/reporting/test_manuscript_editorial_draft_delivery.py:345 replaces the only performance metric with a callout while expecting draft delivery. The completeness stop is in src/easyicu/research_agent/reporting/manuscript_audit_repair.py:2260. Preserving those defects while requiring a complete section cannot be accomplished by adding fixture prose alone under the requested assertion constraint.
Minimal reproduction: run the pytest command above on `tests/research_agent/reporting/test_u31_manuscript_host_convergence.py::test_u31_step_a_non_results_section_only_unbindable_sentences_converges` with a fresh basetemp; it fails.
Other reporting files and remaining failure causes were not exhaustively audited. No product regression was established.
