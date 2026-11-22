STATUS: DONE

C40 reuses the existing open-item appendix and watermarked renderer. The host removes matched unsupported nonnumeric Methods and Limitations prose, records each removal, and checks the surviving manuscript. Delivery verifies the PDF receipt, bibliography, and audit appendix. Integrity stops carry typed reasons and forward actions.

Changed files

- manuscript_finding_classes.py owns the typed table. agents/roles.py shares the Critic’s result concern.
- write_phase.py, manuscript_audit_repair.py, manuscript_draft_delivery.py, and completion.py carry findings through binding, C7 delivery, and the final outcome.
- manuscript_quality.py and manuscript_source_name.py recognize the exact public demo identifier supplied by the registered source.
- tests/research_agent/reporting/test_editorial_critique_delivery.py runs synthetic cases and inspects the rendered PDF text.

Test commands and results

    PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD ~/easyicu_dev9/venv311/bin/python -m pytest -q FILE --basetemp="$TMPDIR/bt_N" --tb=short

| FILE | N | Result |
| --- | --- | --- |
| tests/research_agent/reporting/test_editorial_critique_delivery.py on the base | 64 | 16 failed |
| Same file, test_integrity_stop[unknown-internal-code] and test_registered_demo_source_survives_editorial_critique on the base | 73, 183 | Both failed |
| tests/research_agent/reporting/test_editorial_critique_delivery.py on the branch | 186 | 17 passed |
| tests/research_agent/reporting/test_plan_owned_manuscript_results.py | 179 | 3 passed, including the merged C36 source regression |
| tests/research_agent/integration/test_pipeline_write_critique_failsafe.py | 14 | Passed |
| tests/webserver/test_editorial_draft_with_open_items_projection.py | 63 | 4 passed |
| tests/governance/test_arch_measure.py | 13 | 35 passed |
| tests/governance/test_research_agent_module_graph.py with -m '' | 180 | 16 passed |
| tests/governance/test_figure2_versioned_ci.py with the v4 digest rebound in scratch | 181 | 24 passed |
| tests/research_agent/reporting/test_required_section_open_items.py | 12, 15 | Same refill-request assertion fails on branch and base. The actual request also includes Abstract. |

Scratch mutations of product guards

| Test case | Guard removed | Failure |
| --- | --- | --- |
| Methods | STRICT editorial retry after sentence removal | Typed stop instead of delivered draft |
| Limitations | STRICT editorial retry after sentence removal | Typed stop instead of delivered draft |
| Missing subsection | Subsection item recorded in the appendix and receipt | Subsection reason absent from outcome |
| Style | Truncation item recorded in the appendix and receipt | Style reason absent from outcome |
| Registered label | Host replacement recorded as an open item | Replacement reason absent from outcome |
| Critic fail-safe | Critic exception admitted as an open review item | Unclassified Critic stop instead of delivered draft |
| Unbound number | Numeric rejection classified as an integrity stop | Expected enforcement exception was absent |
| Unsupported result | Remaining STRICT rejection classified as an integrity stop | Expected enforcement exception was absent |
| Missing evidence | Unresolved-reference classification in Critic and binder | Expected unverified-evidence reason was absent |
| Tampered artifact | Bound link checked against verified evidence | Expected enforcement exception was absent |
| Tampered ledger | Current evidence authority snapshot checked before export | Expected enforcement exception was absent |
| Unknown internal code | Raw code in the terminology audit classified as integrity | Expected enforcement exception was absent |
| Unlabelled variable code | Reader-label integrity finding carried into the stop | Expected unregistered-code reason was absent |
| Causal claim | Causal assertion linked to associational evidence blocked | Expected enforcement exception was absent |
| Registered-result conflict | Adjustment-set conflict carried into the stop | Expected enforcement exception was absent |
| Demo source and Critic | Critic-only nonnumeric prose removal, and separately public-identifier recognition | Each mutation blocked the expected draft |
| Missing PDF | Finished draft required a verified PDF receipt | Outcome was draft instead of the expected stop |

The supplied Methods artifact directory was empty, so that shape was replayed synthetically. The subsection archive confirmed the missing subsection finding. The archived demo critique predates C36. The synthetic replay used the merged code and preserved its registered source statement. The checked-in Figure 2 manifest retains its original digest under the benchmark constraint.
