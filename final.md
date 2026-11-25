STATUS: DONE

Product fmtloc: suppressed (<10); within the cap, measured as the maximum added/deleted lines after Ruff formatting.
Changed: `src/easyicu/pi_engine/tools_data.py` uses `registered_source_config`; removed the resolved row in `KNOWN_FAILURES.md`; added `tests/pi_engine/test_c210_source_config_resolution.py`.

Before/after behavior (identical):
| Condition | Before and after |
|---|---|
| Registered demo, resolved sources | `positive_only_event` |
| Registered demo, unresolved sources | `missing_is_unknown` |
| Unregistered, normal modality check | `missing_is_unknown` |
| Unregistered, lookup forced by complete modality | `KeyError` from registry |

Failing first: the new characterization failed on the base source at its resolver-call assertion (pytest exit 1); the final test passes (exit 0).
Mutation proofs, scratch copy only:
| Test | Mutation | Failing assertion | Result |
|---|---|---|---|
| Reviewed-sites governance | Restore direct by-name lookup | No unreviewed lookup sites | exit 1 |
| New characterization | Pass a different database to resolver | Unregistered lookup must raise `KeyError` | exit 1 |

Per-file pytest: `~/easyicu_dev9/venv311/bin/python -m pytest -q -p no:cacheprovider --basetemp=$TMPDIR/bt_suite_<n> <file>`; module graph also uses `-m ""`. The final characterization was rerun after its final edit with `bt_after_final2`.
Counts below 10 are suppressed and other counts rounded to 10 under the privacy prefix; failed counts are suppressed. Each exit 0 indicates no pytest failures.
- tests/governance/test_source_config_resolution_sites.py: pytest exit 0, passed suppressed, failed suppressed
- tests/pi_engine/test_c210_source_config_resolution.py: pytest exit 0, passed suppressed, failed suppressed
- tests/pi_engine/test_c187_absence_semantics.py: pytest exit 0, passed 20 approx, failed suppressed
- tests/pi_engine/test_b3_replay_e2e.py: pytest exit 0, passed 10 approx, failed suppressed
- tests/pi_engine/test_c195_definitions.py: pytest exit 0, passed 20 approx, failed suppressed
- tests/pi_engine/test_c196_landmark.py: pytest exit 0, passed 10 approx, failed suppressed
- tests/pi_engine/test_c201_reporting.py: pytest exit 0, passed suppressed, failed suppressed
- tests/pi_engine/test_g3_rule_element_review.py: pytest exit 0, passed 20 approx, failed suppressed
- tests/pi_engine/test_g3_rule_elements.py: pytest exit 0, passed suppressed, failed suppressed
- tests/pi_engine/test_g6a2_skill_pointer.py: pytest exit 0, passed 20 approx, failed suppressed
- tests/pi_engine/test_im2_safeguards.py: pytest exit 0, passed 30 approx, failed suppressed
- tests/pi_engine/test_m4_copilot.py: pytest exit 0, passed suppressed, failed suppressed
- tests/pi_engine/test_m4_registry.py: pytest exit 0, passed suppressed, failed suppressed
- tests/pi_engine/test_pm1a_data.py: pytest exit 0, passed 20 approx, failed suppressed
- tests/pi_engine/test_xr_replicate.py: pytest exit 0, passed 20 approx, failed suppressed
- tests/governance/test_held_out_sources_stay_closed.py: pytest exit 0, passed 120 approx, failed suppressed
- tests/governance/test_static_architecture_policy.py: pytest exit 0, passed suppressed, failed suppressed
- tests/governance/test_research_agent_module_graph.py: pytest exit 0, passed 20 approx, failed suppressed
- tests/governance/test_repository_hygiene.py: pytest exit 0, passed suppressed, failed suppressed
- tests/governance/test_arch_measure.py: pytest exit 0, passed 40 approx, failed suppressed
- tests/research_agent/core/test_package_dependency_directions.py: pytest exit 0, passed suppressed, failed suppressed
- tests/research_agent/authority/test_execution_kernel_identity.py: pytest exit 0, passed suppressed, failed suppressed


`lint-imports`: exit 0. `ruff check src/easyicu/pi_engine/tools_data.py tests/pi_engine/test_c210_source_config_resolution.py`: exit 0.
No product gate was added or tightened, so the manuscript corpus replay rule does not apply.
The full segmented suite was not run: this unit permits only the named and adjacent test files; merge-level full-suite verification remains outstanding.
