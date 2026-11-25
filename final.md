STATUS: STOP — cross-test import remains; complete validation is constrained

Changes (tests and test tooling only):
- `tests/governance/test_test_organization.py`: register the evo and pi-engine owners.
- `tests/support/pi_skills.py`: share skill constants and parsing helpers.
- `tests/pi_engine/test_pm2_skills.py`: use shared helpers and the Node runner.
- `tests/pi_engine/test_u4_skill_triggers.py`: import shared helpers.
- `tests/pi_engine/test_xr2_replication_skills.py`: import most shared helpers; one cross-test import remains.
- `tests/support/node.py`: support stdin data, existing script files, and background script-file processes.
- `tests/webserver/copilot/test_pi_copilot_node_extended.py`: cover each new runner mode.
- `tests/pi_engine/test_c197_sandbox_literature.py`: route the flagged Node program.
- `tests/pi_engine/test_pm7_harness.py`: route the flagged module programs with stdin.
- `tests/pi_engine/test_pmr_roles_and_workflow.py`: route the flagged module program.
- `tests/pi_engine/test_pmr_subagent_guard.py`: route the flagged CLI invocation.
- `tests/pi_engine/test_t1_catalog_contract.py`: route the flagged Node program.
- `tests/pi_engine/test_w3_subagents.py`: route the flagged CLI and background invocations.

The remaining shared pattern is frozen in `tests/governance/benchmark_vocabulary_only.tsv` and `tests/governance/test_held_out_sources_stay_closed.py`. Moving it requires updating both the manifest and its frozen expected owner, but that existing governance test is outside the authorized edit scope. `KNOWN_FAILURES.md` is unchanged.

Counts are rounded to ten; nonzero counts below ten are suppressed. Each pytest command used `~/easyicu_dev9/venv311/bin/python -m pytest <file or selected test> -q -p no:cacheprovider --basetemp=$TMPDIR/<unique name>` with the requested `PYTHONPATH`; module-graph also used `-m ""`. Before → after results:
- organization: pytest exit 1, passed suppressed, failed suppressed → exit 1, 10 passed, failed suppressed.
- replication skills: pytest exit 0, passed suppressed, 0 failed → exit 0, passed suppressed, 0 failed.
- skill triggers: pytest exit 0, 20 passed, 0 failed → exit 0, 20 passed, 0 failed.
- skills: pytest exit 0, 30 passed, 0 failed → exit 0, 30 passed, 0 failed.
- catalog contract: pytest exit 0, passed suppressed, 0 failed → exit 0, passed suppressed, 0 failed.
- roles and workflow: pytest exit 0, passed suppressed, 0 failed → exit 0, passed suppressed, 0 failed.
- harness bridge-input test only: pytest exit 0, passed suppressed, 0 failed → same.
- literature nudge test only: pytest exit 0, passed suppressed, 0 failed → same.
- subagents static test only: pytest exit 0, passed suppressed, 0 failed → same.
- subagent guard: not run; whole-file before/after comparisons for the selected-test files were not made.
- New Node-mode tests: individual base-helper runs exit 1; after, pytest exit 0, passed suppressed, 0 failed.
- Existing Node-helper owner file: pytest exit 0, passed suppressed, 0 failed.
- No skips appeared in the recorded baseline or after summaries; counts suppressed above do not establish exact equality.
- Static architecture and repository hygiene: each pytest exit 0, passed suppressed, 0 failed.
- Module graph: pytest exit 0, 20 passed, 0 failed; architecture measure: pytest exit 0, 40 passed, 0 failed.
- `lint-imports`: exit 0. `ruff check .`: exit 1 with diagnostics outside the changed files; scoped ruff check: exit 0.

Scratch mutation proofs (clean test exit 0; each mutant exit 1):
- Remove evo owner: owner-directory assertion fails.
- Add a cross-test import: cross-import assertion fails.
- Restore a direct Node argv program: Node-routing assertion fails.
- Remove stdin-data handling: module-input stdout assertion fails.
- Remove background script-file handling: process wait assertion fails.
- Remove script-file handling: CLI argument stdout assertion fails.

Full pi-engine/evo runs were not made: some tests read patient-shaped records or signal process groups without the required command-line check. No manuscript gate was changed, so manuscript replay was not run. No production files, ratchets, or sealed files were changed.
