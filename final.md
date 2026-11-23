STATUS: STOP broad comment cleanup and its repository-wide governance assertion remain incomplete

The count checker still fails on unallowlisted broad hits. No broad-hit comments
were rewritten: distinguishing unrelated numbers from counts needs further work.
The identifier classification ceiling was measured, but exceeds the lead's
preliminary estimate and needs review before relying on the new check.

Files: `tools/check_comment_identifiers.py`, `tools/comment_identifier_config.json`,
`tools/id_provenance_allowlist.json`, `tools/check_unrounded_count_comments.py`,
`tools/unrounded_count_comments_allowlist.json`,
`tests/governance/test_comment_identifier_provenance.py`,
`tests/governance/test_no_unrounded_count_comments.py`, `docs/release_checklist.md`,
`src/easyicu/runtime/project_config.py`, `docs/evidence/partition_invariance/README.md`,
`tests/research_agent/data/README.md`, and this report.

Before / after (privacy-rounded; area totals include allowlisted files):
- strict: src 40 / 40; tests 50 / 50; tools <10 / <10; scripts <10 / <10.
- broad: src 120 / 120; tests 150 / 150; tools <10 / <10; scripts <10 / <10.
- Changed files by area: src <10; tests <10; tools <10; docs <10; scripts none.
- Existing Python: <10 files, all AST-identical after stripping docstrings. JS: none.
- Provenance entries: public_demo <10; synthetic 20; source file copied byte-for-byte.
- Distinct comment identifiers: public_demo <10; synthetic <10; dictionary 20;
  quantity <10; unclassified 20. The config records the measured ceiling.
- Checklist wires both checks; the count check still fails. No LOC baseline changed.

Failing-first: reconstructed pre-change scratch copies failed the identifier test
file because its checker was absent, and failed the directory-allowlist test because
its guard was absent. Both governance files pass after the changes.

Mutation proofs, each in a scratch copy, produced assertion failures:
- provenance/dictionary classification guards: expected category-list assertion.
- date exclusion and quantity guard: expected quantity-list assertion.
- unclassified guard: expected unclassified-category assertion.
- ceiling guard: expected failure-status assertion; injected identifier also made
  the repository test fail, and passed when the ceiling guard was removed.
- allowlist digest guard: expected failure-status assertion.
- directory prefix and boundary guards: positive and negative membership assertions.
- count matcher guard: mode assertions; injected unrounded comment made the
  broad command fail and passed when the matcher guard was removed.

Verification used the prescribed interpreter and PYTHONPATH, with one pytest file
per process and a private basetemp. `~/easyicu_dev9/venv311/bin/python "$TMPDIR/run_checks.py"` passed:
- `tests/governance/test_no_unrounded_count_comments.py`
- `tests/governance/test_comment_identifier_provenance.py`
- `tests/governance/test_static_architecture_policy.py`
- `tests/governance/test_research_agent_module_graph.py` with `-m ""`
- `tests/governance/test_repository_hygiene.py`
- `tests/governance/test_arch_measure.py`
- `tests/research_agent/authority/test_execution_kernel_identity.py`
- `tests/core/test_runtime_configuration.py`
- `tests/core/test_seal_publication_run_start.py`
- `tests/governance/test_release_hardening_p0.py`
The governance files were rerun after their final edits and passed. Ruff,
compileall, diff whitespace, allowlist byte comparison, and identifier audit passed.
Node check was not applicable. No kernel membership change; corpus replay was not
required by this unit. The unresolved broad cleanup prevents DONE.
