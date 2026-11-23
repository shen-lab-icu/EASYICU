STATUS: STOP existing-test edits require explicit authorization; archive input unavailable

Partial work: `tools/check_unrounded_count_comments.py`,
`tools/unrounded_count_comments_allowlist.json`,
`tests/governance/test_no_unrounded_count_comments.py`, and
`docs/release_checklist.md`. The checker emits privacy-rounded counts and
fails the release check on unallowlisted hits. Existing comments are unchanged.
The repository-wide assertion remains a private draft because it fails until
cleanup; the committed synthetic tests pass.

Before / after (unchanged; counts rounded, small counts suppressed):
- strict: src 40; tests 50; tools <10; scripts <10.
- broad: src 120; tests 150; tools <10; scripts <10.
- allowlisted sealed `src/easyicu/research_agent/authority/evidence_store.py`:
  strict <10, broad <10; reason: sealed; reseal needed.
- allowlisted lead-owned `src/easyicu/webserver/static/js/screens-guided-pi.js`
  and `src/easyicu/webserver/static/js/screens-guided-pi-confirmation.js`:
  each strict <10 and broad <10; reason: lead-owned.

Failing-first: the new tests failed without the checker in the initial and
reconstructed baseline; all retained synthetic tests pass with the checker.
Mutation proof in a private scratch repository:
- matcher grouped, sample, Chinese: forcing the matcher false failed each
  corresponding expected-true assertion.
- matcher decimal, rounded, version, year, line: forcing the matcher true failed
  each corresponding expected-false assertion.
- modes/exclusions: forcing the matcher false failed the expected-true assertion.
- comment extractors: removing Python extraction failed its length assertion.
- draft repository assertion: injecting a synthetic unrounded source comment
  made the subprocess return-code assertion fail.

Verification used the prescribed Python and PYTHONPATH; pytest commands used
`-q` and separate private `--basetemp` directories:
- `pytest tests/governance/test_no_unrounded_count_comments.py`: pass retained
  tests; the full draft failed its repository assertion on existing hits.
- `pytest tests/governance/test_static_architecture_policy.py`: pass.
- `pytest tests/governance/test_research_agent_module_graph.py -m ""`: pass.
- `pytest tests/governance/test_repository_hygiene.py`: pass.
- `pytest tests/governance/test_arch_measure.py`: pass.
- `pytest tests/research_agent/authority/test_execution_kernel_identity.py`: pass.
- Ruff and compileall on the touched Python files: pass; no JS changed.
- Broad working-tree and `--ref HEAD` checks: fail on unallowlisted hits.
- Offline `tools/replay_manuscript_gates.py --audit-only` could not run without
  corpus/run inputs; newly blocked manuscripts and delivery changes are unknown.
  The release preflight gate was added; manuscript gates were not changed.

Not completed: comment/docstring cleanup, passing repository assertion, and
archived corpus comparison. No source modules or existing tests were edited.
