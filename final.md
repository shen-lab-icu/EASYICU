STATUS: STOP approved frozen references and archived manuscript corpus unavailable

Changes: `src/easyicu/concept/thesis_support.py` requires the absolute path in
`EASYICU_HOURLY_CONTRACT_PATH`; it retains the pinned digest and typed failures.
`tests/core/test_s732c105_hourly_contract_location.py` adds synthetic regressions.
The product projection and equivalence harness consume `read_hourly_contract`;
the manifest reports its digest. The harness separately pins hourly-core,
cohort, flat-table and source-module references. Release identifiers are unchanged.
Kernel membership matches the required baseline; thesis_support is a member.

Failing-first: all new tests and the existing home-isolation governance test
failed on the base with HOME isolated; all pass after the change.
Mutation proof, each in a scratch package copy (each named assertion failed):
- configured contract: misdirect configured path; expected parsed contract.
- unconfigured contract: remove configuration rejection; expected typed reason.
- missing contract: return success for unreadable file; expected typed error.
- wrong digest: remove SHA-256 comparison; expected typed error.
- relative path: remove absolute-path check; expected typed reason.
- home governance: reintroduce Path.home(); expected no offending module.

Test commands used `HOME="$TMPDIR" PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD"`
and `~/easyicu_dev9/venv311/bin/python -m pytest <file> -q --tb=no
--basetemp="$TMPDIR/<base>"`, with a separate base for every invocation:
- `tests/core/test_s732c105_hourly_contract_location.py` (bt_after): PASS.
- `tests/core/test_isolated_home_core_state.py` (bt_checks_0): PASS.
- `tests/core/test_s732sup2_thesis_support.py` (bt_checks_1): PASS.
- `tests/core/test_s732sup4_pinned_thesis_support.py` (bt_checks_2): FAIL;
  the isolated base fails the same test functions (bt_base_sup4_early).
  Approved pinned contract and harness sources are not available in this private
  workspace; rerun with those references explicitly configured and accessible.
- `tests/research_agent/core/test_package_dependency_directions.py` (bt_checks_3): PASS.
- `tests/governance/test_static_architecture_policy.py` (bt_checks_4): PASS.
- `tests/research_agent/authority/test_execution_kernel_identity.py` (bt_checks_5): PASS.
`ruff check src/easyicu/concept/thesis_support.py tests/core/test_s732c105_hourly_contract_location.py`: PASS.
`ruff check .`: FAIL in unchanged scripts and `tools/formal/memgate.py`.

The manuscript replay tool exists, but no archived corpus, proof root, or sealed
access specification was supplied. The hourly contract configuration and path
validation gates require lead replay against base; new blocks, reasons, and
changes in deliveries therefore remain unknown. The full segmented suite was
not run because this unit explicitly restricts pytest to named/adjacent files;
the merge batch must satisfy the full-suite/KNOWN_FAILURES rule.
