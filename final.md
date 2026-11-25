STATUS: DONE

Replay failures (`test_owner_coverage_replay.py:731`, `:758`, `:771`): product defect.
Commit b27fed9b1 changed the unknown-definition message to append suggestions
(`src/easyicu/resources.py:267`); the old replay regex consumed the punctuation.
The original contract in 5ab582e08 requires missing validation context only
when registering the actual identifier makes the whole plan validate
(`tools/owner_coverage_replay.py:522`). The fix extracts the structured error's
exact identifier; it retains revalidation and legacy message fallback.

Sparse export cases (`tests/core/test_sparse_source_exports.py:302`): stale
expectation. Commit 426207c134 established typed axes for empty longitudinal
exports (`src/easyicu/api/extraction.py:8387`), called by web publication
(`src/easyicu/webserver/dataio.py:2909`). The synthetic Sepsis export is empty;
the direct-loader comparison retained object axes. The test now supplies the
published empty-axis schema and still compares the entire frame and dtype.
The parameters are wide-column batch sizes, not worker counts.

Changes: `tools/owner_coverage_replay.py`,
`tests/core/test_owner_coverage_registry_errors.py`,
`tests/core/test_sparse_source_exports.py`, and this report. No execution-kernel
member or export implementation changed; real export bytes, dtypes and r14
rows/hashes are unaffected by this patch. No gate was added or tightened;
archived corpus replay is not applicable.

Failing-first: before the fix, the owner replay file and the new registry test
failed; the sparse file failed before its expectation was updated. All pass now.
Mutation proofs (mutations performed only in `$TMPDIR/mutation_copy`):
from that directory use `PYTHONPATH="$TMPDIR/mutation_copy/src:$TMPDIR/mutation_copy:$RUN_WW3_GUARD"`
and `~/easyicu_dev9/venv311/bin/python -m pytest <test-node> -q --tb=short --basetemp="$TMPDIR/bt_mut_<name>"`.
| Test | Removed guard | Failing assertion | Result |
| --- | --- | --- | --- |
| `test_registry_error_preserves_the_exact_identifier` | structured exception identifier extraction | exact identifier tuple | FAIL as required |
| `test_populated_source_keeps_antibiotic_owned_infection_times[2]` | empty longitudinal axes typing | `assert_frame_equal` dtype | FAIL as required |
| `test_populated_source_keeps_antibiotic_owned_infection_times[8]` | empty longitudinal axes typing | `assert_frame_equal` dtype | FAIL as required |

Tests use `PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD"` and
`~/easyicu_dev9/venv311/bin/python -m pytest <file> -q --tb=no
--basetemp="$TMPDIR/bt_<name>"`, one file per command. PASS:
`tests/core/test_owner_coverage_replay.py`,
`tests/core/test_owner_coverage_registry_errors.py`,
`tests/core/test_sparse_source_exports.py`;
`tests/governance/test_static_architecture_policy.py`,
`tests/governance/test_research_agent_module_graph.py`,
`tests/governance/test_repository_hygiene.py`,
`tests/governance/test_arch_measure.py`,
`tests/research_agent/core/test_package_dependency_directions.py`,
`tests/research_agent/authority/test_execution_kernel_identity.py` (governance
and dependency commands also used `-m ''`).
`tests/core/test_bucket_storage_b6.py`: PASS.
Ruff: `~/easyicu_dev9/venv311/bin/python -m ruff check tools/owner_coverage_replay.py tests/core/test_owner_coverage_registry_errors.py tests/core/test_sparse_source_exports.py` PASS.
The default pytest marker excludes slow tests in the core files. The full
segmented suite was not run: this unit restricts pytest to named and adjacent
files; the lead's merge-batch gate remains outstanding.
An unrelated untracked lead addendum appeared during the run and was left untouched.
