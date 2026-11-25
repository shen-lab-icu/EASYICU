STATUS: DONE

## Changes

- `tests/benchmarks/figure2_canonical9/successor_v4/test_paper_rubric_v4.py` pins the committed digest, checks the archived scorer, and tests tip refusal or acceptance against the computed digest.
- `tests/governance/test_figure2_versioned_ci.py` checks the archive-loaded authority status, rubric reference, and delegated owners.
- `tests/support/figure2_seal.py` owns the module-scoped archive of `bf717c8e88670e8fd60755891084317eadf4ee83`, the seal pins, import-origin validation, and teardown.
- `tests/support/figure2_versioned_ci.py` adds the seal tests to the required collection. The historical mapping retains its original node IDs.
- `KNOWN_FAILURES.md:25` is CLOSED by C206 (S2641). The product diff is 0 LOC.

## Failing first at c86407a24

- `test_paper_rubric_v4.py::test_committed_v4_manifest_binds_the_current_full_scorer_tree` compared the sealed digest with the tip digest. pytest exit 1, 36 passed, 1 failed.
- `test_figure2_versioned_ci.py::test_current_manifest_is_engineering_only_and_covers_delegated_owners` called the tip loader and hit the scorer-tree digest mismatch. pytest exit 1, 23 passed, 1 failed.
- `test_test_organization.py` — pytest exit 1, 8 passed, 3 failed. Owner directory, cross-test imports, and Node argv are the existing failures in `KNOWN_FAILURES.md:27`.

## Test commands and results

Each file used `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD ~/easyicu_dev9/venv311/bin/python -m pytest -q -p no:cacheprovider --tb=short --basetemp=$TMPDIR/bt_<run> <file>`. Base and seal comparison runs used scratch archives as their working directories.

- `tests/benchmarks/figure2_canonical9/successor_v4/test_paper_rubric_v4.py` — pytest exit 0, 39 passed, 0 failed
- `tests/governance/test_figure2_versioned_ci.py` — pytest exit 0, 24 passed, 0 failed
- `tests/governance/test_static_architecture_policy.py` — pytest exit 0, 2 passed, 0 failed
- `tests/governance/test_research_agent_module_graph.py` — pytest exit 0, 16 passed, 0 failed (`-m ""`).
- `tests/governance/test_repository_hygiene.py` — pytest exit 0, 5 passed, 0 failed
- `tests/governance/test_arch_measure.py` — pytest exit 0, 35 passed, 0 failed
- `tests/governance/test_test_organization.py` — pytest exit 1, 8 passed, 3 failed
- `tests/research_agent/core/test_package_dependency_directions.py` — pytest exit 0, 7 passed, 0 failed
- `tests/research_agent/authority/test_execution_kernel_identity.py` — pytest exit 0, 9 passed, 0 failed
- `lint-imports --no-cache` and `ruff check --no-cache src tests` — both exit 0.

| Additional v4 file | Product tip | Base c86407a24 | Sealed archive |
| --- | --- | --- | --- |
| `tests/benchmarks/figure2_canonical9/successor_v4/test_bench_sealer.py` | pytest exit 1, 3 passed, 21 failed | pytest exit 1, 3 passed, 21 failed | pytest exit 0, 24 passed, 0 failed |
| `tests/benchmarks/figure2_canonical9/successor_v4/test_scoring_inputs.py` | pytest exit 1, 2 passed, 39 failed | pytest exit 1, 2 passed, 39 failed | pytest exit 0, 41 passed, 0 failed |
| `tests/benchmarks/figure2_canonical9/successor_v4/test_scoring.py` | pytest exit 1, 2 passed, 45 failed | pytest exit 1, 2 passed, 45 failed | pytest exit 0, 47 passed, 0 failed |

## Scratch mutation proof

| Mutation | Failing test and assertion |
| --- | --- |
| Flip one hex digit of the pinned digest | `test_committed_v4_manifest_records_the_sealed_digest` — pytest exit 1, 0 passed, 1 failed. Manifest digest equality failed. |
| Remove the scorer-tree digest comparison in `verify_figure2_paper_rubric` | `test_committed_v4_manifest_refuses_a_tip_that_differs_from_the_seal` — pytest exit 1, 0 passed, 1 failed. The expected `ValueError` was never raised. |
| Archive the tip in place of the seal | `test_committed_v4_manifest_binds_the_current_full_scorer_tree` and `test_current_manifest_is_engineering_only_and_covers_delegated_owners` — each pytest exit 1, 0 passed, 1 failed. The subprocess success check failed at the loader's digest mismatch. |
| Force tip `PYTHONPATH`, then remove the import-origin assertion and rerun | `test_committed_v4_manifest_binds_the_current_full_scorer_tree` — both runs pytest exit 1, 0 passed, 1 failed. The origin assertion caught the first run. The loader's digest check caught the run with the origin assertion removed. |

- With a missing commit object, the archive fixture failed and named the requested commit. With the seal as the local tree, the tip-refusal test exercised the acceptance branch, pytest exit 0, 1 passed, 0 failed.
- The rubric run used `/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_206/tmp/bt_after_test_paper_rubric_v4.py/figure2-v4-seal`. Teardown removed the archive.

## CI depth and limits

- `.github/workflows/ci.yml:103` uses `fetch-depth: 0` for the full suite, which supplies the ancestor seal commit. The historical job also uses full history at `.github/workflows/ci.yml:261`. A shallow checkout missing the object fails explicitly.
- The targeted CI collection check retained the 149 historical mappings and required both supplemental seal checks.
- The adjacent v4 failures reproduced at the base and remain merge-batch blockers under S2025. The full segmented suite was outside the unit run. No manuscript gate changed, so the manuscript corpus was not replayed.
