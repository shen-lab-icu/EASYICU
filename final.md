STATUS: STOP adjacent-import coverage is incomplete under this unit's pytest scope and data restrictions

Classification:
| Test | Class and finding |
|---|---|
| `test_populated_source_keeps_antibiotic_owned_infection_times[2]` | (c) Missing declared logical outputs were materialized as object nulls and changed representation on Parquet round-trip. |
| `test_populated_source_keeps_antibiotic_owned_infection_times[8]` | (c) Same defect. Base-guard mutation: `sparse_mutation.log`, `pytest exit 1, 53 passed, 2 failed, 0 skipped`; fixed: `sparse_final.log`, `pytest exit 0, 55 passed, 0 failed, 0 skipped`. |
| `test_release_archives_preserve_reviewer_contract_and_package_data` | (a) Offline build needs local build wheels; after supplying cached wheels the guard blocks a required archive member. `archive_guard.log`: `pytest exit 1, 2 passed, 1 failed, 0 skipped`; `archive_skip.log`: `pytest exit 0, 2 passed, 0 failed, 1 skipped`. The private `archive_guard_skip.py` plugin supplies the resource-specific skip; no test assertion was changed. |

Changed `src/easyicu/concept/__init__.py` to materialize missing declared logical columns as nullable booleans; added `tests/core/test_sparse_source_null_types.py`. No manuscript integrity gate was added or tightened.

Failing-first and mutation: new synthetic test failed on the base at its dtype assertion. Scratch copy `mutated_concept.py` removes the new declared-logical missing-column guard; `mutation_final.log`: `pytest exit 1, 0 passed, 1 failed, 0 skipped`; `regression_final.log`: `pytest exit 0, 1 passed, 0 failed, 0 skipped`.

Checks (logs live in the private directory; each starts with final HEAD):
- `run_pytest.py tests/core/test_sparse_source_exports.py -q --show-capture=no`: `sparse_final.log`, `pytest exit 0, 55 passed, 0 failed, 0 skipped`.
- `run_pytest.py tests/core/test_sparse_source_null_types.py -q`: `regression_final.log`, `pytest exit 0, 1 passed, 0 failed, 0 skipped`.
- `run_pytest.py tests/core/test_logical_concept_aggregation.py -q`: `logical_final.log`, `pytest exit 0, 60 passed, 0 failed, 0 skipped`.
- `run_pytest.py tests/governance/test_static_architecture_policy.py -q`: `governance_final.log`, `pytest exit 0, 2 passed, 0 failed, 0 skipped`.
- `run_pytest.py tests/governance/test_release_archive_contract.py -p archive_guard_skip -m '' --run-packaging -rs`: `archive_skip.log`, `pytest exit 0, 2 passed, 0 failed, 1 skipped`.
- `ruff check` on changed product/test and named files: `ruff_final.log`, `ruff exit 0`; `lint-imports --no-cache`: `dependency_final.log`, `dependency direction exit 0`.
- Adversarial pass checked deferred columns, nonlogical columns, declared logical missing columns and existing logical values: `adversarial_final.log`, `adversarial exit 0`.

NOTES:
| Rule | Result |
|---|---|
| (i) Plan first | `PLAN_LOC.md` in private directory predates code; `fmtloc_final.log`: `product fmtloc added 2, removed 0, net 2`; `test fmtloc 19`. |
| (ii) Stop threshold | Product did not reach the stop threshold; `fmtloc_final.log`: `fmtloc exit 0`. |
| (iii) Off-limits | No schema title, Turn-1 surface, catalog, dictionary, LOCK, scorer tree or sealed file was edited. |
| (iv) Broad suite last | Named files and directly related logical and architecture checks are listed above; other importing core files and full segmented suite were not run. The unit restricts pytest to named/adjacent files and bars MIMIC-III/CareVue, so required complete adjacent-import coverage remains unresolved. |

The initial exploratory scratch pytest collection errored before running tests; the subsequent probe used a direct private script. No network was used. Local wheelhouse and skip plugin are in the private directory.
