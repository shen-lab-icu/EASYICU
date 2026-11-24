STATUS: DONE
Path B landed under the supervisor fallback because scratch receipt reissue changed the scored safety request digest outside the two allowed masks.

## Rebind and governance record

The blanket roster in `benchmarks/figure2_canonical9/successor_v4/paper_rubric_v4.py:83` picked up new package modules, and the loaded manifest rejected the stale list at `paper_rubric_v4.py:143`. The rebind changes only `scorer_core_files` and `scorer_tree_sha256` in `benchmarks/figure2_canonical9/figure2_paper_rubric_v4.json`. The roster goes from 1,620 to 1,624 with no removals. The additions are new modules from `git log --diff-filter=A eb6e409a6..b7aa8c384`.

| Added path | Introducing commit |
| --- | --- |
| `src/easyicu/concepts.py` | `b27fed9b1` |
| `src/easyicu/research_agent/reporting/manuscript_answer_coverage.py` | `58679df4b` |
| `src/easyicu/webserver/pi_copilot/baseline_plan_decision.py` | `362efa863` |
| `src/easyicu/webserver/typed_choices.py` | `f0c47843c` |

- The scorer-tree digest at `eb6e409a6` was `80115fda1473602ac95dfee551f788977e7ff642060ec3658bfb8c0244c96dc1`.
- The rebound scorer-tree digest is `365e3cf6e4dd727199f409a3c9cf774d4da2c5308d23d861aa545885b51e5efa`.
- The 2026-11-24 supervisor fallback retains the blanket policy in `successor_v4/README.md:17`. Historical receipts remain bound to `eb6e409a6`. The rebound loader refused original C119 receipts with `SCORING_INPUT_AUTHORITY_INVALID`.

## Offline parity

Only `rubric_manifest_sha256` and `scorer_tree_sha256` were masked on scorecards. C163-style replay used the original manifest in scratch and substituted its roster and tree-digest comparisons. Run authority and safety receipt validation executed normally. The standalone builder used the verified rebound manifest.

| Input | Result |
| --- | --- |
| Path A, C119 accepted, adverse and empty-plan cases | Reissue and deterministic replay verified. The safety scorer includes `request_sha256` in the scorecard payload at `successor_v4/scoring.py:318` and the issuer recomputes it at `successor_v4/safety_issuer.py:501`. Masked bytes differ. |
| Path A, C119 missing receipt | Identical refusal bytes. |
| Path B, standalone builder | Identical with both masks under the rebound manifest. |
| Path B, 53 projected evaluator calls | Identical scorecards and refusals with historical authority. |
| Path B, all archived C119 cases | Identical attempts with historical authority. The original archive fingerprint verified before and after. |

Scratch evidence includes `c164c-archive-comparison-detail.json`, `fallback-parity-summary.json`, and `fallback-original-binding-refusals.json`. Historical Canonical9 data bundles were unavailable offline.

## Test commands and results

Per file, `PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD:$TMPDIR" ~/easyicu_dev9/venv311/bin/python -m pytest -q -m '' -p no:cacheprovider -p c164c_offline --tb=no --disable-warnings --basetemp="$TMPDIR/bt_<label>" <file>`.

| File or group of separate file commands | Result |
| --- | --- |
| `tests/governance/test_figure2_versioned_ci.py` | Base 1 failed, 23 passed. Rebound 24 passed. |
| `tests/benchmarks/figure2_canonical9/successor_v4/test_paper_rubric_v4.py` | Base 11 failed, 26 passed. Rebound 37 passed. |
| V4 `test_bench_sealer.py`, `test_scoring_inputs.py`, `test_scoring.py` | 24, 41, 47 passed respectively. |
| `tests/benchmarks/figure2_canonical9/test_realrun_authority.py` | 96 passed. |
| Governance static architecture, module graph, hygiene, architecture measurement, resource baseline | 2, 16, 5, 35, 9 passed respectively. |
| `test_package_dependency_directions.py`, `test_execution_kernel_identity.py` | 7 and 9 passed. The 578-path Runner manifest matches the base byte for byte. |
| Tip evaluator acceptance, bench integration, input binding v2, input freeze v1, v2 history, rubric v1, safety issuer | 23, 29, 5, 14, 1, 18, 35 passed respectively. |
| Pinned v3 tree `cde6fe4e820564c99275f82d1519cdef7eed6bff`, all `evaluator/test_*.py` files | `acceptance` 23, `bench_integration` 29, `bench_sealer` 24, `input_binding_v2` 5, `input_freeze_v1` 14, `paper_rubric_v2_history` 1, `paper_rubric_v3` 37, `rubric_v1` 18, `safety_issuer` 35, `scoring` 47, `scoring_inputs` 41 passed. |
| Ruff on evaluator, kernel and governance Python companions, JSON parse, and `git diff --check` | Passed. |

Path B changes no tests or guards. Scratch results for the discarded Path A tests follow.

| Discarded governance parameter | Failing first and mutation proof |
| --- | --- |
| `new_imported_module` | Failed at base. Removing membership validation failed the required membership-error match. |
| `byte_change` | Failed at base. Removing tree-digest validation failed the expected digest exception. |
| `new_unimported_module` | Failed at base. Restoring blanket membership failed roster equality. |
| `new_edge_to_existing_module` | Failed at base. Removing membership validation failed the required membership-error match. |

Corpus replay was unnecessary because this rebind changes no manuscript gate. The full segmented suite is the merge-batch check and was outside these per-file unit runs.
