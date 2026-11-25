STATUS: DONE

## Changes
- New product modules (483 lines) under `src/easyicu/pi_engine/`: `tools_replication.py` 244, `replication_artifacts.py` 105, `validators_replication.py` 134.
- Existing engine files (final lengths): `contracts.py` 129, `guard.py` 307, `receipts.py` 120, `registry.py` 94, `tools_methods.py` 734, `tools_results.py` 489, `system_prompt.md` 16, `prompts/research_workflow.md` 42.
- Entry points (final lengths): `tools/pi_engine/gateway_pi.py` 299, `src/easyicu/webserver/pi_copilot/tools.py` 5704, `src/easyicu/webserver/pi_copilot/node_app/src/main.mjs` 2006. New `tests/pi_engine/test_xr_replicate.py` 359.
- Both hosts record successful guarded native calls. PI workflows request replication after the primary estimate. The replication group toggle controls visibility. The export manifest includes saved reports. The Results and Supplement validator returns advisory findings.

## Owners reused
- `src/easyicu/pi_engine/tools_data.py:118` and `:369` own the database roster and concept-table build. `src/easyicu/pi_engine/registry.py:62` owns guarded dispatch. `src/easyicu/pi_engine/tools_methods.py:697` owns native method execution.
- `src/easyicu/official_demo_sources.py:168` owns the source inventory. `src/easyicu/webserver/demo_source_storage.py:70` and `:295` own coordinates and verification. `tools/pi_engine/gateway_pi.py:60` uses the shared binding.
- `src/easyicu/pi_engine/receipts.py:107` wraps guarded host calls. `src/easyicu/research_agent/methods/sensitivity.py:54` owns random-effects pooling. `src/easyicu/pi_engine/tools_results.py:437` owns package manifests.

## Output schema
- Input is optional `estimate_ref` and `databases`. Default selection uses the first supported interval from the latest eligible fit. A sandbox primary returns `not_replicable/sandbox_primary`.
- `results/replication/<id>.json` and the tool result contain `schema_version`, `primary_database`, `primary_term`, `method`, primary effect and target `databases` keyed by source.
- Target fields include status, reason, rounded or suppressed n, estimate, CI, measure, concept gaps, direction agreement and CI overlap. Statuses are `replicated_estimate`, `not_estimable`, `concept_unavailable`, and `source_unavailable`.
- `pooled` contains DerSimonian–Laird, estimate and CI, I², tau², scale, measure and databases pooled, or a typed reason. `concordance` contains direction agreement, CI overlap and the verdict.

## Checks
- Used `~/easyicu_dev9/venv311/bin/python -m pytest <file> -q --tb=line --basetemp="$TMPDIR/bt_<n>"` with the specified PYTHONPATH. The new file had 24 failures against the base scratch copy and 24 passes against the candidate.
- All adjacent `tests/pi_engine/test_*.py` passed, individually. This includes `m1c_results`, `m4_{cancel_tree,copilot,endpoints,registry,workspace}`, `m5_{guard,sandbox}`, `pe8_carryover`, `pm1a_data`, `pm1b_methods`, `pm2_skills`, `pm3_validators`, `pm7_harness`, `pmp_paraphrase_set`, `pmr_{roles_and_workflow,subagent_guard}`, `w2_validators` and `w3_subagents`.
- Governance `test_{static_architecture_policy,research_agent_module_graph,repository_hygiene,arch_measure}.py` passed, with `-m ""` for the graph. `test_package_dependency_directions.py` and `test_execution_kernel_identity.py` passed.
- `lint-imports --no-cache`, scoped `ruff check --no-cache` and sidecar `node --check` passed. Repository-wide `ruff check --no-cache .` reported existing findings in unchanged scripts and `tools/formal/memgate.py`.
- `tools/pi_engine/run_engine_pi.sh DE1 <private-run> --stub --synthetic --config-json <toggle>` exported packages in both modes. The synthetic extractors fed the real guarded table/method tools. Enabled produced a verified replication artifact in the manifest, and disabled produced no replication artifact.
- Ran `tools/replay_manuscript_gates.py --corpus <corpus83/corpus.json> --scratch <private-dir> --output <report>` at base and candidate, using `--compare <base-report>` at candidate. Zero newly blocked manuscripts, zero delivery changes, zero reason changes. The archived pipeline replay produced zero deliveries at both tips and does not exercise the new PI advisory validator.

## S2015 scratch mutations
| Test | Removed safeguard and failed assertion |
| --- | --- |
| `test_replays_bound_typed_calls_and_discloses_gaps` | Mapping, missingness, build/fit suppression and exact population replay mutants each failed the corresponding status, gap, reason or argument assertion. |
| `test_suppression_and_guarded_artifact` | Native method projection removed. Guarded replication no longer returned success. |
| `test_guard_withholds_unsafe_artifact_before_writing` | Pre-write privacy verification removed. Expected `replication_artifact_unsafe` was absent. |
| `test_pool_and_heterogeneity_on_log_scale` | Log-scale pooling removed. Pooled estimate disagreed with the direct calculation. |
| `test_concordance` | Direction/overlap verdict calculation removed. Every parameter case failed its verdict assertion. |
| `test_sandbox_cannot_be_replayed_and_explicit_reference_survives` | Sandbox receipt exclusion removed. Expected `not_replicable` was absent. |
| `test_disabled_group_hides_replication`, `test_stub_harness_exports_with_replication_toggle` | Replicate group binding removed. Disabled catalog still had the tool and the disabled stub run wrote an artifact. |
| `test_validator_missing_evidence`, `test_validator_consistent_paraphrases` | Missing-evidence guard removed. Every case failed the expected advisory before an artifact existed. |
| `test_validator_contradicted_direction_and_concordance` | Contradiction check removed. Contradicted claim produced no finding. |
| `test_validator_unavailable_database` | Source status check removed. Expected unavailable-database finding was absent. |
| `test_typed_replay_has_no_code_input` | Extra-field rejection removed. Free-code input failed to return the expected schema error. |
| `test_failed_method_result_does_not_create_a_receipt` | Success-only receipt condition removed. Blocked call was recorded. |

## Open gaps
- The existing native build owner authorizes verified demos. Full-database replay remains outside that owner’s current support. Pooling reconstructs SEs from recorded intervals and assumes independent source estimates.
- The full segmented suite remains a lead merge-batch check. Unit tests followed the prescribed file scope.
