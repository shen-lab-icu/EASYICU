STATUS: DONE

## Implementation

- Added `src/easyicu/pi_engine/discovery_safeguards.py` (496 lines) and `validators_discovery.py` (102 lines within the same directory). The new product modules total 598 lines.
- Updated `registry.py` (140 lines), `contracts.py` (129), and `system_prompt.md` (16) in the PI engine, `tools/pi_engine/stub_model_pi.py` (61), and added `tests/pi_engine/test_im2_safeguards.py` (283).
- Dispatch observes requests directly because run receipts lack table columns and method arguments. An ordered receipt records a build request before execution and a completion only on successful output. Frozen classification requires the exact hash, normalized method and table design, and the discovery source. An earlier request for the same registered outcome on that source counts conservatively even across table names. Discrepancies report fields without rejecting the method call.
- Reused the PI table/method schemas, guard, receipts, workspace locking and validator feedback, EasyICU concept and database registries, canonical JSON, the target-trial contract and effect-scale nulls. BH uses `research_agent/methods/multiple_testing.py` and was checked against statsmodels.
- `results/specs/<idea>.json` stores the immutable spec. `results/ideas/ledger.jsonl` has attempt events with idea, spec hash, classification, changed fields, outcome-read order, primary estimate or reason, confirmation status, and start/end timestamps. Confirmation events reference the attempt and append the status and negative-control result. Summary returns `attempts`, `adjustment`, `attempts_by_number` with q-value/status, and `confirmed_discoveries`. Missing primary p-values have an unset q-value.
- The advisory checker compares the ledger to structured manuscript disclosure fields `idea_id`, `attempts`, `confirmation_status`, and `adjustment`. It also recognizes English and Chinese prose.
- Disable all safeguards with `disabled_tool_groups=["safeguards"]`. Independently disable `pe_idea_register`, `pe_spec_freeze`, `pe_methods_*` (specific name or `methods` group), `pe_spec_confirm` or its delegated `pe_replicate_across_dbs`, and `pe_results_write_manuscript` or `pe_validators_discovery` via `disabled_tools`. `pe_ledger_summary` can also be disabled individually.
- Confirmation delegates the frozen `spec`, `spec_hash`, `discovery_db` and independent `confirmation_dbs`. C192 is absent at this tip. The stub dispatch and typed `replication_unavailable` branch passed. Live replication remains unverified.

## Verification

- Used the specified venv and `PYTHONPATH`. Ran `python "$TMPDIR/pytest_record.py" RECEIPT FILE --basetemp="$TMPDIR/bt_<n>" --tb=short -q -p no:cacheprovider` per file, adding `-m ""` for the module graph. The scratch base overlay failed every new test, and the current tree passed each test.
- Passed all `tests/pi_engine/test_*.py` files individually, including data, methods, results, guard, registry, sandbox, harness, validators, workflow and subagents.
- Passed `test_static_architecture_policy.py`, `test_research_agent_module_graph.py`, `test_repository_hygiene.py`, `test_arch_measure.py`, `test_package_dependency_directions.py`, `test_execution_kernel_identity.py`, `lint-imports --no-cache`, and `ruff check --no-cache src tests tools/pi_engine/stub_model_pi.py`.
- Ran `tools/pi_engine/run_engine_pi.sh DE1 RUN --stub --synthetic` in separate private directories, with `--config-json '{"engine":"pi","disabled_tool_groups":["safeguards"]}'` for the off run. Both exported and passed the package/privacy check. The on arm wrote the spec and a linked ledger entry for the expected synthetic method failure. The off arm had neither safeguard artifact.
- Replayed the archived corpus offline with `tools/replay_manuscript_gates.py --corpus CORPUS --proof-root PROOFS --scratch SCRATCH --output REPORT`, comparing current to the base with `--compare BASE`. No manuscript gained a block or changed blocking reasons. Passed and watermarked draft totals matched the base and the pinned replay baseline.
- Full segmented testing remains with the merge batch. Unit execution was scoped to the requested files.

## Mutation proof

Each scratch mutation failed the indicated assertion in `test_im2_safeguards.py`. Every parameter case is covered.

| Product guard removed or replaced | Failing test assertion |
| --- | --- |
| Immutable frozen spec | Reject a changed spec under the same idea (107) |
| Unfrozen classification | Mark the pre-freeze result exploratory (113) |
| Method argument match and hash match, separately | Include both changed-field names (122) |
| Earliest outcome receipt order | Classify the earlier read as a deviation (131) |
| Frozen population comparison | Classify the altered population as a deviation (139) |
| Named replication dispatch and unavailable mapping, separately | Confirm through the stub (148) and disclose unavailability (158) |
| Append flag, null retention, failure retention, separately | Preserve bytes (172), create the null ledger (167), retain method failure (173) |
| BH correction, q-value threshold and confirmation filter, separately | Match reference q-values (191) and keep only the confirmed low-q result (194) |
| Negative-control null comparison and outcome swap, separately | Flag excluded null (201) and bind the control outcome to the same method (203) |
| Registered control check and absent-control disclosure, separately | Reject unknown concept (210) and return `not_declared` (213) |
| Prose and structured disclosure readers, separately | No findings across English, Chinese, and typed cases (225) |
| Missing-field, contradiction and adjustment-negation checks, separately | Expected finding for each omitted or contradicted field, including negated BH (251) |
| Group and tool catalog filters, separately | Hide group tools (259) and individually disabled tools (265) |
| Trusted hash projection and small-cell exclusion, separately | Guard passes freeze provenance (271) and withholds unsupported inference (281) |
