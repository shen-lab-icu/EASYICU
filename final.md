STATUS: DONE

## Decision (a) and changes

- The C45 diff from `87af0bef1` to `9106ea5b5` explicitly enables interning for the outline in `src/easyicu/research_agent/agents/progressive_payload.py:1336`. The interner writes shared definitions into root `$defs` in `src/easyicu/research_agent/providers/strict_json_schema.py:274`.
- The empty-roster decision field resolves to an array with `items` and `maxItems: 0`. The offline audit passed Draft 2020-12 and the local strict-schema and planner-wire validators. They checked closure, required keys, supported keywords, root-only `$defs`, and local reference targets. The compact document was smaller and its expanded schema matched the pre-interning schema in each case.
- `tests/support/schema_refs.py:6` resolves local definition chains. `tests/research_agent/providers/test_a_model_service_fault_is_retried_and_named.py:123` checks the resolved array and its item schema, the required and closed object contract, the exact empty array without design cards, and the card-only citation enum when cards exist.
- This test-only change adds no manuscript gate, so S2023 replay did not apply. Provider validation used offline checks and fake transports. The lead's full segmented run is outside this unit's pytest scope.

## Failing first and S2015 scratch mutations

- The baseline provider file failed at its original line 127 for `[None-citations1]` because the assertion looked for `items` directly on a `$ref`. The complete provider file passed after the repair.
- Removed `items` from the serialized decision array. Explicit no cards with citations, empty citation roster, and card plus background citation each failed `isinstance(decisions.get("items"), dict)` at line 134.
- Removed `maxItems` from the serialized empty array. Explicit no cards with citations and empty citation roster each failed `decisions.get("maxItems") == 0` at line 139.
- Removed the serialized target `$defs` entry. The empty citation roster failed `assert name in definitions` at `tests/support/schema_refs.py:19`.
- Removed `additionalProperties: false` from the serialized candidate. All parametrizations failed `assert_closed_json_schema(schema)` at line 135 with `strict object permits additional properties`.
- Replaced the design-card roster with the full citation roster in the producer. The card plus background citation case failed the exact citation enum assertion at line 145. Each mutation ran against a scratch copy and was excluded from the commit.

## Commands and results

- Each pytest invocation used `PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" ~/easyicu_dev9/venv311/bin/python "$TMPDIR/c62_offline.py" pytest -q -p no:cacheprovider --basetemp="$TMPDIR/bt_<n>" <file>`, with one file per command. The scratch launcher denies IP sockets and, for mutation runs only, loads the scratch producer module.
- `tests/research_agent/providers/test_*strict*` matched no files. `tests/research_agent/core/test_strict_json_schema.py` and `tests/research_agent/providers/test_a_model_service_fault_is_retried_and_named.py` passed.
- Provider passes under `tests/research_agent/providers/` include `test_codex_app_server_account_client.py`, `test_llm_client.py`, `test_cli_agent_llm_client.py`, `test_anthropic_messages_client.py`, `test_provider_hard_stop.py`, `test_provider_capability_probe.py`, `test_provider_portability.py`, `test_provider_factory.py`, and `test_request_receipt_metadata.py`.
- `tests/research_agent/providers/test_candidate_outcome_literature.py` reproduced the same baseline red before and after. At line 55, `TimeWindow.anchor` rejects the unresolved care-unit anchor. The file and its production dependencies received no edits.
- Planning passes under `tests/research_agent/planning/` include `test_progressive_planner_checkpoints.py`, `test_progressive_module_repair.py`, and `test_outline_retry_journal.py`. The strict planner-wire contract in `test_planner_wire_compatibility.py` passed with `-k 'not test_supervised_metadata_worker_sends_and_accounts_exact_wire'`. That case requires a loopback HTTP listener and was denied by the offline launcher at line 221.
- Governance passes under `tests/governance/` include `test_static_architecture_policy.py`, `test_research_agent_module_graph.py` with `-m ""`, `test_repository_hygiene.py`, and `test_arch_measure.py`.
- `tests/research_agent/core/test_package_dependency_directions.py` and `tests/research_agent/authority/test_execution_kernel_identity.py` passed.
- `~/easyicu_dev9/venv311/bin/ruff check --no-cache tests/research_agent/providers/test_a_model_service_fault_is_retried_and_named.py tests/support/schema_refs.py` and `git diff --check` passed.
