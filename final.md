STATUS: STOP Legacy M5 assertions require an authorized contract update before merge

## Changes

- `src/easyicu/pi_engine/` added/removed lines: `contracts.py` +2/−0, `guard.py` +11/−1, `registry.py` +4/−1, `sandbox.py` +14/−7, `tools_results.py` +131/−28, `skills/easyicu-deliverables.md` +1/−1.
- `tools/pi_engine/` added/removed lines: `deliverables_bridge.py` +81/−1, `gateway_pi.py` +21/−8, `pi_runner.mjs` +1/−0, `stub_model_pi.py` +2/−0.
- `tests/pi_engine/test_c197_sandbox_literature.py` added 210 lines. Existing tests were left intact as required by the unit.
- Sandbox exits carry an exception class or `unknown`. Stream rejections carry a fixed reason. The aggregate parser and guard rules still withhold unsafe output.
- The gateway binds the frozen run packet for offline search. Recording selected citation keys preserves packet entries in BibTeX. Explicit citation markers or populated Introduction/Background sections trigger incomplete-export feedback for an empty bibliography.
- The bridge excludes the internal replay script from analysis concatenation. The deliverable lineage projects data/method call status and structural arguments, with null `check_ids` when unknown.
- Reused `src/easyicu/pi_engine/guard.py:317` and the rendering owners `src/easyicu/research_agent/reporting/bibtex.py:173`, `src/easyicu/research_agent/reporting/latex.py:324`, and `src/easyicu/research_agent/reporting/pdf_render.py:195`.

## Failing first and mutation proof

Same new test file on the base scratch copy failed all 13 cases. All 13 passed on the unit branch. Each mutation below ran in a scratch copy and failed at the listed assertion.

| New test cases | Product guard or behavior removed | Assertion that failed |
|---|---|---|
| Crash, read-only / raised / unknown | Nonzero exit branch before parsing | `sandbox_failed` code |
| Invalid stream, stream / shape / label / count / statistic | Aggregate stream parser | `sandbox_output_rejected` code |
| Rows-like JSON | Aggregate stream parser | Guard status is blocked |
| Staged literature | Gateway packet binding / recorded-key selection in the writer | Verbatim abstract lookup / manuscript write succeeds |
| Empty bibliography, background / citation | Empty-bibliography export check / bibliography recovery instruction | Incomplete export with the typed reason / Node-selected nudge mentions bibliography |
| Standalone analysis and lineage | Replay exclusion / projection that omits raw arguments | Analysis excludes the replay import / lineage excludes numeric results and raw argument fields |

## Tests and replay

- For each file, ran `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD ~/easyicu_dev9/venv311/bin/python -m pytest -q --tb=line -p no:cacheprovider --basetemp=$TMPDIR/bt_<n> <file>`. Used a distinct base temp and `-m ""` for module graph.
- PI files passing, test count in parentheses: `test_c187_absence_semantics` (19), `test_c197_sandbox_literature` (13), `test_m1c_results` (9), `test_m4_cancel_tree` (3), `test_m4_copilot` (1), `test_m4_endpoints` (1), `test_m4_registry` (4), `test_m4_workspace` (4), `test_m5_guard` (31), `test_pe8_carryover` (4).
- Also passed `test_pm1a_data` (18), `test_pm1b_methods` (32), `test_pm2_skills` (29, including benchmark-phrase checks), `test_pm3_validators` (24), `test_pm7_harness` (20), `test_pmp_paraphrase_set` (8), `test_pmr_roles_and_workflow` (5), `test_pmr_subagent_guard` (7), `test_w2_validators` (91), `test_w3_subagents` (5), `test_w6_tools` (33), `test_xr_replicate` (24).
- `test_m5_sandbox.py` had 10 passes and 12 failures, all in the parametrized `test_blocks_unstructured_or_unsafe_output`. Its old assertions require the undifferentiated sandbox block code and empty feedback, and classify tracebacks as privacy blocks. Updating that test requires an exception to the new-files-only rule and mutation proof.
- Governance passed `test_static_architecture_policy` (2), `test_research_agent_module_graph` (16), `test_repository_hygiene` (5), `test_arch_measure` (35). Also passed `test_package_dependency_directions` (7) and `test_execution_kernel_identity` (9).
- `lint-imports --no-cache` and `ruff check` on changed Python files passed. The broader merge-batch suite was outside the unit's test list.
- `tools/pi_engine/run_engine_pi.sh DE1 "$TMPDIR/c197-stub-final" --stub --synthetic` completed. The harness `collect.json` has `five_artifacts_valid: true`. Delivered `analysis.py` ran independently with `python -I`, and the lineage contained a call projection.
- Ran `tools/replay_manuscript_gates.py --corpus <archive>/corpus83/corpus.json --scratch <private> --output <private>` offline at base and on the unit, using `--compare` against the base report. No manuscripts were newly blocked, no blocking reasons changed, and the delivery count was unchanged. The export check touched here is empty bibliography feedback.
