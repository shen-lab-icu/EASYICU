STATUS: DONE

## Dependencies and scheduling

Product paths below are relative to `src/easyicu/research_agent/`.

- Writer inputs come from the execution plan, verified evidence digest, population instructions, and literature. Those inputs feed each section request. A successful earlier draft feeds the citation projection of later requests whenever it can change the evidence or literature menu. `reporting/write_phase.py:1445,1462,2113`, `reporting/manuscript_sections.py:965,1584`, `agents/reporting.py:177,184,195,361`, `agents/writer_digest_projection.py:176,234,274`.
- Independent first attempts run in bounded groups. The base loop waited for each section before dispatching the next. With a stable citation menu, Title and Keywords, Abstract, Introduction, Methods, Results, Discussion, Limitations, and Conclusion share no response input. The coordinator collects responses, retries, receipts, and checkpoints in section order. A request that can use new prefix citations waits. The assembled draft feeds quality repair, administrative text, binding, review, then delivery. `agents/reporting.py:310,370,416`, C154 `c154/final.md:49`, base `reporting/manuscript_sections.py:1527,1542` and tip `reporting/manuscript_sections.py:176,772,1469,1518,1531,1549,1561,1600,1625,1694`, `reporting/write_phase.py:4491,4979,4988`.
- Exposure grouping, when enabled, feeds the frozen context. Planning then uses two independent frozen-context products, the study-design brief and figure strategy. They overlap with the host's retrieved-context branch. That branch runs literature → hypothesis → know-how. The brief feeds the article contract. The brief, contract, and figure strategy feed the blueprint. Those products and the literature/know-how feed plan generation and validation. Persistence stays in its original order. `pipeline.py:3277,3303,1158,1254,1305,3462,3482,3490,3509,3532,3551,3573,3592,3712,3735`, `orchestration/workflow.py:2419`.
- Monolithic planning returns a complete candidate. Family-spec materialization takes the declared spec into the host compiler and acceptance. Model dependencies retain their sequence. Progressive outline → foundation → each compiled prefix → next step → acceptance. A rejected plan or section feeds its next repair. Plan → human review → execution → Write → finalization. `pipeline.py:2473,2500`, `agents/progressive_planner.py:3905,3915,3924,4526,4713,3436,3575,4995,5019`, `orchestration/workflow.py:872,887,1381,1399,1402,2452`.
- Set `EASYICU_SCIENTIFIC_STAGE_CONCURRENCY=1` for serial mode. Default is `3`. Ordered mocks and active run stop-loss reservations keep serial dispatch. The ledger reserves worst-case usage before sending and considers outstanding reservations when admitting another request. `contracts/control_signals.py:6`, `agents/reporting.py:370`, `authority/provider_hard_stop.py:1114,1153`.

## Implementation and verification

- Scheduling and projection changes are in the files above. Request digests still cover the original provider arguments. OpenAI and Anthropic receipts now use call-local finish and attempt data. The fresh-draft failure receipt passes through the manuscript agent to the existing fallback. Binding, review, gate execution, and stage sizes match the base. `providers/protocol.py:305`, `providers/clients.py:1323,1696,1825`, `agents/manuscript.py:67,87`, `reporting/write_phase.py:2205,4481`.
- The public-demo cassette used synthetic registered aggregates. Serial and concurrent runs produced byte-identical manuscript text, section order, strict evidence bindings, and ordered Writer receipts despite out-of-order completion. The delayed fixture measured **0.459 s / 0.232 s = 1.98x**. No live replay was run in this offline unit. `tests/research_agent/reporting/test_scientific_stage_concurrency.py:125`, `$TMPDIR/c159-timing.txt`.
- On the lead's staged DE1 instances, set the cap to `"1"` and `"3"` in their respective `instance.env` files and restart them before running these commands. The standard reviewed Web path may serialize Writer calls under its run stop-loss. Use matched source, model, and budget. `tools/hosted_instances.py:92,463,489`, `~/easyicu_dev9/demo_drive/run_de1_dd.sh:2`, `src/easyicu/webserver/provider_adapter.py:92`.

```bash
mkdir -p "$EVAL_OUT"
/usr/bin/time -f '%e' -o "$EVAL_OUT/serial.seconds" bash ~/easyicu_dev9/demo_drive/run_de1_dd.sh "$DE1_PILOT_SERIAL" "$DE1_PORT_SERIAL" "$EVAL_OUT/serial" c159-serial
/usr/bin/time -f '%e' -o "$EVAL_OUT/parallel.seconds" bash ~/easyicu_dev9/demo_drive/run_de1_dd.sh "$DE1_PILOT_PARALLEL" "$DE1_PORT_PARALLEL" "$EVAL_OUT/parallel" c159-parallel
```

- Test command template, run separately per file. `PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD:$TMPDIR" ~/easyicu_dev9/venv311/bin/python -B -m pytest -q --tb=no -rN -p no:cacheprovider -p c159_pytest_offline FILE --basetemp="$TMPDIR/bt_<n>"`. The two new files are `test_scientific_stage_concurrency.py` and `test_concurrent_text_transport_receipts.py`. Both passed, and every new case failed on the private base snapshot. Governance used `-m ""` for the module graph.
- Adjacent files passed under the unit selection, including manuscript sections, write-phase boundaries, Writer prompt/size receipts, registered fallback, the full post-binding recovery file, provider adapters and stop-loss, and planning/governed repairs. Reruns passed after fixing a Writer fixture compatibility regression and using the physical worktree path and offline numeric-address resolution. Per-file outcomes are in `$TMPDIR/c159-test-results.txt`.
- Static architecture, module graph, hygiene, architecture metrics, package directions, execution-kernel identity, Ruff, and `git diff --check` passed. Base and tip both select the same 578 kernel paths. `$TMPDIR/c159-kernel.txt`, `$TMPDIR/c159-arch.log`, and `$TMPDIR/c159-write-loc.txt`.
- The selected slow grouping integration and focused slow Writer integration passed with `-m ""`. Other slow tests retain default deselection. The full segmented merge-batch suite and live DE1 are outside this unit's run.
- C152 overlap is the scheduling around `WriterAgent._call_section`. C158 overlap is the fallback receipt reference in the Write phase. The binding and review implementation matches the base.

### Mutation proofs

| Test | Scratch mutation and failing assertion |
| --- | --- |
| replay preserves binding and receipt order | Reverse result collection. The ordered request receipts differ. |
| section failure preserves checkpoint | Drop the saved failing-request receipt. The receipt identity assertion fails. |
| fallback marks the failed request | Mark the last request receipt. The fallback marker points to the wrong section. |
| Writer caps in-flight requests | Size the pool and dispatch groups to all sections. The peak exceeds the configured cap. |
| Results waits for prefix citations | Remove the dependency boundary. The Results request misses its exact sequential cassette key. |
| pre-plan products overlap preparation | Force inline execution. The brief has yet to start while the host is preparing inputs. |
| OpenAI and Anthropic receipt isolation | Restore shared finish-reason reads. Each adapter loses the first call's length-stop receipt. |

## Corpus replay

- Copied the archived corpus to `artifacts/corpus/corpus.json`. Ran `tools/calibrate_manuscript_replay.py --corpus artifacts/corpus/corpus.json --proof-root ~/workspace/claude-ws/_data/v6_97f508c6/s732h2/tmp_c50cal/proofs --scratch "$TMPDIR/replay_c159" --explain` with private `--output` and `--diagnostics` paths, then used `--compare "$TMPDIR/replay_c159/base.json"` on the tip. Also ran `tools/replay_manuscript_gates.py` from a private clean base snapshot.
- Clean base and calibrated base agree. The replayer resolved around 20 eligible archives from around 80 corpus records and produced a verdict for each. Its attribution filter selects saved deliveries and records flagged for draft recovery. The archive supplied zero current-tip deliveries at either tip, which limits this comparison's coverage of successful delivery.

| Replay outcome | Base | Tip |
| --- | --- | --- |
| Passed | 0 | 0 |
| Draft with open items | 0 | 0 |
| Blocked, rounded | 20 | 20 |
| Requires a model call or incompatible legacy evidence | 0 | 0 |

- Zero records changed disposition, blocking reason, or delivery status. Every tracked gate count stayed equal on every resolved record.
- Per-record counts for `MANUSCRIPT_REGISTERED_LABEL_LEAK`, `MANUSCRIPT_PRIMARY_RESULT_COVERAGE_INCOMPLETE`, `MANUSCRIPT_UNVERIFIED_EVIDENCE`, and `MANUSCRIPT_METHOD_RECORD_CONTRADICTION` are in `$TMPDIR/replay_c159/per_record_gate_counts.json`. Selection limits are defined in `tools/replay_manuscript_gates.py:1497`.
