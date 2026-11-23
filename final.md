STATUS: STOP an adjacent legacy test requires repair requests above the new total ceiling

## Prompt growth

- The executed-method evidence owner contributed about 1,020 bytes of method rows and another 2,560 bytes of typed design on a synthetic multi-step plan (`src/easyicu/research_agent/reporting/writer_evidence.py:876`). The first-parent history also adds per-variant consistency prose at line 1983. C20 event-time labels added about 2,800 bytes to the saved primary block at line 1011, which the prior outbound projection skipped along with primary result facts. C79 changed the instructions around the already-duplicated typed adjustment roster and prose.
- Exact-adjustment authority added about 3,130 bytes for the synthetic roster. The variable-contract factoring already on base saved about 3,730 bytes (`src/easyicu/research_agent/research_context/outbound.py:466` and `:586`). Wider exact rosters, longer variable contracts and more source companions grow this owner.
- The literature renderer already admitted typed method applications during RC3. The synthetic source menu used about 2,110 bytes, and populated typed bindings added about 4,420 bytes. The examined later citation-wrapper change does not grow the menu (`src/easyicu/research_agent/reporting/manuscript_literature.py:407` and `:479`).

## Changes

- `agents/reporting.py:66` allocates 20,000 evidence, 12,000 context, 5,000 literature and 19,000 instruction and other bytes. It reserves 8,000 for repair within the 64,000-byte UTF-8 ceiling and removes duplicate instructions. `agents/writer_digest_projection.py:194` preserves primary and secondary results, current-scaffold citations, registered callouts and approved-scope limitations. It admits optional rows in source order, factors repeated owners, and removes exact typed duplicates and host-rendered caption prose.
- `research_context/outbound.py:555` factors shared variable fields and duplicate exact rosters. Literature assembly at `agents/writer_digest_projection.py:229` prioritizes scaffold citations and governing sources. Evidence, context or literature that still exceeds its owner budget produces a typed preflight stop and uses the existing compact retry and bound fallback.
- `agents/manuscript.py`, `reporting/write_phase.py`, and `reporting/writer_stop.py:51` register `writer_request_receipts.json` with sizes and attempt flags. `tools/repair_manuscript_writer_only.py` writes its receipts to the migration output. `tools/writer_prompt_sizes.py:106` reads receipts or reconstructs initial section attempts offline.

## Offline corpus

Ran `tools/calibrate_manuscript_replay.py --corpus artifacts/corpus/corpus.json --proof-root "$PROOFS" --scratch "$TMPDIR/c92_replay" --explain --output FILE --diagnostics FILE` on base and the change, with `--compare` on the latter. It invokes `tools/replay_manuscript_gates.py`. The eligibility and attribution selector covers about 20 records out of about 80. Replay evaluates saved prose. The prompt-size reconstruction had about 40 measurable runs out of about 80 corpus entries. Some other entries did not resolve or lacked Writer inputs. The estimates use each tip's builders and saved aggregate inputs. First requests are reconstructed independently of generated prose or archived repair feedback.

| Measure | Base | C92 |
|---|---:|---:|
| Saved gate replay blocked, rounded | 20 | 20 |
| Newly blocked or newly delivered, including drafts | — | None |
| Abstract ≥90% of ceiling | Suppressed | None |
| Abstract ≥80% of ceiling, including the row above | 30 | Suppressed |
| Abstract <80% of ceiling | 10 | 40 |
| Max reconstructed Abstract bytes | 63,220 | 53,420 |
| Max reconstructed section bytes | 63,220 | 55,890 |
| Reconstructed compact retry or fallback | None | None |

There was no per-record change in either gate reasons or delivery. Per-record counts remained equal for `MANUSCRIPT_REGISTERED_LABEL_LEAK`, `MANUSCRIPT_PRIMARY_RESULT_COVERAGE_INCOMPLETE`, `MANUSCRIPT_UNVERIFIED_EVIDENCE`, and `MANUSCRIPT_METHOD_RECORD_CONTRADICTION`.

## Tests and mutation proof

- Each invocation used `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD ~/easyicu_dev9/venv311/bin/python -m pytest FILE -q --basetemp="$TMPDIR/bt_N"` with one file. The module graph used `-m ""`. The integration pipeline used `-m "" -k writer`. The invocation ledger is `$TMPDIR/c92_test_ledger.tsv`.
- Both new tests in `tests/research_agent/reporting/test_writer_section_size_receipts.py` failed on base and passed with C92. Base lost the primary fact at line 67 and attempted a provider call at line 143. The large case grows a 23 KB synthetic reference by about 30% and verifies protected evidence and repair headroom in every section. The oversized case verifies the typed retry, registered receipt, and strictly bound host draft.
- `test_large_writer_sections_keep_protected_results_with_repair_headroom` failed at line 76 when the evidence byte budget was removed in scratch. Removing the scaffold-citation protection failed its cited-result assertion at line 68.
- `test_oversized_protected_writer_evidence_takes_the_typed_retry` failed at line 143 when the protected-evidence preflight check was removed in scratch. The provider was called.
- About 130 file invocations were verified. C86 recovery, Writer truncation, Writer integration, the static architecture, module graph, repository hygiene, architecture measure, dependency direction and kernel identity tests passed. Ruff and `git diff --check` passed.
- `tests/research_agent/authority/test_functional_form_effect_products.py` has the same failing tests on base and C92. Its runtime fixture fails exact context-variable display binding before reaching the Writer.
- `tests/research_agent/planning/test_reporting_prompt_budget.py:128` passed on base and requires a transmitted repair request above the total ceiling. It fails under C92. This unit authorizes new test files only. The full segmented suite remains batch verification.
