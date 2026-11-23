STATUS: DONE
# C79 — Registered model rosters

## Receipt classifications

- **e1g56rc3h — false positive.** The Writer's “restricted to patient age and patient sex, as specified by the executed analysis contract” agrees with the registered set `age, sex`. The parser counted the scope words and contract attribution as members. The context owns both patient-prefixed labels. `analysis_plan` / `approved_executable_plan_revision_2` / `plan_payload.steps[5].model_requirements[0].covariates`. [Receipt](artifacts/e1g56rc3h/pipeline/run_20261123T070529_c680ef/manuscript_audit_repair.json#L14) · [Context](artifacts/e1g56rc3h/pipeline/run_20261123T070529_c680ef/research_context.json#L225)
- **m2g6rc3h — false positive.** “Predictors were summarized from measurements within the first 24 hours after ICU admission” describes representation and timing. The checker treated that wording and its limitation clauses as roster members. The registered roster contains age and individual measurement means. `execution_record` / `statistic_step_summary_2c4a0f2b1c58e101` / `predictor_roster`. [Receipt](artifacts/m2g6rc3h/pipeline/run_20261123T073154_40eb01/manuscript_audit_repair.json#L14)
- **m2g56rc3h — true incomplete roster.** The Abstract Methods sentence presents vital signs and laboratory measurements as the predictors. The verified roster also includes age and sex. Its observation window and target outcome are separate claims. `execution_record` / `statistic_step_summary_c0da6119b47e91f4` / `predictor_roster`. [Receipt](artifacts/m2g56rc3h/pipeline/run_20261123T081014_6e73f6/manuscript_audit_repair.json#L14) · [Blocked prose](artifacts/m2g56rc3h/pipeline/run_20261123T081014_6e73f6/manuscript_scaffold.blocked.md#L9)

## Product change

- The Methods sentence uses the approved primary adjustment record or verified prediction summary and cites its owning evidence. Registered labels are checked as an unordered set with role checks. An unresolved member yields a generic sentence. `manuscript_method_facts.py:383`, `manuscript_method_facts.py:427`, `manuscript_finding_classes.py:383`.
- The existing adjudication route records a roster replacement, preserves agreeing cited prose, and keeps independent measurement claims under their original citation for STRICT binding. Negative and measurement-description clauses receive their own interpretation. `manuscript_audit_repair.py:2613`, `manuscript_finding_classes.py:465`, `write_phase.py:1879`, `prediction_manuscript_methods.py:270`.
- Writer instructions reserve roster enumeration for the host. `manuscript_sections.py:389`, `writer_evidence.py:1183`.

## Verification

- `python -m pytest tests/research_agent/reporting/test_manuscript_host_model_rosters.py -q --tb=short --basetemp=$TMPDIR/bt_79_8` — 9 passed. Same file against a scratch archive of the base source with `--noconftest --basetemp=$TMPDIR/bt_79_9` — all 9 failed at the expected behavior. Logs `$TMPDIR/c79-verify-final.log` and `$TMPDIR/c79-baseline-proof-final.log`.
- Adjacent reporting imports and required governance ran one file per command with `-q --tb=no --basetemp=$TMPDIR/bt_79_adj_<n>` and `-m ""` for the module graph. All 96 files passed (1542 tests passed, 0 skipped). The long post-binding file was verified with its passing initial segment and passing selected-case commands for the remainder. The redundant serial run was interrupted after that coverage was available. See `$TMPDIR/c79-post-shards/results.tsv`. Exact commands and per-file results are in `$TMPDIR/c79-adjacent/results.tsv`.
- `python -m pytest tests/research_agent/reporting/test_replay_manuscript_gates.py -q --tb=no --basetemp=$TMPDIR/bt_79_replay` — 5 passed. `ruff check` on all touched Python files and `git diff --check` passed.
- The copied live artifacts lack the modern evidence files for an end-to-end replay. The classifications use the receipts and the blocked prose. The full segmented suite belongs to the merge batch.

## Offline corpus replay

`python tools/calibrate_manuscript_replay.py --corpus artifacts/corpus/corpus.json --proof-root "$TMPDIR/../../tmp_c50cal/proofs" --scratch "$TMPDIR" --explain --output <output> --diagnostics <diagnostics>`, with `--compare "$TMPDIR/c79-base.json"` on the post-change run.

The resolver selected 17 of 83 records. It admitted prior passes and flagged draft candidates with archived run attribution. The other corpus entries were outside this replay coverage.

| Replay outcome or gate | Base | Current |
|---|---:|---:|
| Blocked | 17 | 17 |
| Passed or draft with open items | 0 | 0 |
| `MANUSCRIPT_REGISTERED_LABEL_LEAK` | 8 | 8 |
| `MANUSCRIPT_PRIMARY_RESULT_COVERAGE_INCOMPLETE` | 5 | 5 |
| `MANUSCRIPT_UNVERIFIED_EVIDENCE` | 3 | 3 |
| `MANUSCRIPT_METHOD_RECORD_CONTRADICTION` | 0 | 0 |

No newly blocked or delivered records and no per-record increase. The replay recorded no model-call limit. The record-by-record outcomes and gate counts are in `$TMPDIR/c79-replay-per-record.tsv`.

## Mutation proof

| New test case | Guard removed in scratch | Failing expectation |
|---|---|---|
| Conflict / regression | Verified roster replacement | Binding returns without a method contradiction |
| Conflict / prediction | Verified roster replacement | Binding returns without a method contradiction |
| Conflict / prediction-role | Predictor/adjustment role equality | Audit raises on the wrong role despite matching members |
| Agreement / regression | Strip trailing contract attribution | Original agreeing sentence remains in the bound body |
| Agreement / prediction | Per-member registered alias matching | Original agreeing sentence remains in the bound body |
| Limitations / unadjusted | Exclude negative clauses from roster claims | Audit returns the unchanged sentence |
| Limitations / representation | Exclude measurement clauses from roster claims | Audit returns the unchanged sentence |
| Unresolved roster | Require a registered display label | Generic plan-cited wording appears in Methods |
| Independent numeric claim | Retain the adjoining measurement clause | Original window remains available for STRICT verification |

All mutations failed their targeted cases. Commands and per-test results are in `$TMPDIR/c79-mutations.tsv`.
