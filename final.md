STATUS: DONE

## Root cause

- `artifacts/m2g56/result_tables.json:9` records Brier score `0.08810631572470812`. The `prediction_performance.csv` aggregate table is attributed to the planned `primary_performance` step at line 148. The calibration table also records that value in its summary row (line 204). The full-precision value appears in the primary step's `prediction_validation_receipt.result.summary.brier_score` in the pipeline `manifest.json:15968`. The plan declares the primary prediction action and performance product in `analysis_plan.json:546`, `:617`, and `:620`.
- The archived Writer footnote assigns `0.088` to `calibration_metrics`, whose step summary registers no Brier score (`manuscript_critique.json:12`). C42 ran and recorded `ambiguous_registered_metric_owner` for AUROC (`manifest.json:8240`, `:8241`). It stopped processing an ambiguous sentence at the first unresolved metric. The aggregate rounds to the printed Brier value, and its primary summary and table are separate evidence records.
- The Conclusion length, generic caveat, and dependent Variables opener have editorial codes `MANUSCRIPT_REQUIRED_SECTION_INCOMPLETE`, `MANUSCRIPT_CONCLUSION_WITHOUT_INTERPRETATION`, and `MANUSCRIPT_VARIABLE_DEFINITION_CONTEXT_MISSING` (`manuscript_quality_audit.json:12`, `:19`, `:26`, `manuscript_finding_classes.py:76`, `:86`, `:93`).
- Editorial-only findings permit a watermarked `draft_with_open_items`. The live stop receipt also records both `MANUSCRIPT_UNBINDABLE_NUMERIC_SENTENCE` and `MANUSCRIPT_REGISTERED_LABEL_LEAK` (`manuscript_audit_repair.json:5`, `:6`). Both are integrity findings and each independently prevents the fallback. The label disposition remains separate from the citation fix and C69's integrity receipt work.

## Changes

- `audits/manuscript_claims.py` shares typed metric identities and aliases with the citation repair and post-bind audit.
- `reporting/manuscript_post.py` compares the verified registered value at printed precision using decimal half-even and the canonical value when the registry abbreviates its display literal. An unresolved value that could bind to other evidence produces a typed integrity error. The strict filter still removes and audits wholly untraceable sentences before any verified refill.
- `reporting/prediction_report_facts.py` resolves matching-source collisions through the plan's primary prediction step, preferring its verified performance table when the step has multiple matching records. Unresolved collisions retain the typed integrity stop. `reporting/write_phase.py` passes the plan at the existing call site.

## Failing-first and mutation proof

All cases in the new `test_c72_prediction_metric_citation.py` failed on the unit base and passed with the fix (`c72-delivery-failing-first.log`, `c72-delivery-test.log`). Scratch mutations failed the indicated assertions.

| Test | Guard removed | Failing assertion |
| --- | --- | --- |
| `test_shared_metrics_rebind_to_the_planned_performance_table` | Verified plan-product preference | The Critic has no unsupported claims |
| `test_brier_alias_agrees_with_the_post_bind_audit` | Metric alias, audit alias, and canonical-precision fallback, in independent runs | Corrected citation for alias and precision mutations, empty numeric audit for audit-alias mutation |
| `test_metric_requires_half_even_match_at_printed_precision[even_tie]` | Decimal half-even, reverted to binary float rounding | Rebound reason |
| `test_metric_requires_half_even_match_at_printed_precision[odd_tie]` | Decimal half-even, reverted to binary float rounding | `no_registered_metric_value` reason |

## Verification

- Each file used `~/easyicu_dev9/venv311/bin/python -m pytest -q --tb=short -p no:cacheprovider --basetemp="$TMPDIR/bt_<n>" <file>` with the unit's `PYTHONPATH`. The module-graph file also used `-m ""`.
- Passed the reporting `test_*prediction*.py` and `test_manuscript_*.py` files, editorial and registered fallback delivery, U31 and U40 host convergence, C31 delivery, write-phase boundary, adjacent touched-owner tests, static architecture, module graph, repository hygiene, architecture measures, package dependency directions, and execution-kernel identity. The required-section refill file passed after preserving the audited strict-filter path. Per-file results are in `$TMPDIR/c72-verified-tests.txt`, with command selections in `c72-test-selection.txt`, `c72-final-retest-selection.txt`, and `c72-final-metric-selection.txt`.
- Ruff passed on the changed Python files. The full segmented merge suite is outside this unit's per-file test scope.
- Both runs used `tools/calibrate_manuscript_replay.py --explain --compare replay_baseline.json` with the copied corpus manifest, supplied proof root and private scratch/output/diagnostics paths. The calibration invokes `tools/replay_manuscript_gates.py` offline. The private outputs are `c72-before.json` and `c72-delivery-replay.json`.

| Corpus outcome | Unit base | Final |
| --- | --- | --- |
| Blocked, rounded | 20 | 20 |
| Passed and watermarked drafts | Counts suppressed | Unchanged |
| Newly blocked vs unit base and published baseline | — | 0 |

All corpus outcomes and reasons were identical to the unit base. The aggregate archive identifies the Brier footnote's step. The exact pre-bind sentence was unavailable, so the synthetic reproduction uses that step attribution and the archived summary/table structure.
