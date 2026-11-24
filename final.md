STATUS: DONE

## Root cause and archived replay

Run names below use the release driver attribution and the pipeline run's UTC start. Every completed Writer case has citations in `preplan_literature_bundle.json.citations`, nonempty `writer_request_receipts.json[].section_bytes.literature` from the first request, and a verified preceding `writer_draft_checkpoint.md`. Both the initial and compacted request for the failing section stopped locally. The last receipt has `compacted=true`, `fallback=true`. The `diagnostics/research_pipeline_failure.json.typed_failure` is `writer_provider_failed` / `provider_budget` / `WRITER_PROMPT_BUDGET_EXCEEDED`. The table uses `prompt_budget.owner`, `protected_bytes` and `owner_limit_bytes` and checks the same section against the patched preflight.

| Run | Failed section and original block | Saved manuscript | Patched offline replay |
| --- | --- | --- | --- |
| RC3l E2, 09:43:29Z | Methods, literature 5359 / 5000 bytes | Fallback, `draft_with_open_items` | Literature 4960, preflight passes. Primary delivery unverified. |
| RC3l M2, 09:17:49Z | Methods, literature 5066 / 5000 bytes | Fallback preview, `not_passed` | Literature 4646, preflight passes. Primary delivery unverified. |
| RC3l E3, 09:12:28Z | `run_heartbeat.json.stage=plan`; no Writer receipt or pipeline manifest | Wrapper `quality_gate.json.gate.status=blocked` | No Writer stage to replay. |
| RC3m E3, 13:24:06Z | Introduction, evidence 20162 / 20000 bytes; literature also 5175 / 5000 | Fallback, `draft_with_open_items` | Evidence 17637, literature 4996, preflight passes. Primary delivery unverified. |
| RC3m M2, 13:20:02Z | Limitations, literature 5066 / 5000 bytes | Fallback preview, `not_passed` | Literature 4646, preflight passes. Primary delivery unverified. |
| RC3m E2 rerun, 16:44:27Z | Methods, literature 5339 / 5000 bytes | Fallback, `draft_with_open_items` | Literature 4975, preflight passes. Primary delivery unverified. |

The original RC3m E2 driver `E2.json.harness_error` timed out at a locator. The later rerun reached Writer. The `manuscript_draft.json.markdown_preview` Introduction (RC3m E3) and Limitations (RC3m M2) bodies match the saved fallback `manuscript_scaffold_bound.md`. The gate state comes from `run_status.json.manuscript_outcome.status`. Both M2 manifests also have `manuscript_figure_projection` / `MANUSCRIPT_FIGURE_CAPTION_MISSING`.

- Code references are under `src/easyicu/research_agent/`. `reporting/write_phase.py:1449` hands the retrieved bundle to Writer. `agents/reporting.py:173` carries prior scaffold citations into the projections. Already-cited literature rows kept full relevance notes. On E3, carried evidence citations protected more numeric rows, including canonical precision text (`agents/writer_digest_projection.py:151`).
- `agents/reporting.py:299` checks the byte budgets before the provider call. `reporting/manuscript_sections.py:198` enables the compact retry, which previously projected the same oversized owner block. `reporting/write_phase.py:2176` records the `writer_agent` finding, then `:4469` selects the registered fallback. First-parent history locates the regression at C92 `ee1c700bbce`, merged by `6b6177793da` before RC3l. It introduced the per-owner cap. C86 `cb59066392d` introduced the compact retry and fallback route.
- `manuscript_literature_audit.json` on the fallback records missing Methods coverage, `methods_method_source_missing=true` and `unknown_keys=[]`. `reporting/write_phase.py:2580` then tags `manifest.json.findings[].detail.reason_code` as `writer_fallback_literature_pending`. The tag is editorial under `:2972`, `reporting/manuscript_finding_classes.py:311` and `reporting/manuscript_draft_delivery.py:422`. It records the fallback's coverage gap after Writer preflight fails.

## Fix

`agents/writer_digest_projection.py:227` removes extra canonical precision from an overflowing evidence prompt while preserving registered display literals, fields and owners. `:252` compacts relevance notes even for previously cited sources. If needed it prioritizes whole governing and cited records and prompts Writer to state unsupported comparisons as limitations. Binding still audits the full run bundle and the original numeric registry. Product changes are confined to this module.

## Tests and S2015

Added `tests/research_agent/reporting/test_writer_projection_delivery.py`. It runs real Writer dispatch, binding and delivery checks against synthetic registered inputs and an offline provider. Each case failed on `80847cfcd` and passed with the fix. Each scratch mutation reverted only the named projection.

| Test case | Guard removed | Mutation result and failing assertion |
| --- | --- | --- |
| `prior_citations_do_not_force_writer_fallback[Methods]` | Literature compaction and bounded source menu | Failed at line 170, expected no Writer stop, got `provider_budget`. |
| `prior_citations_do_not_force_writer_fallback[Limitations]` | Literature compaction and bounded source menu | Failed at line 170, expected no Writer stop, got `provider_budget`. |
| `evidence_compaction_preserves_writer_and_literal` | Overflow evidence compaction | Failed at line 184, expected no Writer stop, got `provider_budget`. |
| `genuine_provider_failure_after_literature_projection_keeps_fallback` | Literature compaction and bounded source menu | Failed at line 196, expected provider `timeout`, got `provider_budget`. |

- Commands used `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD ~/easyicu_dev9/venv311/bin/python -m pytest FILE --basetemp=$TMPDIR/bt_N -q --tb=short`, one file per command. New file passed. Scratch mutations used the same file with `-k 'prior_citations or genuine_provider_failure'` and `-k evidence_compaction`.
- Owner files passed (`test_` prefix, `.py` suffix) `reporting_prompt_budget`, `writer_section_size_receipts`, `writer_prompt_budget_recovery`, `registered_writer_fallback_delivery`, `writer_literature_citation_wrappers`, `manuscript_literature`, `replay_manuscript_gates`.
- Adjacent files passed `test_manuscript_sections.py`, `test_manuscript_truncation_and_baseline_host_fill.py`, `test_a_writer_transport_failure_names_its_stop.py`, `test_post_binding_writer_recovery.py`, `test_writer_egress_small_cell.py`.
- Governance passed `test_static_architecture_policy.py`, `test_research_agent_module_graph.py -m ""`, `test_repository_hygiene.py`, `test_arch_measure.py`, `test_package_dependency_directions.py`, `test_execution_kernel_identity.py`. `ruff check --no-cache` passed on both Python files. The full segmented suite remains a merge-batch check.

## Corpus and limits

- Ran `tools/replay_manuscript_gates.py` with `--corpus artifacts/corpus/corpus.json --proof-root .../tmp_c50cal/proofs --explain`, then `--compare $TMPDIR/base.json`. A scratch wrapper withheld parquet/cohort CSV reads. About 20 records resolved from the roster of about 80 using the resolver's saved-status and attribution filter. No newly blocked or newly delivered record, no outcome or explanation change, and no per-record rise in `MANUSCRIPT_REGISTERED_LABEL_LEAK`, `MANUSCRIPT_PRIMARY_RESULT_COVERAGE_INCOMPLETE`, `MANUSCRIPT_UNVERIFIED_EVIDENCE` or `MANUSCRIPT_METHOD_RECORD_CONTRADICTION`. Private per-record comparisons are in `$TMPDIR/per-record-comparison.json`.
- `tools/calibrate_manuscript_replay.py --explain` and the patched run with `--compare` stopped at the same producing-tip check, `replay_primary_result_authority_unavailable` (`$TMPDIR/cal-*-diagnostics.json`). Historical sources came from scratch Git archives. The gate-tool comparison above covers the resolved records. The corpus copy is local and untracked.
- Targeted gate replay used the archived bound fallback (`tools/replay_manuscript_gates.py:1325`). Each target Writer archive lacked protected proof; the tool also reported numeric or method authority issues. The rebuilt requests pass preflight, but offline replay cannot supply the missing model responses or certify new primary delivery.
