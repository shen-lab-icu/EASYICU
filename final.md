STATUS: STOP full corpus replay requires attributable archives

## Changes

- `reporting/manuscript_labels.py`, `manuscript_reader.py`, `manuscript_tables.py`, and `write_phase.py` project registered labels and report missing display names as editorial findings.
- `reporting/manuscript_figures.py`, `manuscript_quality.py`, and `execution/runners/exposure_outcome_distribution_render.py` name the observed unadjusted estimand, keep the causal caveat, and put first figure citations in registered order. Existing figure receipts keep their original captions for verification.
- `reporting/manuscript_method_facts.py` places source-bound category definitions in Methods and reports missing definitions as editorial findings.
- `reporting/manuscript_draft_delivery.py` deduplicates editorial items by code, location, and excerpt hash. `manuscript_finding_classes.py` shares the hash calculation with the feedback producers in `manuscript_audit_repair.py` and `write_phase.py`. `manuscript_surface.py` removes repeated Conclusion sentences after markup stripping. The reader cleanup previously selected only contrast and ratio sentences.
- `execution/runners/robustness_figure_executor.py` and `figures/robustness.py` project specification labels before rendering. Archived figure exports were verified as saved artifacts during replay.
- Scope checks passed for the sealed dictionary, kernel registry, excluded owners, and the function lengths of `_bind_and_review_manuscript` and `_draft_manuscript`.

## Failing-first and mutation evidence

`tests/research_agent/reporting/test_c100_reader_hygiene.py` failed at each new assertion on the isolated base source copy and passed on C100. Mutation runs used an isolated candidate copy and failed at these assertions when the indicated guard was removed.

| Test behavior | Removed guard | Failing assertion |
| --- | --- | --- |
| Registered labels | Inventory alias projection | Prose contains the registered reader name |
| Figure labels | Specification tick projection | Tick text uses the unnamed-label marker |
| Descriptive caption | Contract-bound estimand projection | Caption names the observed, unadjusted risk difference |
| Category definition | Placement of registered facts | Methods contains the source definition |
| Category editorial item | Return of definition gaps | The missing category is identified |
| Figure order | First-callout repair | The lower-numbered citation precedes the higher-numbered citation |
| Editorial items | Duplicate-key check, excerpt-hash identity, and producer hash annotation | The duplicate item appears once and distinct source excerpts remain separate |
| Conclusion | Conclusion sentence duplicate check | The repeated sentence appears once |

## Commands and results

- Used `~/easyicu_dev9/venv311/bin/python -m pytest -q <file> --basetemp="$TMPDIR/bt_<n>"` with `PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD"`, one file per command. Mutation cases selected individual tests in the isolated copy.
- Adjacent confirmed passes include `test_a_grouped_exposures_rules_are_stated_in_the_methods.py`, `test_c16_reader_labels.py`, `test_c23_paper_language_concept_labels.py`, `test_c38_reader_label_surfaces.py`, `test_manuscript_editorial_draft_delivery.py`, `test_manuscript_figures.py`, `test_manuscript_method_facts.py`, `test_manuscript_quality.py`, `test_manuscript_surface.py`, `test_manuscript_tables.py`, `test_reporting_write_phase_boundary.py`, `test_exposure_outcome_distribution_render.py`, `test_robustness_figure_executor.py`, and `test_robustness_specification_display_labels.py`.
- `test_deferred_review_handoff.py`, `test_editorial_critique_delivery.py`, and `test_manuscript_registered_sentence_integrity.py` passed their reruns. `test_manuscript_finding_classes.py` and `test_manuscript_audit_repair_integrity_receipt.py` passed after the feedback hash change.
- `test_u32_pdf_language_and_source_name.py` passed after distinguishing real registrations from fallback names. All selected adjacent files passed the sweep or their targeted reruns. The per-file results are in `$TMPDIR/c100-adjacent-verified.log`.
- Replay command used `tools/replay_manuscript_gates.py --corpus "$TMPDIR/c100-selection.json" --proof-root <archived-proof-root> --scratch "$TMPDIR" --output <result.json> --compare <base.json>` with the same verified archives at base and candidate.
- Verified archive count was 70, rounded. Outcomes, blocking findings, and open-item counts matched the base for every replayed record. The comparison found no newly blocked manuscript, delivery loss, or increase in tracked blocking gates.
- The corpus manifest includes entries without a uniquely attributable run archive. Their saved metadata records neither an analysis outcome nor a manuscript delivery. Full-corpus replay remains unverified.
- The available copy of the reviewed draft lacks the Conclusion, so the specific sentence remains unverified against that archive.
