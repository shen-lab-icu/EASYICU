STATUS: DONE

## Trace (`file:line`) & Root Cause
- `manuscript_audit_repair.py:1308,1380,1395-1403` set `filter_unresolved=True` from `FILTER_FINDING_CODES`, skipped `maybe_deliver_editorial_draft`, forced `require_full_resolution=True` in `_host_structural_evidence_fallback` (`:705`), and raised `MANUSCRIPT_BINDING_FILTER_REPAIR_EXHAUSTED` (causing `pipeline.py:7101-7132` to emit a not-generated stub and `completion.py:147-176` to fail `research_pipeline_article_preview_delivery_unverified`).
- Host filtering (`manuscript_post.py:2503-2584`, `manuscript_audit_repair.py:1590-1619`, `write_phase.py:2491-2497`) already deleted unbindable sentences into `repair_scaffold`, yet stale `binding.filter_feedback`/`filter_loss` (`manuscript_draft_delivery.py:194-195`), discarded LLM attempt `last_rejection` codes (`:299-306`), `LOSS_STOP` on non-Results sections (`:353-372,1106`), and disk clobbering by rejected repair candidates blocked delivery. `manuscript_baseline.py` lacked adjustment-set conflict cleanup and repeated-sentence dedup.

## 12-Code Classification (and remaining delivery blockers)
- **Host-deletable / cleaned history (non-blocking once host removal cleans text & Step (e) full re-audit passes; still block if active on final text):** `MANUSCRIPT_UNBINDABLE_NUMERIC_SENTENCE` (blocker if active/survives), `MANUSCRIPT_BINDING_DEPENDENT_SENTENCE_REMOVED`, `MANUSCRIPT_BINDING_FILTER_REPAIR_EXHAUSTED`.
- **Host-restatable / deletable (remains a delivery blocker if it survives cleanup & re-audit, e.g. on a numeric-bearing sentence):** `MANUSCRIPT_ADJUSTMENT_SET_CONFLICT`.
- **Loop / integrity blockers (remain delivery blockers when active on converged text, e.g. surviving `untraced_numerics` or `MANUSCRIPT_REPAIR_AUTHORITY_CHANGED`; discarded LLM attempt history no longer blocks a clean converged draft):** `MANUSCRIPT_AUDIT_NON_REPAIRABLE`, `MANUSCRIPT_AUDIT_REPAIR_FAILED`.
- **Editorial (never delivery blockers; deduplicated/filled/listed as open items in `draft_with_open_items`):** `MANUSCRIPT_REPEATED_SENTENCE`, `MANUSCRIPT_ABSTRACT_LABEL_MISSING_OR_EMPTY`, `MANUSCRIPT_SUBSECTION_MISSING_OR_EMPTY`, `MANUSCRIPT_RESULT_SUBSECTION_CALLOUT_ONLY`, `MANUSCRIPT_SECTION_TRUNCATED`, `MANUSCRIPT_CONCLUSION_WITHOUT_INTERPRETATION`.

## Changed Files
- `src/easyicu/research_agent/reporting/manuscript_host_convergence.py` (new): deterministic post-exhaustion steps (a) delete failed binding sentences, (b) replace conflicting Methods adjustment set from registered authority (or delete when unadjusted; never alters numeric/claim sentences), (c) deduplicate repeated non-numeric sentences, (d) pre-bind evidence-bound fills + unrestricted placeholders and post-bind `[to be completed by the researcher: <label>]` placeholders.
- `src/easyicu/research_agent/reporting/manuscript_finding_classes.py`: `FILTER_HISTORY_FINDING_CODES`, `RESEARCHER_COMPLETION_PLACEHOLDER_*`, strip exact host `## Audit` removal footer in numeric scan, `cleaned_by_host_removal` option on `classify_finding` (default `False`).
- `src/easyicu/research_agent/reporting/manuscript_draft_delivery.py`: typed `forward_action` on delivery stops, cleaned-history handling for discarded-attempt rejections while preserving strict integrity/authority/numeric guards, post-bind placeholder insertion + quality audit synthesis for host-inserted placeholders.
- `src/easyicu/research_agent/reporting/manuscript_audit_repair.py`: `_blocking_filter_losses` (keep `LOSS_STOP` for Results >50% / headline / unknown owner), `_host_post_exhaustion_convergence` (Steps a–e + full unchanged `bind` re-audit + superseded-error pruning + disk-stale resync), typed `stop_reason` + `forward_action` on stops.
- `tests/research_agent/reporting/test_u31_manuscript_host_convergence.py` (new): 12 tests (Run A & Run B shapes, steps a–e, surviving unbound number + authority change negative controls). Existing tests edited: none (0).

## Failing-First Evidence & Test Results (`PYTHONPATH=$PWD/src:$PWD ~/easyicu_dev9/venv311/bin/python -m pytest -q <file> --basetemp=$TMPDIR/bt_<n>`)
- Before code edits: `test_u31_manuscript_host_convergence.py` -> **12 failed** (Run A raised `MANUSCRIPT_BINDING_FILTER_REPAIR_EXHAUSTED: MANUSCRIPT_ADJUSTMENT_SET_CONFLICT, MANUSCRIPT_AUDIT_REPAIR_FAILED, MANUSCRIPT_REPEATED_SENTENCE, MANUSCRIPT_SECTION_TRUNCATED, MANUSCRIPT_UNBINDABLE_NUMERIC_SENTENCE`; Run B & Step d raised `MANUSCRIPT_BINDING_FILTER_LOSS_STOP`; Step a raised `MANUSCRIPT_BINDING_FILTER_REPAIR_EXHAUSTED`; Step b left `albumin`; Step c left duplicate / raised `MANUSCRIPT_AUDIT_REPAIR_FAILED`; history & negative controls failed missing contract/stop_reason).
- After code edits (one file per command):
  - `tests/research_agent/reporting/test_u31_manuscript_host_convergence.py`: **12 passed** (40.09s)
  - `tests/research_agent/reporting/test_manuscript_finding_classes.py`: **44 passed** (3.11s)
  - `tests/research_agent/gates/test_editorial_draft_outcome_gates.py`: **3 passed** (3.22s)
  - `tests/research_agent/reporting/test_manuscript_editorial_draft_delivery.py`: **6 passed** (23.53s)
  - `tests/research_agent/reporting/test_manuscript_truncation_and_baseline_host_fill.py`: **9 passed** (6.63s)
  - `tests/research_agent/reporting/test_recorded_definition_host_repair.py`: **14 passed** (23.05s)
  - `tests/research_agent/reporting/test_a_manuscript_repair_tells_the_writer_what_to_fix.py`: **5 passed** (6.09s)
  - `tests/research_agent/reporting/test_a_misspelled_evidence_id_keeps_the_draft_repair.py`: **3 passed** (6.74s)
  - `tests/research_agent/reporting/test_u14_descriptive_manuscript_audit_and_repair.py`: **4 passed** (9.22s)
  - `tests/research_agent/reporting/test_post_binding_writer_recovery.py`: **208 passed** (121.15s)

## Could Not Do
- None.
