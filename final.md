STATUS: DONE

## Root causes (file:line)
1. **`MANUSCRIPT_SECTION_TRUNCATED` & truncation paths**:
   - `reporting/manuscript_quality.py:1526,1875` (base `:1199,1548`) fires `MANUSCRIPT_SECTION_TRUNCATED` solely when stripped prose lacks terminal punctuation (`.!?)]}`/CJK); bare surviving labels (`**Conclusions:**`) after filtering also trigger it.
   - Writer section calls (`agents/reporting.py:431-446`, base `:425-428`; free markdown, no structured output) use `MANUSCRIPT_SECTION_SPECS` budgets (`title=256`, `abstract=2048`, `intro/methods/results/discussion=4096`, `limitations=1024`, `conclusion=512`), and previously never cleared/inspected `ProviderCallReceipt.finish_reason == "length"` (`providers/clients.py:123-155`), letting budget-cut sections pass silently (even when cut on `.`).
   - `authority/manuscript_claim_policy.py:909-1165` (`filter_evidence_bound_scaffold`) strips non-neutral/non-claim prose under Abstract Results/Conclusions, Results, Conclusion, and any numeric sentence in Methods without a `ManuscriptMethodFact`, leaving bare labels/headings; `reporting/manuscript_post.py:2503-2585` + `write_phase.py:2472-2511` remove unbindable numeric sentences (`MANUSCRIPT_UNBINDABLE_NUMERIC_SENTENCE`).
   - `reporting/manuscript_sections.py:1270-1390` (`repair_named_manuscript_sections`, base `:1062-1190`) previously allowed truncated repair candidates to escape via `ManuscriptReaderQualityContractError` -> `completed_section_repair_candidate` (`write_phase.py:1930`).
2. **Repair request, scoping, and budget starvation**:
   - `manuscript_sections.py:1354` (base `:1130`) gave `conclusion` only `2*512=1024` tokens on repair, lacked explicit `TARGET REQUIRED LABELS`/`TARGET REQUIRED SUBSECTIONS` in repair feedback, and could overflow `_WRITER_REPAIR_FEEDBACK_BYTE_LIMIT` (8 KB, `agents/reporting.py:54,416`) when verbose excerpts accumulated.
   - `manuscript_audit_repair.py:744` (base `:378,456`) broadcast unscoped `EvidenceEnforcementError` rejections (`path="manuscript"`) into every failing section's repair prompt.
3. **Host fallbacks for baseline/descriptive studies**:
   - Previously `_host_question_repair` (`manuscript_audit_repair.py:564`, base `:286`) only handled `writer_question_coverage` when `not filter_unresolved`; `manuscript_baseline.py` had no host Methods/Variables fill; `manuscript_quality.py` lacked bound-section Abstract `Methods`/`Results` and canonical-order header restoration; `descriptive_report_facts.py` had no fallback filling callout-only `Cohort characteristics` from verified Table 1/cohort facts.

## Changes
- `src/easyicu/research_agent/agents/reporting.py`: clear/inspect call-scoped `ProviderCallReceipt` / `last_finish_reason`; raise `ManuscriptSectionTruncatedError` on `finish_reason == "length"`.
- `src/easyicu/research_agent/reporting/manuscript_sections.py`: add `ManuscriptSectionTruncatedError(ManuscriptSectionContractError)`, escalated-budget bounded retry (`_call_section_with_truncation_recovery`, `conclusion` repair floor `2048`, escalation up to `16384`), mid-sentence truncation rejection in `repair_named_manuscript_sections`, explicit target labels/subsections, and byte-bounded repair feedback (`<= 7600B`).
- `src/easyicu/research_agent/reporting/manuscript_baseline.py`: add fail-closed, number-free, STRICT-clean `fill_missing_baseline_methods_statement`, `render_baseline_methods_statement`, `extract_baseline_mentions_from_feedback`.
- `src/easyicu/research_agent/reporting/manuscript_quality.py`: add `fill_missing_abstract_labels_from_bound_sections` and `fill_descriptive_baseline_conclusion`.
- `src/easyicu/research_agent/reporting/descriptive_report_facts.py`: append standalone `fill_baseline_cohort_subsection_from_facts` (zero edits to existing functions; U14-safe).
- `src/easyicu/research_agent/reporting/manuscript_audit_repair.py`: catch `ManuscriptSectionTruncatedError`, scope `EvidenceEnforcementError` rejections to owning sections via `_scope_evidence_enforcement_rejections`, and add STRICT-verified `_host_structural_evidence_fallback` after Writer exhaustion.
- `tests/research_agent/reporting/test_manuscript_truncation_and_baseline_host_fill.py`: NEW synthetic test suite (9 tests).

## Failing-first evidence & verification
- Command prefix: `PYTHONPATH=$PWD/src:$PWD ~/easyicu_dev9/venv311/bin/python -m pytest <file> --basetemp=$TMPDIR/bt_<n>`
- **Before fix (failing-first)**: `test_manuscript_truncation_and_baseline_host_fill.py` (`bt_8`) -> **9 failed** (missing `ManuscriptSectionTruncatedError` / host-fill owners; unscoped rejection leaked into `methods`; M2 repro raised `MANUSCRIPT_BINDING_FILTER_REPAIR_EXHAUSTED: MANUSCRIPT_ABSTRACT_LABEL_MISSING_OR_EMPTY, MANUSCRIPT_BASELINE_METHODS_INCOMPLETE, MANUSCRIPT_CONCLUSION_WITHOUT_INTERPRETATION, MANUSCRIPT_RESULT_SUBSECTION_CALLOUT_ONLY, MANUSCRIPT_SECTION_TRUNCATED, MANUSCRIPT_UNBINDABLE_NUMERIC_SENTENCE`).
- **After fix (all green, one file per command)**:
  - `tests/research_agent/reporting/test_manuscript_truncation_and_baseline_host_fill.py` (`bt_12`): **9 passed**
  - `tests/research_agent/reporting/test_manuscript_sections.py` (`bt_20`): **39 passed**
  - `tests/research_agent/reporting/test_manuscript_quality.py` (`bt_21`): **54 passed**
  - `tests/research_agent/reporting/test_manuscript_baseline_coverage.py` (`bt_22`): **16 passed**
  - `tests/research_agent/reporting/test_a_manuscript_repair_tells_the_writer_what_to_fix.py` (`bt_23`): **5 passed**
  - `tests/research_agent/reporting/test_post_binding_writer_recovery.py` (`bt_24`): **208 passed**
  - `tests/research_agent/reporting/test_a_cohort_characteristics_keeps_its_own_facts.py` (`bt_25`): **6 passed**
  - `tests/research_agent/reporting/test_writer_egress_small_cell.py` (`bt_26`): **7 passed**
  - `tests/research_agent/planning/test_reporting_prompt_budget.py` (`bt_27`): **12 passed**
  - `tests/research_agent/reporting/test_descriptive_report_facts.py` (`bt_28`): **34 passed**
  - `tests/research_agent/reporting/test_table_one_names_its_cohort.py` (`bt_29`): **3 passed**
  - `tests/research_agent/reporting/test_structure_repair_keeps_claims_once_and_blocks_whole.py` (`bt_30`): **6 passed**
  - `tests/research_agent/reporting/test_a_writer_failure_is_reported_as_its_own_cause.py` (`bt_31`): **2 passed**

## Out-of-scope / provider notes
- `reporting/write_phase.py` is outside scope; subclassing `ManuscriptSectionContractError` lets `write_phase.py:1944` re-raise `ManuscriptSectionTruncatedError` cleanly without modifying `write_phase.py`.
- Provider-side hidden reasoning-token accounting / model output ceilings (`providers/clients.py`) remain provider-owned; escalated `max_tokens` (up to `16384`) mitigates budget truncation within the Writer owner.
