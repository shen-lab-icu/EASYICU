# KNOWN_REGRESSIONS

Regressions found by live pilot runs or corpus replay, with the first-bad unit found by bisection on the first-parent merge chain. Supervisor S2126: each bisected introducing unit is recorded here. A row stays after its fix as the history of the class.

| Symptom (reason code) | Introduced by | Found by | Fixed by | Guard |
|---|---|---|---|---|
| Host Table 1 baseline sentence prints raw column/level codes (`med`, `adm`, `charlson mean`) → `MANUSCRIPT_REGISTERED_LABEL_LEAK` | U33 `416d01c7d` (raw-code fallback in the Table 1 fact) | RC3g live E1 g56 (pilot4) | C68 `ce4c0d42d` (unresolved variables/levels are omitted, never printed) | `tests/research_agent/reporting/test_cohort_and_diagnostic_facts_c68.py` |
| `MANUSCRIPT_PRIMARY_RESULT_COVERAGE_INCOMPLETE` although the primary facts are registered (bound body projected after fact compilation) | C38 `9a70a9ed5` | RC3g live E1 g56; corpus replay of RC3 passes | C68 `ce4c0d42d` (coverage requests host refill, incl. Abstract Results) | same file |
| Data-quality figure SVG audit matches part of a source-defined timestamp name as the outcome code → label leak | C16 `0b3fb6908` | C68 analysis of E1 g56 manifest | C68 `ce4c0d42d` | `tests/research_agent/reporting/test_manuscript_figures.py` |
| `delete_unsupported_claim` deletes verified, evidence-bound Table 1 / cohort sentences | U40 `9fc4444f7` | RC3g live E1 g56 audit_repair attempts | C68 `ce4c0d42d` | `test_cohort_and_diagnostic_facts_c68.py` |
| Prediction metric citation not rebound (aliases, printed precision, ambiguous owner stopped the sentence) | C42 `4c60582b8` (incomplete rebind) | RC3g live M2 g56 (pilot4) | C72 `5c17b7374` | `test_c72_prediction_metric_citation.py` |
| Layout-only figure QA no longer delivers the watermarked draft | C40 `45b5c04b8` | b105 webserver segment | C65 | `tests/webserver/test_layout_only_figure_qa_delivery_projection.py` |
| Host Table 1 availability sentence cites `table_one.*.nonmissing_n` that is not a registered NumericClaim and prints the raw column → `MANUSCRIPT_UNVERIFIED_EVIDENCE` | C68 `ce4c0d42d` (availability sentence added without claim registration) | RC3h live E2 g6 / E2 g56 | C78 `cb2b4c7be` (both cells registered before binding; unresolved label omitted) | `tests/research_agent/reporting/test_host_manuscript_numeric_authority.py` |
| Digits inside registered labels (Sepsis-3, first 24 hours) bound as numeric claims → `MANUSCRIPT_UNVERIFIED_EVIDENCE` | not bisected (label projection matched the inline footnote marker before the full definition) | RC3i live DE1 g6 / E2 g6 | C78 `cb2b4c7be` (host-rendered label spans opaque to the binder) | same file, parametrized: Day-7, Sepsis-3, 24 hours, KDIGO stage 2 |
| Layout-only figure QA reason codes emitted before draft verification (5 visual-QA tests red) | C65 merge `e4790326f` | b110 figures_gates segment | C82 `69a88cd14` | `tests/research_agent/reporting/test_layout_qa_completion_reason_codes.py` |

Corpus check (lead replay report, every RC): the per-record counts of `MANUSCRIPT_REGISTERED_LABEL_LEAK` and `MANUSCRIPT_PRIMARY_RESULT_COVERAGE_INCOMPLETE` must not rise against the previous RC's replay report. The corpus is DUA-bound and stays out of CI; the CI guards are the synthetic tests above.
