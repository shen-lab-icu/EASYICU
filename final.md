STATUS: DONE

## RC3l trace

| Run | C99 primary aims and refill | C99 timing | C100 labels | C100 deduplication |
| --- | --- | --- | --- | --- |
| E1 pilot4 | Coverage ran. `question_requirements.json.stated` and `.judged` were empty. The primary step's `step_summary.descriptive_estimates.exposure_prevalence` was present but `typed_cohort_input=artifact:analysis_cohort` was outside the occurrence compiler. The normal Writer route did not request C80 refill. | The bound Markdown and PDF text already contained both flags. `delivered_with_open_items.items` included `MANUSCRIPT_TIMING_HANDLING_UNRECORDED` for Methods. The audit had no handling rule. | `delivered_with_open_items.reason_codes` recorded replacements and a missing display label. The PDF still had the catalog admission codes, an unresolved conformance label, a repeated locative and a version code inside a figure export. | The quality audit recorded `MANUSCRIPT_REPEATED_SENTENCE`. `attempts` was empty. The reader retained the matching sentences across the two Conclusions and printed duplicate checklist instructions after hiding issue codes. |
| E2 pilot2 | Coverage ran. `stated[].aim_role` was secondary throughout. C80 refill ran. The scientific claims marked primary belonged to a step whose plan role was sensitivity. The estimate and interval were in the bound sensitivity subsection. The final Abstract Results held another bound result. The original occupied-slot guard skips refill when Results cites another fact. | No matching primary timing repair in the bound text or receipt. | The open items reported missing display labels. The context registered an admission-type source concept and domain while the plan omitted expanded level labels. | Repair `attempts` was empty. The Abstract and main Conclusions repeated the same interpretation. |
| M2 pilot2 | Coverage ran with a primary `prediction_model` requirement and owner in `judged[].owner_step_ids`. C80 refill populated held-out metrics. It had no clinical aim and cohort projection for Abstract Background. The receipt placed `MANUSCRIPT_PRIMARY_AIM_RESULT_UNAVAILABLE` in Conclusion, where C99 looked for Abstract metrics. | The bound text and PDF carried the missing-time flag. The receipt recorded unrecorded handling. | The receipt retained a missing display-label editorial item. The reader projection did run. | Repair `attempts` was empty. The two Conclusions retained an identical sentence. |

All three PDF receipts had `status=rendered` and `bound_manuscript_sha256` matched the repair receipt's `delivered_bound_sha256`. E2 and M2 had `writer_request_receipts[].fallback=true` and `manuscript_critique.reviewer=HostWriterFallback`. E1 had the normal Critic. M2's final `run_status.manuscript_outcome.status` was `not_passed`, with `gates.evidence_complete=false`.

The common route is bind and C99, then reader projection and review, then the PDF from the bound reader text. See `write_phase.py:3253`, `:3284`, `:3914` and `:3951`. C80 sets refill sections before binding (`write_phase.py:4442`, `:4459`) and takes the early editorial route (`manuscript_audit_repair.py:1665`). The saved receipts show no later repair candidate replacing these manuscripts. The post-bind fallback adds templates and open items (`manuscript_draft_delivery.py:732`).

## Root cause and changes

The timing producer's aggregate export omits a handling field (`deterministic_missingness.py:1337`). The reader audit projects captions and tables (`manuscript_reader.py:42`) but a figure's embedded axis comes from its own producer (`manuscript_figures.py:360`). Original reader deduplication skipped Abstract Conclusions (`manuscript_surface.py:699`).

- `manuscript_answer_coverage.py:115`, `:172`, `:460` and `descriptive_report_facts.py:873` admit the verified primary distribution on its recorded analysis cohort after Writer filtering. The denominator uses the cohort-size source only when the owner records the same denominator (`:976`). The existing timing owner requires an actual source rule (`manuscript_answer_coverage.py:311`).
- `manuscript_host_convergence.py:166`, `:268`, `:317` place registered primary estimates in the plan's primary subsection and retain other supported Abstract Results. The original subsection choice followed the producer's plan role when a claim role had no matching role-specific heading (`authority/manuscript_claim_policy.py:599`).
- `prediction_manuscript_methods.py:272` supplies the prediction aim and cohort from verified context. C99 checks the registered interpretation in the Conclusion (`manuscript_answer_coverage.py:207`).
- `manuscript_labels.py:135`, `:462`, `:513` and `figures/display_labels.py:180` project source-scoped admission categories, validation status, conformance and score versions. `manuscript_surface.py:186`, `:733` and `latex.py:379` collapse identical visible checklist lines and repeated typeset conclusions. The PDF keeps the main Conclusion when its complete text was repeated in the Abstract.

## Tests and mutation proof

`python -m pytest tests/research_agent/reporting/test_rc3l_manuscript_pdf_coverage.py -q --tb=line --basetemp=$TMPDIR/bt_22` used the requested venv and worktree PYTHONPATH. All new cases failed on the base at the assertions below and passed with the fix. Each mutation was isolated in private scratch.

| New test | Removed guard and failing assertion |
| --- | --- |
| `registered_primary_claim_delivered_under_primary_results` | Remove primary placement, then separately remove required-estimate attachment to occupied Abstract Results. The primary subsection OR/CI and Abstract OR/CI assertions fail respectively. |
| `prediction_fallback_pdf_names_clinical_aim_and_cohort` | Remove the verified-context aim or use Abstract metrics as the Conclusion requirement. The clinical aim/cohort assertion or the no-duplicated-metrics assertion fails respectively. |
| `analysis_cohort_occurrence_reaches_pdf_without_question_memo` | Remove plan-owned distribution coverage. The PDF Abstract occurrence sentence assertion fails. |
| `fallback_pdf_omits_verbatim_conclusion_repeat` | Remove LaTeX conclusion deduplication. The single-interpretation assertion fails. |
| `catalog_admission_categories_reach_pdf_table` | Remove the catalog-level lookup. The expanded PDF category assertion fails. |
| `registered_status_and_locative_label_read_as_prose` | Remove validation names, conformance names or the locative collapse independently. Each corresponding prose assertion fails. |
| `audit_tick_formats_the_registered_score_version` | Remove versioned acronym formatting. The figure tick assertion fails. |
| `reader_checklist_deduplicates_identical_display_instructions` | Remove the identical-line guard. The single-instruction assertion fails. |

Owner and adjacent reporting and figure files ran one per `python -m pytest FILE -q --tb=line --basetemp=$TMPDIR/bt_N`. The per-file results are in private scratch `validation.tsv`. C110, U14 and the post-binding Writer-recovery cases passed after preserving checklist paragraphs, Writer repair feedback and the obligations for explicit aims. Static architecture, module graph (`-m ""`), repository hygiene, architecture measure, package dependency directions, kernel identity and `ruff check --no-cache` passed. The full segmented merge suite is a lead-level check.

## Offline replays

- RC3l before/after `tools/replay_manuscript_gates.py --explain --compare` stopped for all three runs at missing protected cohort proofs and archived numeric-provenance findings. No full archived PDF regeneration was certified. Isolated replay on the verified aggregates admitted and strictly bound E1 occurrence, retained its timing disclosure and resolved the reader/table labels. The E1 figure label owner normalized the registered version input. The E2 refill placed intervals in both requested sections and its table used expanded admission categories. The M2 projection populated the clinical aim and eligible cohort. Reader projection removed the E1 checklist repeats and the PDF projection removed the duplicate Conclusion in each saved text.
- S2023 `tools/replay_manuscript_gates.py --explain --compare` and `tools/calibrate_manuscript_replay.py --explain --compare` with the supplied proof root. Resolved 17 of 83 corpus records. Newly blocked 0 and newly delivered 0. Watermarked draft and pass counts were unchanged. All resolved records were already blocked at the base. No tracked finding count increased on any resolved record. The private `corpus-delivery-metrics.tsv` records each resolved record's outcome and before/after counts for `MANUSCRIPT_REGISTERED_LABEL_LEAK`, `MANUSCRIPT_PRIMARY_RESULT_COVERAGE_INCOMPLETE`, `MANUSCRIPT_UNVERIFIED_EVIDENCE` and `MANUSCRIPT_METHOD_RECORD_CONTRADICTION`.
