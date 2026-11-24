STATUS: DONE

## Owner changes
- Plan selection and the approved plan digest share a verified evidence snapshot. The plan scope and selected plan use the same decoded bytes. Preplan literature hashes the bytes it parses. `src/easyicu/research_agent/authority/resume_plan.py:60` · `src/easyicu/research_agent/authority/resume_plan.py:162` · `src/easyicu/research_agent/authority/runtime_artifacts.py:57` · `src/easyicu/research_agent/planning/preplan_literature.py:13`
- Pipeline projects general literature findings from the scientific review's source audit. The review retains database-specific mismatches. A Planner repair reuses the typed judgment of an unchanged omitted clause on the same revised plan. `src/easyicu/research_agent/pipeline.py:3044` · `src/easyicu/research_agent/orchestration/scientific_plan_review_gate.py:450` · `src/easyicu/research_agent/planning/scientific_review.py:4086` · `src/easyicu/research_agent/orchestration/workflow.py:2252`
- Coder recovery rejects byte-identical revisions in the runtime, contract, visual, and prior Critic routes. Existing typed failure and fallback handling receives the rejection. `src/easyicu/research_agent/execution/step_candidate_recovery.py:262`
- Binding produces one deterministic audit for each candidate. Section repair reuses its findings at the same digest and the critique reuses identical text and evidence inputs. Draft delivery builds the open-items appendix from the accepted audit and findings. Layout QA shares its classifier across execution, readiness, and watermark routing. `src/easyicu/research_agent/reporting/write_phase.py:4457` · `src/easyicu/research_agent/reporting/write_phase.py:3442` · `src/easyicu/research_agent/reporting/manuscript_sections.py:826` · `src/easyicu/research_agent/reporting/manuscript_audit_repair.py:2135` · `src/easyicu/research_agent/reporting/manuscript_draft_delivery.py:444` · `src/easyicu/research_agent/reporting/readiness.py:866` · `src/easyicu/research_agent/gates/visual.py:56` · `src/easyicu/research_agent/gates/visual_qa_classes.py:340`
- C152 overlap is at resume plan selection, Planner repair feedback, and the write driver. This branch consolidates those inputs within their owner calls. C152 owns cross-attempt caching and revision limits.

## Advisory findings
Manuscript classification lives at `src/easyicu/research_agent/reporting/manuscript_finding_classes.py:81`.

| Code | Producer | Reason |
| --- | --- | --- |
| `MANUSCRIPT_TITLE_MISSING` | `src/easyicu/research_agent/reporting/manuscript_quality.py:1901` | Title presentation. |
| `MANUSCRIPT_KEYWORDS_MISSING` | `src/easyicu/research_agent/reporting/manuscript_quality.py:1910` | Keyword metadata. |
| `MANUSCRIPT_REPEATED_PARAGRAPH` | `src/easyicu/research_agent/reporting/manuscript_quality.py:1796` | Duplicate paragraph wording. |
| `MANUSCRIPT_REPEATED_SENTENCE` | `src/easyicu/research_agent/reporting/manuscript_quality.py:1819` | Duplicate sentence wording. |
| `MANUSCRIPT_ABSTRACT_CONCLUSION_DUPLICATES_RESULTS` | `src/easyicu/research_agent/reporting/manuscript_quality.py:2013` | Verbatim repetition. Interpretation and coverage have independent checks. |
| `MANUSCRIPT_NUMERIC_OVERPRECISION` | `src/easyicu/research_agent/reporting/manuscript_quality.py:2190` | Display precision for an already-bound value. The literal still passes the STRICT checks. |
| `MANUSCRIPT_DISPLAY_NOT_CALLED_OUT` | `src/easyicu/research_agent/reporting/manuscript_quality.py:2219` | Prose cross-reference to a registered display. |
| `svg_text_overlap_spacing` | `src/easyicu/research_agent/gates/visual_qa_classes.py:45` | Text spacing. |
| `svg_panel_label_title_overlap` | `src/easyicu/research_agent/gates/visual_qa_classes.py:46` | Label and title spacing. |
| `svg_text_outside_canvas` | `src/easyicu/research_agent/gates/visual_qa_classes.py:47` | Annotation placement. |
| `figure_canvas_too_small` | `src/easyicu/research_agent/gates/visual_qa_classes.py:48` | Canvas dimensions. |
| `svg_legend_overlap` | `src/easyicu/research_agent/gates/visual_qa_classes.py:49` | Legend placement. |
| `figure_font_size_below_minimum` | `src/easyicu/research_agent/gates/visual_qa_classes.py:50` | Type size. |

## Failing first and S2015 mutation proof
Base failed all 27 new cases. The implementation passed them. Each listed mutation failed its targeted assertion in a private copy. [c158-verification.json](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_158/tmp/c158-verification.json)
| Removed guard | Failing assertion |
| --- | --- |
| Shared quality audit and Critic memo, independently | Section projection issues no new audit, and identical Critic input gets one review. |
| Advisory entry selection, layout open item, and layout watermark recognition, independently | Style and layout appear in the action list and layout selects draft watermarking. |
| Plan read reuse, plan digest comparison, Planner judgment reuse, literature audit projection, and Coder no-op refusal | Single artifact read, tampered plan rejected, single clause judgment, single source audit, and exact failed Coder candidate rejected on each repair route. |
| Numeric veto, stored-evidence veto, causal-ceiling veto, source/definition vetoes, and bound-file comparison | Unbound number, unverified evidence, association overclaim, each source/definition contradiction, and changed manuscript bytes stay blocked. |
| Missing coverage facts and quality-error selection | Unanswered coverage without host repair facts and a Methods contradiction followed by a style warning stay blocked. |
| Unrecognized hard-validator veto, parameterized | Privacy/egress, runtime image, kernel identity, authority/approval, and restricted compilation block otherwise eligible drafts. |
| Closed layout allowlist and data-integrity override, independently | Annotation overflow is advisory. A value mismatch carrying the same layout code still blocks. |
| Draft review digest comparison | The existing repair test rejects a changed Limitations section outside the rewritten Results. |

## Synthetic measurements
| Question or synthetic case | Review passes or reads, base → current | Model calls, base → current |
| --- | --- | --- |
| Synthetic signal recording, one draft | Quality audits 2 → 1 | External 0 → 0 |
| Synthetic signal recording, repeated identical critique input | Critiques 2 → 1 | External 0 → 0 |
| Synthetic recording plan, omitted clause and literature projection | Clause judgments 2 → 1, source audits 2 → 1 | External 0 → 0 |
| Synthetic measurement plan, resume | Verified artifact reads 3 → 1 | External 0 → 0 |
| Synthetic Coder revisit with the prior Critic finding | Original findings retain authority. | Mock repair calls 2 → 1 |

## Offline replay and verification
- Calibration ran `tools/calibrate_manuscript_replay.py --explain --compare` against the unit baseline at the committed source tip, using `artifacts/corpus/corpus.json` and the supplied `tmp_c50cal/proofs`. The direct replay used `tools/replay_manuscript_gates.py --explain --compare`. The archived paths resolved 17 of 83 records. Replay limits constrain coverage. The archive supplies no live model-call timings.
- Outcomes `passed` 0 → 0 · `draft_with_open_items` 0 → 0 · `blocked` 17 → 17 · `replay_llm_call_required` 0 → 0 · `legacy_evidence_incompatible` 0 → 0. Newly blocked 0. Newly delivered 0. Record transitions none. Deliveries did not decrease.
- Tracked blocker occurrences `MANUSCRIPT_REGISTERED_LABEL_LEAK` 8 → 8 · `MANUSCRIPT_PRIMARY_RESULT_COVERAGE_INCOMPLETE` 5 → 5 · `MANUSCRIPT_UNVERIFIED_EVIDENCE` 3 → 3 · `MANUSCRIPT_METHOD_RECORD_CONTRADICTION` 0 → 0. No record increased. The comparison lists exact counts by archive ordinal. [committed-comparison.json](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_158/tmp/committed-comparison.json)
- Dev9 Python ran `-m pytest -q --tb=short -p no:cacheprovider --basetemp="$TMPDIR/bt_<case>" FILE` per file, with `-m ""` for module graph. Owner, adjacent, public demo, governance, dependency direction, and kernel checks were green. The deliberate replacement skip is at `tests/research_agent/core/test_security_boundary_regressions.py:993`. The receipt lists commands, per-file outcomes, and failing mutation selections. [c158-verification.json](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_158/tmp/c158-verification.json)
- Ruff and `git diff --check` passed. The kernel source membership matched at 578 files. Both size-ratcheted writing stages stayed within their base size. The unit ran owner and adjacent files. Full segmented merge-batch verification remains pending.
