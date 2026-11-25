STATUS: DONE

## Saved-run diagnosis

| Run | Label or internal code and its source |
| --- | --- |
| DE1 | `sep3_sofa1_max=0` already had the short name “No recorded Sepsis-3 event” in `artifacts/DE1/pipeline/*/analysis_plan.json:1511`. The same plan’s estimand copies the literal level, reference and contrast codes at :1521 into the bound Abstract and Methods at `manuscript_scaffold_bound.blocked.md:9` and :95. Methods also copies `window_presence_max` from `research_context.json:19522` into the unit-rule sentence at :123. The description and placeholder are visible at :121. The saved headline is at `artifacts/DE1/quality_gate.json:4`. |
| E1 | Same group coordinate and unit rule. See `artifacts/E1/pipeline/*/analysis_plan.json:1521` and :1531, `research_context.json:549`, and `manuscript_scaffold_bound.blocked.md:95`, :123 and :125. The Chinese follow-up repeats the English catalog description at `artifacts/records/E1.json:495`. The short name and description are separate catalog entries at `catalog.py:239` and :468. The browser lifts the assistant’s question text at `screens-guided-pi-session-view.js:213` and renders it at :264. |
| E3 | `strict_kdigo_window_stage` is a registered materialization rule copied from `artifacts/E3/pipeline/*/research_context.json:4753` into `manuscript_scaffold_bound.blocked.md:279`. The quality audit names it at `manuscript_quality_audit.json:51`. The bound draft also has editorial gaps for ordinal group labels. |
| M2 | `whole_stay_any_truthy` and `first_truthy_event_time` are registered extraction rules printed in `artifacts/M2/pipeline/*/manuscript_scaffold_bound.blocked.md:967` and :971. The first appears at `manuscript_quality_audit.json:44` and is declared by `materialized_metadata.py:1597`. The staged M2 copy lacks the research-context file. |

The Methods owner copied the extraction rule from the registered variable’s unit normalization. See `manuscript_method_facts.py:140` and :155. DE1/E1’s saved group finding and all four saved unregistered-code findings lack an excerpt and sentence index. See the `manuscript_audit_repair.json` findings at DE1:190/:199, E1:389/:398, E3:292 and M2:428. Base C172’s audit → substitution → excerpts → targets replay found no usable Writer target for those saved stops. The quality audit had retained token excerpts separately. On the current code the reader-view replay resolves the four runs’ blocking label findings. Archived bound DE1/E1 estimands retain their numeric claim markers and therefore remain protected from sentence rewrite by `manuscript_audit_repair.py:1654`. Fresh drafts render the registered group names before binding.

## Changes

- `catalog.py`, `registered_event_labels.py`, `manuscript_labels.py`, `manuscript_tables.py` and `manuscript_method_facts.py` resolve short concept names, render registered group and materialization rules, and recognize the exact legacy approved event names.
- `manuscript_audit_repair.py` consumes whole-sentence label excerpts. `manuscript_sentence_context.py`, `manuscript_surface.py` and `manuscript_sections.py` share section naming without introducing a dependency cycle.
- `user_visible_text.py` localizes exact dictionary-description matches in follow-up chip text. `completion.py` and `agent_pipeline_runs.py` surface the typed manuscript integrity stop in run status and the quality gate’s existing `manuscript_checks_not_passed` headline. Readiness still derives analysis validation independently at `readiness.py:2264`.
- Base diff checked. Sealed files, kernel membership, ratchets and lead-owned JS are untouched.

## Tests and mutation proof

New reporting and web files failed on the base and passed on the implementation. All mutations ran in scratch copies. Each row identifies the failing assertion.

| Test | Removed guard and failing assertion |
| --- | --- |
| `test_registered_event_group_expression_uses_short_label` | Typed event name assignment → recorded and no-recorded labels differ. |
| `test_registered_threshold_expression_uses_its_group_rule` | Threshold rule naming → registered name differs. Decimal-continuation guard → shorter cutoff is incorrectly substituted into a different threshold. |
| `test_catalog_concept_without_short_label_uses_registered_key` | Exact description shortening → long description remains in the label map. |
| `test_label_findings_carry_whole_sentences_into_targeted_repair` | Excerpt capture → expected Methods and Results sentences are absent. |
| `test_registered_methods_render_group_and_unit_rules` | Estimand group projection → registered contrast wording is absent. Unit-rule projection → registered observation wording is absent. |
| `test_saved_unit_rule_is_audited_and_deterministically_repaired` | Archived unit-rule substitution → readable observation wording is absent. |
| `test_legacy_registered_event_labels_still_project_as_short_names` | Exact historical level-name acceptance → no table labels can be projected. |
| `test_followup_chip_projects_dictionary_description_to_short_label` | Follow-up label projection → chip retains the description. |
| `test_run_headline_uses_the_registered_manuscript_integrity_stop` | Receipt detection before analysis gate → run status reports the generic analysis reason. Headline branch → the quality gate loses the manuscript detail. |

Pytest ran one file per command via `python -m pytest "$file" --basetemp="$TMPDIR/bt_$name" -q` with the prescribed interpreter and PYTHONPATH. The module graph used `-m ""`. Per-file adjacent results and log paths are in `$TMPDIR/c174-replay/adjacent-results.tsv`. C172 recovery, label and write-phase tests, run-status and quality-gate tests, governance, dependency directions, kernel identity, static frontend ownership and Ruff were verified in this unit. Full segmented-suite verification remains a batch-level check.

## Offline replay

Run the label-only replay from the worktree with `PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" ~/easyicu_dev9/venv311/bin/python "$TMPDIR/c174-replay/labels.py" "$TMPDIR/c174-replay/verified-labels.json"`. It calls all four C172 functions on the saved scaffold, the bound copy and a reader projection. The projection is diagnostic and carries no delivery authority.
Replay the corpus with the same interpreter and PYTHONPATH using `python tools/replay_manuscript_gates.py --corpus artifacts/corpus/corpus.json --scratch "$TMPDIR/c174-replay" --output "$TMPDIR/c174-replay/verified-corpus.json" --compare "$TMPDIR/c174-replay/base-corpus.json"`. The base run used the same command without `--compare` and reproduced identically from a clean base snapshot.

| Gate code | Base vs current | Newly blocked |
| --- | --- | --- |
| `MANUSCRIPT_REGISTERED_LABEL_LEAK` | Same archived blockers | 0 |
| `MANUSCRIPT_UNREGISTERED_READER_CODE` | Absent from both archived blocking results | 0 |
| `MANUSCRIPT_DISPLAY_LABEL_MISSING` | Editorial finding | 0 |
| `MANUSCRIPT_DISPLAY_LANGUAGE_MISMATCH` | Absent from both archived blocking results | 0 |

Corpus comparison found no newly blocked manuscripts, reason changes or delivery losses. Archive proof and delivery limits present on the base also remain in the current replay.
