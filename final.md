STATUS: STOP unresolved adjacent reporting failures

### Changes

- `manuscript_labels.py` uses the supplied claim labels when the run context is absent and applies the existing label validation.
- `manuscript_post.py` keeps the short-time scanner on typed Methods rules outside the separately scanned exposure-group definitions. Group-level identifiers stay out of numeric binding. Exact source-field and registered value checks still apply.
- `descriptive_report_facts.py` restores the verified primary cohort denominator for callout-only Cohort characteristics alongside clustered exposure Results.
- `write_phase.py` delegates deterministic critique annotations to `manuscript_finding_classes.py`. The write-phase length test passes at its existing limit.
- Reporting test edits are in `test_a_draft_without_an_owner_section_is_the_writers_failure.py`, `test_bibtex.py`, `test_c11_reader_presentation.py`, `test_c11_reader_rendering_regressions.py`, `test_c16_reader_labels.py`, `test_c23_paper_language_concept_labels.py` and `test_manuscript_quality.py`. BibTeX exercises the publication owner with a STRICT-bound synthetic manuscript and a confirmed plan selection.

### Failure classification and scratch mutation

| Test | Class, introducing change, fix | Product mutation and observed failure |
| --- | --- | --- |
| `test_the_names_are_english_and_carry_no_value_or_markup` | a, C23 `c8ed86572`, glossary lookup lacked run context for a scientific claim. Restored source-bound claim naming. | Existing test passed after product fix. |
| `test_the_repair_loop_asks_for_the_section_and_fails_closed_without_it`, both cases | c, U39 `c77fa39a9` and `d381f3bc6` added figure callouts, planned steps and question coverage to the handoff. Supplied those fields. | Removed absent-target repair routing. Both retry-count assertions failed. |
| `test_the_hosts_lines_bind_their_numbers_to_the_grouping` | a, C36 `fecfbc92a`, category coordinates entered the numeric scanner. Kept group definitions on their definition scanner. | Existing test passed after product fix. |
| `test_only_the_numbers_a_fact_states_from_its_parameters_bind` | a, C36 `fecfbc92a`, group coordinate was reported alongside the genuinely unbound threshold. Same product fix. | Existing test passed after product fix. |
| `test_an_extra_number_on_an_exact_fact_line_is_still_untraced` | a, C36 `fecfbc92a`, group coordinate was reported alongside the extra unit number. Same product fix. | Existing test passed after product fix. |
| `test_decimal_window_and_threshold_bind_to_each_own_level` | a, C36 `fecfbc92a`, category coordinate blocked verified decimal rules. Same product fix. | Existing test passed after product fix. |
| `test_the_sentence_filter_keeps_the_hosts_lines` | a, C36 `fecfbc92a`, false unbound coordinates removed exact rule lines. Same product fix. | Existing test passed after product fix. |
| `test_the_write_phase_binds_the_hosts_lines` | a, C36 `fecfbc92a`, filtering lost verified Methods rules. Same product fix. | Existing test passed after product fix. |
| `test_report_only_binding_uses_verified_grouping_facts_without_mutation` | a, C36 `fecfbc92a`, report-only STRICT rejected the same category coordinates. Same product fix. | Existing test passed after product fix. |
| `test_pipeline_writes_bib_alongside_tex` | c, C31 `4f2a6d572` ended export after a blocked critique. The mock Writer failed on both revisions. Supplied a bound manuscript at publication. | Removed planned reference export. The sibling BibTeX existence assertion failed. |
| `test_pipeline_without_requested_references_inlines_the_bibliography` | c, C31 `4f2a6d572`, same Writer fixture drift. Preserved the no-sibling check and pinned the inline cited record. | Removed fallback to inline bibliography. The external bibliography directive exclusion assertion failed. |
| `test_registered_group_codes_do_not_reach_reader_table_notes` | c, C36 `fecfbc92a`, added a lookup of the planned analysis role. Supplied the Table One step role. | Used raw levels in the SMD note. The raw-group-code exclusion assertion failed. |
| `test_raw_variable_label_resolves_from_dictionary_for_table` | b, C30 `1fac60f28` made the explicit supplied label authoritative even when it equals the key. Exercised source fallback with an omitted label. | Removed fallback for omitted labels. The reader row label assertion failed. |
| `test_reader_delivery_blocks_registered_keys_and_surfaces_missing_names` | c, C23 `c8ed86572` began reading the descriptor description during projection. Supplied a typed descriptor. | Removed audit detection of raw registered keys. Expected reader refusal was absent. |
| `test_registered_label_in_legacy_caption_note_and_cell_follows_tex_language` | b, C31 `4f2a6d572` applies registered labels in sentence case in running prose. Pinned projected caption and note wording separately from the cell. | Removed in-sentence casing. The English caption assertion failed. |
| `test_write_phase_persists_quality_gate_and_non_authoritative_reader` | c, C31 `4f2a6d572` applies the Abstract Results and Conclusions prose floor. Made those slots substantive so this case isolates the empty Conclusion. | Removed required-section prose floor. The persisted finding-set assertion failed. |
| `test_write_phase_keeps_stages_bounded` | a, U33 `81d9ed034` merged at `416d01c7d` first exceeded the limit. C40 `64479883a` grew the stage further. Extracted critique annotation. | Existing test passed after product fix. |
| `test_clustered_distribution_without_table_one_fills_callout_only_cohort_characteristics`, clustered case of `test_approved_clinical_inequality_and_bracket_display_labels_survive_full_binding` | a, `43fdac933`, received through `4a77713ac`. A primary exposure-only report fact lost its verified cohort denominator. Restored the fallback while preserving mandatory Results placement. | Both unchanged files passed after product fix. |
| `test_historical_method_rules_keep_their_exact_words_and_binding` | a, C36 `fecfbc92a`, the short-time scanner treated historical exposure-level identifiers as values. Kept historical group definitions on their definition scanner. | Existing test passed after product fix. |

### Verification

- Private driver `probe.py` ran each file in its own `~/easyicu_dev9/venv311/bin/python pytest_offline.py -q -s --tb=no -o addopts= -p no:cacheprovider --basetemp="$TMPDIR/bt_N" FILE` command. It used `PYTHONPATH=$PWD/src:$PWD` at the baseline and appended `$RUN_WW3_GUARD` elsewhere. The runner blocked network sockets and retained only verdicts and code locations.
- Driver modes `base`, `tip_orig`, and `final` cover the named files. All named files failed at the tip and pass on this branch. The baseline already failed the length assertion and predates the C11 presentation, C11 rendering, C16 and C23 files. The remaining named files passed at the baseline.
- With `C47_REBIND_FIGURE2=1`, driver mode `gov` passed the architecture measure, module graph and Figure 2 versioned CI files. The Figure 2 roster and digest were rebound to a manifest in the private scratch directory for that run.
- All discovered same-owner reporting files completed individual starting-tip runs in `adjacent_orig` and `override_adjacent_tip`. The private `adjacent-triage.md` records the failing cases, classifications, branch reruns and unresolved findings. Existing adjacent fixture and contract tests remain unedited.
- `tools/replay_manuscript_gates.py` is absent at the unit tip. Replay targets are claim-label authority, STRICT numeric binding of typed method facts and descriptive cohort placement. Corpus blocks, reasons and delivery totals could not be measured offline here.
