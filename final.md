STATUS: DONE

### Saved-run audit

- `artifacts/E1_g6_rc3d` — `manuscript_scaffold_bound.md:65` and `:82` contain the `age` and `sex` prose coordinates flagged by the reader audit. `manifest.json:5181` records `MANUSCRIPT_REGISTERED_LABEL_LEAK` on prose, figure captions and figure labels. `manuscript_quality_audit.json:10` records a Conclusion repetition warning. `manuscript_critique.json:5` gives the fail-safe label concern. The saved run's preview stop now projects `manuscript_critique_blocked` on read-only inspection.
- `artifacts/E2_g6_rc3d` — `manuscript_scaffold_numeric_filtered.md:9`, `:31` and `:33` expose `death`, and `:51` exposes `adm`. `manifest.json:8453` records the prose, table-header and table-note leak. Rebuilding the header and note from `analysis_plan.json` `steps[].table_one_spec.group_by` and the context reproduces the `death` hit inside source-bound group labels. `manuscript_quality_audit.json:18`, `:25` and `:32` record an incomplete and empty Conclusion and a truncated Abstract. `manuscript_audit_repair.json:493` records the refill attempt, and `:602` names the reader-label validator as the stop.
- `artifacts/E2_g56_rc3d` — `manuscript_scaffold_numeric_filtered.md:10`, `:12` and `:60` expose `death`, and `:56` exposes `adm`. `manifest.json:8164` reports the same exhibit surfaces and the Table One reconstruction reproduces the same `death` hit. `manuscript_quality_audit.json:23` and `:30` record a short Conclusion without interpretation. `manuscript_critique.json:10` and `:11` identify the nested Wald comparison and the complete-case measurement-audit claim. `manuscript_audit_repair.json:498` and `:532` record unresolved binding filter removals.
- Convergence treated a repeated claim token as duplicate across Results and Conclusion, although binding renders an estimate in one and an interpretation in the other. The old refill excluded any digit in an interpretation's registered scope and relied on a required-section floor finding to retry. The E2 repairs consequently lost interpretations or stopped before editorial delivery.

### Changes

- `manuscript_host_convergence.py`, `manuscript_audit_repair.py` and `manuscript_quality.py` retain registered interpretations, refill short or empty sections through STRICT binding, and use the same claim's Results authority for any numeric scope stated in the interpretation.
- `manuscript_labels.py`, `manuscript_reader.py`, `manuscript_tables.py`, `manuscript_figures.py` and `composite_descriptive_figure_executor.py` project registered labels in prose and exhibits. Table audits recognize their exact source-bound names. Unresolved machine keys remain blocking, and findings record the affected keys for diagnosis.
- `write_phase.py` preserves verified method and plan-review fact lines during substitution. With `manuscript_draft_delivery.py`, it limits typed open items and watermarked delivery to eligible editorial drafts. A genuine critique block stops document publication.
- `completion.py`, `agent_pipeline_runs.py` and `stop_next_actions.py` surface `manuscript_critique_blocked`, the persisted concern and a writing-regeneration instruction. The existing STRICT stop retains priority when the final manuscript state records it.

### Verification

Each command used `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD` and `~/easyicu_dev9/venv311/bin/python`.

- Failing first: `-m pytest tests/research_agent/reporting/test_c31_manuscript_delivery.py --basetemp=$TMPDIR/bt_3 -q` reproduced claim loss, missing Abstract refill and label substitution, generic critique stops, and editorial downgrade of a genuine block. Output is in `$TMPDIR/c31-before.log`.
- Failing first: the same file with `--basetemp=$TMPDIR/bt_5 -q` reproduced altered claim syntax, missing Table One alias authority, lost figure labels and a refill skipped for registered numeric scope. Output is in `$TMPDIR/c31-followup-before.log`.
- Passed: `-m pytest tests/research_agent/reporting/test_c31_manuscript_delivery.py --basetemp=$TMPDIR/bt_18 -q -p no:cacheprovider`.
- Passed: `-m pytest tests/governance/test_arch_measure.py --basetemp=$TMPDIR/bt_16 -q -p no:cacheprovider`.
- Passed: `-m pytest tests/governance/test_research_agent_module_graph.py --basetemp=$TMPDIR/bt_17 -q -p no:cacheprovider`. The configured test selection deselected a case. The checked-in module graph baseline test ran.
- `git diff --check` and the `run_write_phase` function-length check passed.

The archived runs omit registered exhibit bytes. That prevents a full replay and exact identification of the E1 figure-caption and SVG-label keys. The saved figure findings identify the surfaces, and synthetic runs exercise caption and source-figure projection through their owners.
