STATUS: STOP editable text unavailable for raster-only figure labels

## Changes

- The archived E3 `manuscript_scaffold.md:56` already contains “an patient age”. `artifacts/E3_rc3/agent_plan.json:116` records “Patient age” as the label. The Writer response precedes binding at `agents/reporting.py:433` and enters the scaffold checkpoint at `reporting/write_phase.py:2343`. The existing template article choice was for robustness metrics.
- `agents/reporting.py`, `reporting/manuscript_surface.py`, `manuscript_post.py`, `manuscript_quality.py`, and `manuscript_provenance.py` share the phonetic article rule, clean the Writer response, and audit/repair the post-binding reader output while preserving numeric markers.
- `reporting/manuscript_labels.py`, `manuscript_figures.py`, and `manuscript_reader.py` scan projected prose, table cells, headers, notes, captions, and digest-verified SVG text. Registered-key leaks block delivery. Known labels absent from the registry produce editorial findings. Numeric ticks are treated as category codes when the axis names a registered group variable.
- `reporting/write_phase.py`, `readiness.py`, `manuscript_audit_repair.py`, `manuscript_draft_delivery.py`, and `manuscript_finding_classes.py` carry these findings into draft eligibility and the publication gate.
- `contracts/manuscript_tables.py`, `reporting/manuscript_tables.py`, and the landmark-survival, continuous-landmark-survival, and target-trial executors carry grouping scope and level identity through grouped summaries. Historical declarations can omit the new fields.
- `figures/publication.py`, `causal.py`, and `skill.py` fit axis text to rendered geometry. Layout changes in the cohort-flow, cross-sectional-phenotyping, continuous-landmark-survival, robustness, target-trial, and trajectory-selection figure runners preserve whole words and add space where required.
- The parametrized Agg test exercises forest, survival, calibration/ROC, prevalence and distribution/availability, cohort flow, phenotyping and trajectory, causal, sensitivity, and supplementary renders. It measures visible text with `get_window_extent` and checks word boundaries, overlap, and canvas clipping.

## Failing first and final verification

Each command ran one file with the designated Python and private base temp.

```sh
export PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" MPLCONFIGDIR="$TMPDIR/mpl"
~/easyicu_dev9/venv311/bin/python -m pytest "$file" --basetemp="$TMPDIR/bt_c16_final_${stage}_${name}" -q --tb=no
```

| File under `tests/research_agent/` | Base | Patched |
| --- | --- | --- |
| `reporting/test_c16_reader_article.py` | 3 failed | 3 passed |
| `reporting/test_c16_reader_labels.py` | 4 failed | 4 passed |
| `figures/test_c16_reader_figure_layout.py` | 20 failed, 20 passed | 40 passed |

The shared publication export module passed the figure source preflight. The static validator cannot follow the delegated export calls in renderer modules. The Agg run exercised the plotted output and shared exporter.

## Boundaries

- `authority/scientific_claims.py:120` emits both codes when a contrast has only partial label coverage. The v4 scorer roster lists that file at `benchmarks/figure2_canonical9/figure2_paper_rubric_v4.json:387`. It remains sealed. The reader gate blocks a registered code in that output.
- `reporting/manuscript_figures.py:320` requires a unique verified SVG sibling to inspect figure glyphs. A raster-only or outlined-text legacy export has no verified editable text for this check.
- The standalone Writer-only replay writes its report file at `reporting/writer_only_migration.py:1210`. The configured manuscript delivery gate and registered report reader are covered by this unit.
