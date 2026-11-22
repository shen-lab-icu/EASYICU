STATUS: DONE

## Changes

- `reporting/manuscript_labels.py` resolves CJK concept names from the existing English registry or the humanized source concept key. It also projects registered aliases in surrounding text. The Planner continues to supply presentation labels through `planning/progressive_compiler.py:3717` and `authority/plan_scope.py:378`.
- `execution/runners/bound_variable_display.py`, `figures/association.py` and `figures/display_labels.py` use the shared resolver. The leak ran from the bound exposure label into both contrast descriptions at `execution/runners/landmark_spline_robustness_executor.py:326`, then into the legend and plot interpretation at `execution/runners/robustness_figure_executor.py:805` and `execution/runners/robustness_figure_executor.py:992`.
- `reporting/manuscript_tables.py`, `reporting/manuscript_figures.py`, `reporting/registered_report_inputs.py` and `reporting/write_phase.py` project labels during reporting from verified inputs. The Chinese rendering retains the Chinese label.
- `reporting/manuscript_reader.py` and `reporting/latex.py` reject unresolved CJK on English exhibit surfaces. The reader audit checks figure captions, SVG text and accessibility descriptions, and table captions, cells and notes.
- Added `tests/research_agent/reporting/test_c23_paper_language_concept_labels.py` with a synthetic registry and synthetic aggregate displays.

## Verification

Ran only the new test file, once with the production changes reversed and once after reapplying them.

```bash
c23_pytest() {
  PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD PYTHONDONTWRITEBYTECODE=1 \
    XDG_CACHE_HOME="$TMPDIR/cache" MPLCONFIGDIR="$TMPDIR/mpl" \
    ~/easyicu_dev9/venv311/bin/python -m pytest \
    tests/research_agent/reporting/test_c23_paper_language_concept_labels.py \
    --basetemp="$TMPDIR/$1" -p no:cacheprovider --assert=plain --tb=line -q
}
# With the production patch reversed
c23_pytest bt_7
# With the production patch applied
c23_pytest bt_8
```

- Before (`c23-before.log:16`): 4 failed. The failures came from CJK in the drawn text and caption (both registry and fallback cases), the English TeX still carrying the source label, and the reader audit accepting unresolved CJK.
- After (`c23-after.log:2`): 4 passed, including Chinese TeX and the unresolved English caption, note and SVG accessibility checks.
- From the synthetic test output directory, ran `xelatex -no-shell-escape -interaction=nonstopmode -halt-on-error paper_en.tex` and `pdftotext paper_en.pdf "$TMPDIR/c23-pdf-extracted.txt"`. Extracted text contained the English caption, table note and cell with zero CJK matches (`c23-pdf-check.log:1`).

## Verification limits

- The original study was not rerun. Historical figure bytes are preserved. A legacy figure with CJK baked into its image requires regeneration. The reader checks editable SVG text when a verified companion is available.
