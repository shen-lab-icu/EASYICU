STATUS: STOP remaining reader-prose coverage and an existing conflicting test expectation

Changed:
- `reporting/manuscript_tables.py` removes raw group codes from Table 1 notes and projects registered variance names in variance protocol fields; `planning/method_vocabulary.py` owns those names.
- `reporting/manuscript_post.py` adds phonetic-aware article selection to the robustness-metric sentence.
- `figures/continuous_measurement_audit.py` and `figures/distribution_availability.py` keep availability labels on one line and increase panel spacing.
- `execution/runners/association_publication_figure_renderer.py` grows the canvas if inset forest labels would overlap.
- Added synthetic regression files `test_c11_reader_presentation.py`, `test_c11_availability_label_layout.py`, and `test_c11_association_label_layout.py`.

Failing-first evidence: each new reporting case and each figure renderer case failed before its corresponding change; all new cases passed after. Output was suppressed to satisfy the privacy prefix.

Commands (each executed separately with `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD`, `MPLCONFIGDIR` inside `$TMPDIR`, and a distinct `--basetemp` inside `$TMPDIR`):
- `~/easyicu_dev9/venv311/bin/python -m pytest tests/research_agent/reporting/test_c11_reader_presentation.py -q --tb=no --basetemp=$TMPDIR/bt_c11_final_reporting2` — passed.
- `~/easyicu_dev9/venv311/bin/python -m pytest tests/research_agent/figures/test_c11_availability_label_layout.py -q --tb=no --basetemp=$TMPDIR/bt_c11_after_figure` — passed.
- `~/easyicu_dev9/venv311/bin/python -m pytest tests/research_agent/figures/test_c11_association_label_layout.py -q --tb=no --basetemp=$TMPDIR/bt_c11_final_association` — passed.
- `git diff --check` — passed.

Unresolved:
- The exact origin of `an patient age` was not found. The new article helper is connected to the identified metric template, not arbitrary writer prose (`src/easyicu/research_agent/reporting/manuscript_post.py:2644`).
- A universal registered-level/prose guard is not established: partially labelled claim contrasts can retain codes (`src/easyicu/research_agent/authority/scientific_claims.py:120`), outside the named editing scope. Grouped-summary contracts do not identify the variable scope for their declared group labels (`src/easyicu/research_agent/contracts/manuscript_tables.py:29`). The variance mapping is limited to explicitly named protocol fields.
- An existing test expects raw group codes in table notes (`tests/research_agent/reporting/test_manuscript_tables.py:109`), contrary to this unit's requirement; it was not edited or run under the unit's test restrictions.
