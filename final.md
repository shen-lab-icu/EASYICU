STATUS: STOP category meanings, grammar producer, and figure review remain unresolved

Changed:
- `src/easyicu/research_agent/reporting/manuscript_surface.py`: audit and host cleanup catch shorter repeated prose; the reader strips orphan numeric evidence wrappers.
- `src/easyicu/research_agent/reporting/manuscript_provenance.py`: strip the same orphan wrapper in structured reader blocks while retaining ordinary citations.
- `src/easyicu/research_agent/reporting/manuscript_labels.py` and `manuscript_tables.py`: use source descriptions and the existing concept dictionary for missing or raw variable labels in tables.
- `tests/research_agent/reporting/test_c11_reader_rendering_regressions.py`: synthetic regressions for repeats, evidence markup, and dictionary-backed table labels; distinct numerical statements remain intact.

Failing-first: each new regression failed with an assertion on the base implementation. The same file passed after the changes. Failure details were discarded to comply with the output restriction.

Test command, run before and after with distinct basetemp directories under the designated private directory:
`PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" ~/easyicu_dev9/venv311/bin/python -m pytest tests/research_agent/reporting/test_c11_reader_rendering_regressions.py -q --basetemp="$TMPDIR/bt_c11_verified"`
Result: failed before; passed after. `git diff --check` passed.

Not completed:
- The shorter-sentence threshold explains one missed class, but the delivered manuscripts were not exhaustively matched against the audit; sentence-boundary and citation variants remain unverified.
- Category values and variance method names still need source-owned, scoped display mappings; the new test covers a variable name, not every raw token in reader tables or prose.
- The orphan wrapper's upstream producer was not established; the evidence binder handles doubled evidence placeholders at `src/easyicu/research_agent/authority/evidence_store.py:3281`.
- Article selection producing the reported grammar was not located or repaired.
- Figure causes were not confirmed against rendered artifacts. Potential wrapping owners are `src/easyicu/research_agent/figures/continuous_measurement_audit.py:621` and `src/easyicu/research_agent/figures/distribution_availability.py:263`; association label placement is outside `figures/` at `src/easyicu/research_agent/execution/runners/association_publication_figure_renderer.py:211`.
