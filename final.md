STATUS: DONE

## Changes

- `reporting/manuscript_source_name.py`, `population_selection.py`, and `write_phase.py` generate the Title, Abstract, and Methods data source statements from the frozen registration. Official release claims require a matching catalog record and any pinned digest. The statements include the registered release identifier, recorded version, origin, and ICU-stay analysis unit. STRICT scientific binding runs before the host adds release metadata.
- `reporting/manuscript_quality.py` and `manuscript_finding_classes.py` report an editorial finding when the visible manuscript omits the registered demo identifier.
- `execution/runners/deterministic_missingness.py` issues distinct fields for event status and timestamps. Analytic completeness includes stays where the timestamp is inapplicable and carries a display label alongside the legacy lookup key.
- `execution/runners/missingness_measurement_figure_executor.py`, `association_publication_figure_renderer.py`, and `reporting/writer_evidence.py` carry those distinctions into figure labels, captions, and the Writer evidence digest.

## Failing-first evidence

- `test_registered_demo_manuscript_source.py` failed before the fix because the source projector and quality audit lacked the registration context parameter. It passes with the fix and exercises STRICT binding of a synthetic scientific count alongside the release statements.
- `test_event_timestamp_audit_labels.py` failed before the fix because `observation_label` was absent and the no-event timestamp row was classified as structural no-source. It passes with the fix and verifies known status, timestamp applicability, and the reader labels.

## Test commands and results

Each row used a separate invocation with its own `tag`, from the worktree root:

```bash
PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" "$HOME/easyicu_dev9/venv311/bin/python" \
  -m pytest -q -p no:cacheprovider --tb=short --disable-warnings \
  --basetemp="$TMPDIR/bt_${tag}" "$file" "${selection[@]}"
```

Paths below are relative to `tests/research_agent/`.

| File | Result |
| --- | --- |
| `reporting/test_registered_demo_manuscript_source.py` | Fail before, pass after |
| `execution/test_event_timestamp_audit_labels.py` | Fail before, pass after |
| `execution/test_deterministic_missingness_runner.py` | Pass |
| `gates/test_measurement_audit_spec.py` | Pass |
| `figures/test_measurement_missingness_figure_executor.py` | Pass |
| `figures/test_missingness_measurement_figure_executor.py` | Pass |
| `figures/test_continuous_measurement_audit_figure.py` | Pass |
| `figures/test_adjusted_association_figure_executor.py` | Pass |
| `reporting/test_manuscript_quality.py` | Pass |
| `reporting/test_manuscript_finding_classes.py` | Pass |
| `reporting/test_manuscript_editorial_draft_delivery.py` | Pass |
| `reporting/test_u32_pdf_language_and_source_name.py` | Pass |
| `reporting/test_a_manuscript_states_the_population_it_analyzed.py` | Existing AST assertion fails on base and on the change. The remaining tests pass with `-k 'not test_the_draft_stage_hands_one_population_to_the_digest_and_the_citation_repair'`. |

`git diff --check` passed. The archived artifacts did not contain a matched aggregate denominator and measurement audit pair. Verification used synthetic fixtures. No patient-level data was read.
