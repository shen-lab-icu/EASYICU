STATUS: DONE

## Changes

- `reporting/manuscript_tables.py:568`, `reporting/write_phase.py:4575`, and
  `reporting/registered_report_inputs.py:138` validate positive-only exposure labels against
  their registered definition. An unresolved mapping blocks manuscript delivery.
- `authority/manuscript_method_facts.py:141` validates the registered landmark ledger.
  Methods carries its eligibility rule and the executed binary endpoint counting rule
  where applicable. The same owner projects event coding and the recorded non-missing
  covariate denominators from the grouped baseline table.
- `reporting/cohort_and_diagnostic_facts.py:356` and
  `reporting/descriptive_report_facts.py:1118` carry the verified eligibility counts into
  Abstract and Results and remove contradictory all-input statements.
  `reporting/manuscript_sections.py:980` and `reporting/population_selection.py:337`
  keep the writer's upstream export description separate from landmark eligibility.
- `reporting/cohort_and_diagnostic_facts.py:506` labels the primary categorical model
  and covariate-complete-case sensitivity denominators. `authority/scientific_claims.py:166`
  labels frequencies computed on the primary model sample while retaining the sealed claim.
- `authority/manuscript_claim_policy.py:111` requires scientific claim authority for
  numeric effect estimates in prose, including category and spline estimates.

Paths above are relative to `src/easyicu/research_agent/`.

## Verification

The new file `tests/research_agent/reporting/test_delivered_manuscript_population_and_claims.py`
uses synthetic fixtures. Every case failed on the base source and passed with the patch.
The cohort test also passed STRICT numeric binding. No existing test assertions were edited.

```bash
export PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD"
export PYTHONDONTWRITEBYTECODE=1
c9_test=tests/research_agent/reporting/test_delivered_manuscript_population_and_claims.py
~/easyicu_dev9/venv311/bin/python -m pytest "$c9_test" --basetemp="$TMPDIR/bt_12" -p no:cacheprovider -q --tb=no
~/easyicu_dev9/venv311/bin/python -m pytest "$c9_test" --basetemp="$TMPDIR/bt_13" -p no:cacheprovider -q --tb=no
```

## Limits

- The flag owner records event-absence coding at
  `src/easyicu/research_agent/research_context/observation_semantics.py:114`.
  Individual raw-input decisions occur upstream, for example at
  `src/easyicu/scores/sepsis.py:484` and `src/easyicu/scores/sepsis.py:566`.
  The Methods reports the registered output coding and identifies the unregistered
  raw-input policy. Publishing the upstream policy would require an execution receipt.
- The review copies supplied manuscript and manifest evidence for tracing. Verification
  used the permitted synthetic test file, without archived patient data or replay.
