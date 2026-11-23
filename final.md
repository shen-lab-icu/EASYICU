STATUS: DONE

## Changes

- The signed spline runner now registers the executed landmark hour and observation clock. Methods, cohort-flow captions and annotations, and the sensitivity table use that registration.
- The cohort ledger now records early deaths, short observation, and their intersection. Results binds one sentence to those counts and their shared source denominator, applying the existing small-cell suppression rule.
- Cohort count claims carry source, eligible, analysed, or events roles. The binding pass repairs the source label in Writer prose, and the Abstract and Results state the verified model denominator separately.
- The reader projects legacy captions and table headers through their registered producer. Missing registrations and omitted landmark reporting generate editorial items. Archived figure artwork needs regeneration to update its embedded labels. Legacy receipts without an overlap count require re-execution to report it.
- `authority/` changes are `landmark_manuscript_methods.py`, `manuscript_method_facts.py`, and `numeric_claim_identity.py`.
- `contracts/landmark_spline_validation.py` and the `cohort_flow_figure_executor.py` and `landmark_spline_executor.py` runners now carry the executed rule.
- `reporting/` changes are `cohort_and_diagnostic_facts.py`, `descriptive_report_facts.py`, `manuscript_audit_repair.py`, `manuscript_figures.py`, `manuscript_finding_classes.py`, `manuscript_post.py`, `manuscript_quality.py`, `manuscript_tables.py`, and `write_phase.py`. `webserver/agent_pipeline_runs.py` projects legacy sensitivity headers.
- No sealed paths changed. The kernel path set remains at 578. Both edited runners are kernel members. Neither protected manuscript function grew.

## Tests and mutation proof

`PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD ~/easyicu_dev9/venv311/bin/python -m pytest <file> -q --basetemp=$TMPDIR/bt_<n>` ran one file per command. The new file is `tests/research_agent/reporting/test_c109_landmark_population_reporting.py`. Every case failed on the base scratch copy and passed on the final code. Private logs are `$TMPDIR/c109-first-final.log` and `$TMPDIR/c109-after-final.log`.

| New test | Guard removed in scratch | Failing assertion | Result |
| --- | --- | --- | --- |
| Shared landmark surfaces | Registered caption clock, executed Methods rule, and sensitivity label projection, in separate mutations | Each surface reports the registered hour and hospital clock | FAIL for each |
| Runner receipt and ledger | Intersection of early death and short observation masks | Registered overlap matches the executed masks | FAIL |
| Missing figure registration | Typed editorial finding | The figure produces an editorial item | FAIL |
| Legacy sensitivity header | Legacy context clock lookup | The preview header names the registered observation clock and hour | FAIL |
| Exclusion count sentence | Registered exclusion fact placement | The bound denominator sentence exists | FAIL |
| Small exclusion cells | Existing small-cell projection | The overlap count is suppressed and absent from bindings | FAIL |
| Writer source label | Source-role repair in the strict binding owner | Writer prose says source cohort | FAIL |
| Table One source label | Shared-input Table One role registration | Writer and host prose say source cohort | FAIL |
| Model denominator | Abstract placement and omission diagnostics, in separate mutations | Both sections require the denominator and omission stays editorial | FAIL for each |

Adjacent direct-import files ran individually. Per-file outcomes and basetemps are in `$TMPDIR/c109-adjacent-final.tsv`. The association reporting, cohort-flow figure, manuscript quality, and web result projection checks passed. The descriptive question coverage file passed on rerun after its regression was fixed. The repository's default pytest markers deselected slow-only integration files.

- `test_a_manuscript_states_the_population_it_analyzed.py::test_every_writer_section_states_the_analyzed_population` has the same Writer wording failure on the base scratch copy.
- `test_candidate_outcome_literature.py::test_unresolved_care_unit_origin_blocks_icu_materialization_only` remains a listed baseline failure in `KNOWN_FAILURES.md`.

## Offline replay

`tools/replay_manuscript_gates.py --corpus <attributed-corpus> --scratch <private-dir> --output <result>` ran on all 83 records at the base and final product tip. `tools/replay_gate_code_diff.py` compared code sets by record. No replay limits occurred. Deliveries were unchanged.

| Gate code | Class | Change | Records |
| --- | --- | --- | --- |
| None | None | No additions or removals | None |

No manuscript was newly blocked. The touched checks cover landmark registration, population reporting, and Writer cohort-count role repair.

Full segmented-suite verification remains with the merge batch.
