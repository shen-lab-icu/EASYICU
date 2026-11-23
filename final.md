STATUS: STOP same-tip replay calibration and pre-existing unlisted test failures

## Cause and changes
- Base `reporting/manuscript_labels.py:475` matched the inline footnote marker before the full definition, so label substitution could rewrite the field. The binder also saw digits in host labels as candidate definition occurrences. `manuscript_labels.py:26` marks labels as rendered, `manuscript_labels.py:500` protects full definitions, and `manuscript_post.py:2345` skips the marked spans.
- Base `authority/manuscript_method_facts.py:234` used a humanized column key and put both availability counts under one typed definition. `authority/manuscript_method_facts.py:210` now exposes the verified row coordinates. `reporting/manuscript_method_facts.py:202` resolves the label, omits unresolved clauses, and registers the two Table 1 cells with the owning evidence before placement.
- Base `reporting/manuscript_provenance.py:717` raised a text-only exception. `manuscript_provenance.py:722`, `write_phase.py:772`, `manuscript_audit_repair.py:2835`, and `manuscript_state.py:269` carry the claim ID, field, authority, section, sentence index, and bounded excerpt to the integrity receipt.
- `cohort_and_diagnostic_facts.py`, `descriptive_report_facts.py` and `write_phase.py` carry the rendered spans through filtering and binding. Reader prose has the original label spelling. Legacy availability recognition remains for historical replay. No architecture baseline changed.

## Failing-first and mutation proof
Every test in `tests/research_agent/reporting/test_host_manuscript_numeric_authority.py` failed at its assertion on the base and passed after the changes. Each mutant failed in an isolated scratch copy.

| Test | Removed guard and failing assertion |
|---|---|
| `test_host_projected_label_digits_are_opaque_to_numeric_binding` | Removed the binder's label spans. The expected uninterrupted reader label instead contained a numeric footnote. |
| `test_reader_label_projection_preserves_bound_source_coordinates` | Restored inline-marker precedence. The projected definition changed the cited field. |
| `test_baseline_availability_registers_both_claims_before_binding` | Constructed claims without ledger registration. The two expected Table 1 fields were absent from the ledger. |
| `test_baseline_availability_omits_unresolved_label` | Replaced label omission with a raw-column fallback. The concealed column appeared in the Methods text. |
| `test_unresolved_numeric_claim_localizes_the_integrity_receipt` | Dropped the provenance detail at the write-phase handoff. The receipt fell back to the document and omitted the sentence index. |

## Offline replay
| Archived case | Saved definition line | Host-only result |
|---|---:|---|
| de1rc3i | 165 | Registered label rendered without numeric markers. |
| e2g6rc3i | 188 | Registered label rendered without numeric markers. |
| e2g6rc3h | 192 | Both availability fields resolved to the original verified Table 1. |
| e2g56rc3h | 205 | Both availability fields resolved to the original verified Table 1. |

- Copied the 83-record manifest to `artifacts/corpus/corpus.json`. Ran `tools/calibrate_manuscript_replay.py --explain` before and after, with `--compare` after. It stopped at producing-tip calibration. The scratch wrapper excludes parquet and cohort CSVs.
- Direct `tools/replay_manuscript_gates.py --explain` before and with `--compare` after selected about 20 records and resolved manuscript input for about 10 in each run. Zero new blocks, new deliveries or drafts, and zero lost deliveries. The base and current replay selections contained only blocked records.
- Per-record outcomes and counts for `MANUSCRIPT_REGISTERED_LABEL_LEAK`, `MANUSCRIPT_PRIMARY_RESULT_COVERAGE_INCOMPLETE`, `MANUSCRIPT_UNVERIFIED_EVIDENCE`, and `MANUSCRIPT_METHOD_RECORD_CONTRADICTION` are in private `$TMPDIR/c78-corpus-per-record.json`. No per-record counts increased. Full replay of the target archives stopped on missing proofs and other delivery checks. Their table records clause-level verification.

## Checks
- Ran `~/easyicu_dev9/venv311/bin/python -m pytest <file> -q -p no:cacheprovider --tb=short --basetemp="$TMPDIR/bt_c78_…"` separately for each owner and adjacent file. Used `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD`. Final per-file results and log locations are in `$TMPDIR/c78-per-file-test-results.tsv`.
- Passed `test_static_architecture_policy.py`, `test_research_agent_module_graph.py -m ""`, `test_repository_hygiene.py`, `test_arch_measure.py`, `test_package_dependency_directions.py`, and `test_execution_kernel_identity.py`. Ruff `check --no-cache` passed on all changed Python files.
- `test_functional_form_effect_products.py` has the same failing/error set on the base and this unit. The failures include an exact-context-variable fixture error and are absent from `KNOWN_FAILURES.md`. The complete segmented suite was outside this unit's authorized test scope.
