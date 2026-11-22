STATUS: DONE

## Changes and cause

- `tools/replay_manuscript_gates.py` removes the exact English or Chinese host model disclosure at the first Methods heading from the numeric binding input for saved bound manuscripts. The other audits receive the saved text. Live binding precedes disclosure in `src/easyicu/research_agent/reporting/write_phase.py:3168` and `src/easyicu/research_agent/reporting/write_phase.py:3200`. The bilingual wording is pinned against `src/easyicu/research_agent/reporting/manuscript_sections.py:698`.
- The deterministic report step emits `report.md` as a typed report product (`src/easyicu/research_agent/execution/runners/scientific_reporting_executor.py:122`, `src/easyicu/research_agent/execution/runners/scientific_reporting_executor.py:185`). The Writer verifies its registered `evidence/log_step_artifact_<token>__report.md` copy and envelope byte size (`src/easyicu/research_agent/audits/envelope_consumers.py:180`, `src/easyicu/research_agent/audits/envelope_consumers.py:194`). Pipeline finalization separately renders `results_report.md` (`src/easyicu/research_agent/orchestration/finalize.py:768`).
- At base, the registered log rule accepted text and JSON, and the generic evidence allowlist rejected canonical step-log paths before reaching its Markdown basename rule. The step-output mirror did not supply the immutable file. The synthetic conventional report reproduced `replay_primary_result_authority_unavailable` from that omission.
- Replay now admits safe Markdown at the immutable path selected by the current sealed report sidecar, with matching registered step, script and digest, envelope size, and row-marker screening. The Writer verifier still runs. Missing or modified immutable evidence stays blocked.
- `tests/research_agent/reporting/test_replay_model_disclosure_and_reports.py` adds synthetic contracts. Every case failed with the base harness in scratch and passed with the updated harness.

## Scratch mutation proof

Each listed case failed after the corresponding mutation. The identifiers below are synthetic pytest case labels.

| Test case | Removed or altered guard | Failing assertion |
|---|---|---|
| `test_numeric_replay_matches_host_disclosure_wording[en]` | Bypass disclosure removal. Separately change English producer wording. | `codes == set()` |
| `test_numeric_replay_matches_host_disclosure_wording[zh]` | Bypass disclosure removal. Separately change Chinese producer wording. | `codes == set()` |
| `test_numeric_replay_keeps_non_host_disclosures[wording]` | Accept altered English wording. | `candidate_codes == {"untraced_numerics_present"}` |
| `test_numeric_replay_keeps_non_host_disclosures[same-paragraph]` | Omit paragraph-end check. | Same candidate-code assertion. |
| `test_numeric_replay_keeps_non_host_disclosures[later]` | Search beyond the first Methods heading boundary. | Same candidate-code assertion. |
| `test_numeric_replay_keeps_non_host_disclosures[second-heading]` | Search beyond the first Methods heading boundary. | Same candidate-code assertion. |
| `test_numeric_replay_keeps_non_host_disclosures[duplicate]` | Strip further occurrences. | Same candidate-code assertion. |
| `test_numeric_replay_keeps_non_host_disclosures[scaffold]` | Apply disclosure removal to the unbound scaffold. | Same candidate-code assertion. |
| `test_replay_copies_only_immutable_report_bytes_for_writer[conventional]` | Omit sealed report copy. | Immutable report file exists in snapshot. |
| `test_replay_copies_only_immutable_report_bytes_for_writer[alternate]` | Omit sealed report copy. | Immutable report file exists in snapshot. |
| `test_replay_leaves_unproven_markdown_out_of_snapshot[wrong-role]` | Remove sealed report-kind check. | Immutable report file is absent from snapshot. |
| `test_replay_leaves_unproven_markdown_out_of_snapshot[inactive]` | Remove current checkpoint membership check. | Immutable report file is absent from snapshot. |
| `test_replay_does_not_substitute_live_report_for_missing_evidence` | Restore basename-only report copying. | Live report mirror is absent from snapshot. |
| `test_replay_refuses_invalid_sealed_report[digest-replay_registered_aggregate_digest_mismatch]` | Skip registered report digest comparison. | Raises `replay_registered_aggregate_digest_mismatch`. |
| `test_replay_refuses_invalid_sealed_report[size-replay_registered_aggregate_size_mismatch]` | Skip envelope byte-size comparison. | Raises `replay_registered_aggregate_size_mismatch`. |
| `test_replay_refuses_invalid_sealed_report[row-marker-replay_unsafe_archive_file]` | Skip registered Markdown screening. | Raises `replay_unsafe_archive_file`. |

## Verification

Each line below was run separately with
`PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" ~/easyicu_dev9/venv311/bin/python -m pytest "$file" --basetemp="$TMPDIR/bt_c53_$case" -q -rA --tb=no -p no:cacheprovider`.

| File | Case | Result |
|---|---|---|
| `tests/research_agent/reporting/test_replay_model_disclosure_and_reports.py` | `final_confirm` | PASS |
| `tests/research_agent/reporting/test_replay_registered_aggregates.py` | `registered` | PASS |
| `tests/research_agent/reporting/test_replay_legacy_cohort_flow.py` | `legacy` | PASS |
| `tests/research_agent/reporting/test_replay_protected_cohort_proofs.py` | `protected` | PASS |
| `tests/research_agent/reporting/test_replay_archive_authority.py` | `authority` | PASS |
| `tests/research_agent/reporting/test_replay_manuscript_gates.py` | `gates` | PASS |
| `tests/governance/test_static_architecture_policy.py` | `static` | PASS |
| `tests/governance/test_research_agent_module_graph.py` | `graph` | PASS |
| `tests/governance/test_shared_owners_carry_no_benchmark_answers.py` | `owners` | PASS |
| `tests/governance/test_repository_hygiene.py` | `hygiene` | PASS |

- `ruff check --no-cache tools/replay_manuscript_gates.py tests/research_agent/reporting/test_replay_model_disclosure_and_reports.py` and `git diff --check` passed.
- Offline synthetic `tools/replay_manuscript_gates.py --corpus "$corpus" --pilot-root "$scratch" --scratch "$scratch" --output "$out"` passed at base and updated tip, with `--compare "$base"` on the updated run. The exact host disclosure and sealed reports recovered delivery. The similar disclosure stayed blocked. No synthetic deliveries were newly blocked.
- Real archives were outside this unit's authorization. Newly blocked manuscripts, reasons and delivery totals versus base remain unverified. Lead replay before merge should check the numeric replay input and registered Markdown report admission. The full segmented suite remains a batch-level check.
