STATUS: DONE

### Changes

- `src/easyicu/research_agent/reporting/readiness.py:2339` checks whether the audit-repair receipt matches the current bound manuscript. The scientific axes previously made `RunCompletionDecision.manuscript_ready` true and skipped draft projection. `src/easyicu/research_agent/reporting/completion.py:644` now includes the receipt verdict in readiness and publication eligibility.
- `src/easyicu/research_agent/reporting/manuscript_draft_delivery.py:1110` projects the owner's reason codes. `src/easyicu/research_agent/reporting/completion.py:137` resolves stops before draft delivery and preserves the verified pass path. A standalone layout draft still gets its layout reason codes after render verification.
- `src/easyicu/research_agent/reporting/completion.py:229` checks the withheld body when the canonical digest differs. A withheld match adds `provenance_describes_withheld_draft` and preserves the strict stop. The archived examples with matching withheld digests also passed this diagnostic check.
- The new synthetic coverage is in `tests/research_agent/reporting/test_manuscript_outcome_ownership.py`.

### Failing-first and mutation evidence

Both new tests failed on the base reporting modules and passed on the patched modules. The base failed at `test_manuscript_outcome_ownership.py:100` (draft status) and `test_manuscript_outcome_ownership.py:138` (false binding failure). The pass and genuine-mismatch controls ran before those failures.

| Scenario | Removed behavior in a scratch copy | Failing assertion in the new test file |
| --- | --- | --- |
| Delivered draft | Receipt override of `manuscript_ready` | Line 100, gate status equals receipt status |
| Clean pass | Verified-pass branch | Line 95, gate status is `passed` |
| Withheld provenance | Withheld-digest match branch | Line 138, binding failure is absent |
| Unrelated provenance | Unmatched-digest diagnostic | Line 136, binding failure reports the mismatch |
| Editorial reasons with layout findings | Receipt-only codes, then the standalone layout fallback condition in a separate mutation | Line 112 in both runs, gate codes equal receipt codes |
| Draft with missing evidence | Draft exclusion from the pass branch | Line 115, verdict is `not_passed` |
| Integrity stop plus draft and Writer stop | Integrity-stop branch | Line 153, verdict is `not_passed` |

### Gate consumers

- `src/easyicu/webserver/agent_pipeline_runs.py:4665` projects the typed verdict and exposes the failed manuscript-readiness check for an editorial draft.
- `src/easyicu/webserver/agent_runs.py:1589` exports the typed verdict that `src/easyicu/webserver/run_record.py:91` preserves for a verified draft. The synthetic wrapper test checks this readback.
- `src/easyicu/webserver/pi_copilot/projections.py:788` carries the outcome and readiness check. `src/easyicu/webserver/pi_copilot/workflow.py:1413` sends the draft to review, and `src/easyicu/webserver/pi_copilot/workflow.py:1436` counts only completed stages.
- `tools/replay_manuscript_gates.py:228` keeps draft and pass separate and includes both in delivered totals.

### Offline corpus replay

All 83 manifest entries were represented once in both replays. The tool defaults to selected outcomes, so the private input used explicit `run_path` entries and the tool's normal attribution fallback. Unresolved entries remained explicit missing archives.

`python tools/replay_manuscript_gates.py --corpus "$WORK/c98_corpus_all.json" --scratch "$TMPDIR/c98_full_<base|current>_replay" --output "$WORK/c98_full_<base|current>.json" --explain` ran with the specified venv and offline tool guard. `$WORK` was the parent of `$TMPDIR`. `compare_replays` compared the saved outputs.

Base → patched totals were `blocked` 83 → 83, `draft_with_open_items` 0 → 0, `legacy_evidence_incompatible` 0 → 0, `passed` 0 → 0, `replay_llm_call_required` 0 → 0.

Newly blocked: 0. Delivery counts and tracked reason counts were identical. No passed-to-draft transitions. Both replays returned only blocked outcomes. Missing archive inputs and protected proof bundles limited coverage, so the replay could not verify a successful archived delivery.

### Test commands and scope

`~/easyicu_dev9/venv311/bin/python "$WORK/c98_pytest.py" "$RESULT" "$SHADOW" "$TEST_FILE" --basetemp="$TMPDIR/bt_<n>" --tb=no` ran one file per invocation with `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD`. The scratch runner disables socket network access and invokes `pytest.main` with `-p no:cacheprovider --disable-warnings -qq`. `$SHADOW` selects base or mutation copies and `-` selects the working tree.

Adjacent files passed in the directories listed below.

- `tests/research_agent/reporting/`
  - `test_a_claim_reads_by_the_names_of_its_variables.py`, `test_a_concise_result_reports_every_executed_fact.py`, `test_a_recorded_fact_carries_its_claim_only_for_the_bytes_it_names.py`, `test_a_writer_transport_failure_names_its_stop.py`, `test_c31_manuscript_delivery.py`, `test_c80_writer_budget_fallback.py`, `test_editorial_critique_delivery.py`
  - `test_host_manuscript_numeric_authority.py`, `test_layout_only_figure_qa_write_phase_delivery.py`, `test_layout_qa_completion_reason_codes.py`, `test_manuscript_editorial_draft_delivery.py`, `test_manuscript_figures.py`, `test_manuscript_method_facts.py`, `test_manuscript_quality.py`
  - `test_manuscript_required_section_refill.py`, `test_manuscript_state.py`, `test_prediction_manuscript_reporting.py`, `test_recorded_definition_host_repair.py`, `test_registered_writer_fallback_delivery.py`, `test_replay_manuscript_gates.py`, `test_replay_offline_repair_diagnostics.py`
  - `test_reporting_package_boundary.py`, `test_required_section_open_items.py`, `test_u31_manuscript_host_convergence.py`, `test_u40_host_convergence_and_claim_feedback.py`, `test_writer_authority_stop_after_refill.py`, `test_writer_failure_recovery.py`
- `tests/webserver/` includes `test_article_preview_delivery_strict_stop.py`, `test_layout_only_figure_qa_delivery_projection.py`.

Kernel identity verified at 578 members. Seals, `_bind_and_review_manuscript`, `_draft_manuscript`, C93 convergence and placeholder logic, and the C96 detector were outside the diff. The segmented merge-batch suite was outside the authorized unit runs.
