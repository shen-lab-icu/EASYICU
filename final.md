STATUS: DONE

## First bad merge and fix

- The first-parent endpoint `a8fcbc9cb3d` already fails, as do b110's `2276a065cab` and the unit base `e91fb89b427`. Extending the throwaway-worktree first-parent bisect to the verified good parent `f093368f5bd` found C65 merge `e4790326fb6` first bad. Logs are in the private unit directory as `bisect-summary.log` and `bisect-<sha>.log`.
- C65 emitted standalone layout codes in preliminary readiness at `manuscript_draft_delivery.py:994` in that merge. All targeted cases already reported a completed analysis and an open-items draft, but the added `reason_codes` broke the exact outcome contract at `tests/research_agent/gates/test_visual_qa_classes_and_gates.py:351`.
- `src/easyicu/research_agent/reporting/manuscript_draft_delivery.py:1068` leaves standalone layout findings in the open items during readiness. `src/easyicu/research_agent/reporting/completion.py:331` adds their typed codes to the delivered outcome after the existing review PDF, bibliography and audit appendix checks. The draft keeps `manuscript_ready=False`. C65's rendering and web projection tests pass.

## Failing first and S2015 mutation proof

- New synthetic `tests/research_agent/reporting/test_layout_qa_completion_reason_codes.py`, `test_layout_qa_reason_codes_follow_verified_draft_delivery`. It failed on the base at line 32 (`bt_1`, `failing-first.log`), then passed with the patch (`bt_3`).
- Scratch mutation `bt_40` removed the typed-receipt condition for preliminary layout reason codes. The same test failed at line 32, the preliminary outcome equality, with an unexpected layout code.
- Scratch mutation `bt_41` removed the layout-code projection from verified host delivery. The same test failed at line 36, the delivered outcome equality, because its layout code was missing. Both mutation logs are private.

## Verification

Commands ran one file at a time with `PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" ~/easyicu_dev9/venv311/bin/python -m pytest -q --tb=short <file> --basetemp="$TMPDIR/bt_<index>"`. The private `tests-*.tsv` files map indexes to full paths and exit codes.

- PASS `bt_2`–`bt_7` in order. `test_visual_qa_classes_and_gates.py`, `test_layout_qa_completion_reason_codes.py`, `test_layout_only_figure_qa_write_phase_delivery.py`, `test_layout_only_figure_qa_delivery_projection.py`, `test_manuscript_figures.py`, `test_manuscript_audit_repair_integrity_receipt.py`.
- PASS `bt_10`–`bt_15` in order. `test_static_architecture_policy.py`, `test_research_agent_module_graph.py` with `-m ""`, `test_repository_hygiene.py`, `test_arch_measure.py`, `test_package_dependency_directions.py`, `test_execution_kernel_identity.py`.
- PASS `bt_20`–`bt_26` in order. `test_editorial_draft_outcome_gates.py`, `test_c31_manuscript_delivery.py`, `test_editorial_critique_delivery.py`, `test_manuscript_editorial_draft_delivery.py`, `test_manuscript_required_section_refill.py`, `test_prediction_manuscript_reporting.py`, `test_recorded_definition_host_repair.py`.
- PASS `bt_27`–`bt_33` in order. `test_registered_writer_fallback_delivery.py`, `test_replay_offline_repair_diagnostics.py`, `test_required_section_open_items.py`, `test_u31_manuscript_host_convergence.py`, `test_u40_host_convergence_and_claim_feedback.py`, `test_writer_authority_stop_after_refill.py`, `test_writer_failure_recovery.py`.
- `ruff check --no-cache` passed on the changed Python files. `git diff --check` passed. Full segmented verification is pending with the merge batch.

## Offline archived replay

- `tools/calibrate_manuscript_replay.py --corpus <private>/artifacts/corpus/corpus.json --proof-root <private>/../tmp_c50cal/proofs --scratch <private>/replay --output <private>/replay/<phase>.json --diagnostics <private>/replay/<phase>-diagnostics.json --explain` passed before and after the patch. The patched replay included `--compare <private>/replay/before.json`. The tool invokes `tools/replay_manuscript_gates.py`. A direct `--explain --compare` replay confirmed the patched results.

| Replay metric | Base | Patched |
|---|---:|---:|
| Passed | 0 | 0 |
| Delivered watermarked draft | 0 | 0 |
| Blocked | 17 | 17 |
| Legacy evidence incompatible | 0 | 0 |
| LLM call required offline | 0 | 0 |

- Coverage was 17 resolvable runs from 83 corpus entries, with 17 offline decisions. The corpus selector includes attributed paths and runs marked passed or expected to deliver a draft. The remaining entries and replay-limited outcomes provide no offline delivery verdict. LLM calls required offline are replay limits.
- There were 0 newly blocked and 0 newly delivered runs. Every resolved run kept its outcome and blocking reasons, including every watermarked draft.
- There were 0 records with increased counts for `MANUSCRIPT_REGISTERED_LABEL_LEAK`, `MANUSCRIPT_PRIMARY_RESULT_COVERAGE_INCOMPLETE`, `MANUSCRIPT_UNVERIFIED_EVIDENCE` or `MANUSCRIPT_METHOD_RECORD_CONTRADICTION`. Exact per-record counts and outcomes are in the private `replay/per-record-gate-counts.json`, in replay order without archive identifiers.
