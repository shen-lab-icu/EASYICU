STATUS: STOP Writer pipeline verification stalled on filesystem I/O

## Changes and failing-first evidence

- Updated `tests/research_agent/planning/test_reporting_prompt_budget.py::test_writer_repair_reserves_feedback_without_shortening_original_inputs` for C92's reserved repair budget. No product code changed.
- The old test failed on C92 because it requested a base payload over the reserved input limit. The revised test failed on pre-C92 product at the oversized-input `pytest.raises` assertion, then passed on C92.
- The revised test checks unchanged digest and UTF-8 feedback, total payload, an oversized input with no provider call, and over-limit feedback with no provider call.

## Mutation proof

| Scratch mutation | Failing assertion | Result |
|---|---|---|
| Removed repair reserve from the input limit | Oversized-input `pytest.raises(ReportingPromptBudgetError)` | Failed as required: no error raised |
| Bypassed `_call_section` preflight stop | Oversized-input `pytest.raises(ReportingPromptBudgetError)` | Failed as required: no error raised |

## Offline corpus

Ran `tools/calibrate_manuscript_replay.py --corpus artifacts/corpus/corpus.json --proof-root "$PROOFS" --scratch "$TMPDIR/c92_replay" --explain --output FILE --diagnostics FILE` on base and the change, with `--compare` on the latter. It invokes `tools/replay_manuscript_gates.py`. The eligibility and attribution selector covers about 20 records out of about 80. Replay evaluates saved prose. The prompt-size reconstruction had about 40 measurable runs out of about 80 corpus entries. Some other entries did not resolve or lacked Writer inputs. The estimates use each tip's builders and saved aggregate inputs. First requests are reconstructed independently of generated prose or archived repair feedback.

| Measure | Base | C92 |
|---|---:|---:|
| Saved gate replay blocked, rounded | 20 | 20 |
| Newly blocked or newly delivered, including drafts | — | None |
| Abstract ≥90% of ceiling | Suppressed | None |
| Abstract ≥80% of ceiling, including the row above | 30 | Suppressed |
| Abstract <80% of ceiling | 10 | 40 |
| Max reconstructed Abstract bytes | 63,220 | 53,420 |
| Max reconstructed section bytes | 63,220 | 55,890 |
| Reconstructed compact retry or fallback | None | None |

There was no per-record change in either gate reasons or delivery. Per-record counts remained equal for `MANUSCRIPT_REGISTERED_LABEL_LEAK`, `MANUSCRIPT_PRIMARY_RESULT_COVERAGE_INCOMPLETE`, `MANUSCRIPT_UNVERIFIED_EVIDENCE`, and `MANUSCRIPT_METHOD_RECORD_CONTRADICTION`.

## Verification

- Each file was run separately using `PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" ~/easyicu_dev9/venv311/bin/python -m pytest FILE -q --basetemp="$TMPDIR/bt_NAME"`. All passed except the incomplete pipeline invocation:
  - `tests/research_agent/planning/test_reporting_prompt_budget.py`
  - `tests/research_agent/reporting/test_writer_section_size_receipts.py`
  - `tests/research_agent/reporting/test_writer_prompt_budget_recovery.py`
  - `tests/research_agent/reporting/test_manuscript_truncation_and_baseline_host_fill.py`
  - `tests/research_agent/integration/test_pipeline.py` with `-m "" -k writer` (incomplete; interrupted while waiting on filesystem I/O; bounded retry timed out)
  - `tests/research_agent/integration/test_pipeline_report_legacy_finding_scope.py`
  - `tests/research_agent/integration/test_writer_resume_scaffold.py`
  - `tests/research_agent/core/test_package_dependency_directions.py`
  - `tests/governance/test_static_architecture_policy.py`
- `~/easyicu_dev9/venv311/bin/ruff check tests/research_agent/planning/test_reporting_prompt_budget.py` and `git diff --check` passed.
- Failing-first and mutation runs used the same pytest command with the copied test and scratch product on `PYTHONPATH`, selecting the edited test with `-k`.
- No gate or product module was changed; C92's replay above is preserved, not rerun.
- `tests/research_agent/authority/test_functional_form_effect_products.py` has the same failing tests on base and C92. Its runtime fixture fails exact context-variable display binding before reaching the Writer.
- Full segmented suite remains batch-level verification.
