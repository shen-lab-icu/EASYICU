STATUS: DONE

## Live failure

- The [aggregate diagnostic](artifacts/h1/diagnostics/research_pipeline_failure.json#L67) records `value_error` at `question_requirements.0` and `question_requirement_clauses_invalid` at `question_requirements.4.clauses` in the first rejection. The next validation rejection has only `question_requirements.0` and no reason code. The row-level input was a mapping and the separate clause-list input was a sequence. The last refusal is `question_requirement_quote_not_in_question` at `question_requirements.1.quote`. [Later attempts](artifacts/h1/diagnostics/research_pipeline_failure.json#L119)
- The diagnostic preserves coordinates and input shapes. The validator prose, rejected clauses, and retry prompts are unavailable, so the precise failed invariant within the clause list cannot be established. [Recording flags](artifacts/h1/diagnostics/research_pipeline_failure.json#L48)
- The base family-spec call included the preceding raw response as an assistant turn and the parser's located messages plus the written shape as a feedback turn. The raw turn supplied the offending clause and the shape supplied the verbatim rule. The generic row-level findings and the absence of a worked object left the precise field correction to the model. [Retry construction](src/easyicu/research_agent/providers/structured_retry.py#L1005)

## Changes

- `planning/question_quote.py` and `planning/question_requirements.py` resolve unique question spans and offer source anchors. An anchor binds rewritten input to the user's exact text with recorded offsets. Missing or ambiguous spans remain typed refusals.
- `agents/family_spec_planner.py` adds field-level validator feedback with a valid requirement example and retains independently validated siblings during retries. An unresolved clause breakdown with a grounded parent stays unanswered on the existing C28 review and limitation route. An ungrounded quote stays stopped with the original reason and a typed edit action.
- Copilot handoff for the lead's UI owner. The edit action is already projected for unbound spans. The partial-plan action uses the existing “Adopt default handling and record the limitation” label. The owner can surface the extraction reason and use the C28 partial-answer label for this case.

## Failing-first and mutation proof

- `tests/research_agent/planning/test_question_requirement_extraction_recovery.py` failed against the base and passed with the fix. Each guard below was removed in the private scratch copy and the corresponding test failed.
- Retry recovery. Removing field localization, the worked example, or valid-row retention failed the coverage path, example, or preserved-sibling assertion respectively.
- Anchored paraphrase. Removing source replacement prevented plan generation before the exact quote and offset assertions.
- Repeated and missing quote cases. Removing unique source matching failed the typed refusal assertion for repeats and the unique-span diagnostic assertion for no match.
- Partial review. Removing the extraction-issue judgment failed the required `not_covered` disposition.
- Terminal quote stop. Removing typed stop projection failed the `research_pipeline_progressive_compile_failed` action route assertion.

## Verification

- Ran `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD ~/easyicu_dev9/venv311/bin/python -m pytest -q --tb=short -p no:cacheprovider --basetemp="$TMPDIR/bt_<n>" <file>` one file at a time. The module graph run added `-m ""`.
- Passed the planning `*question_requirement*`, `*family_spec*`, and `*progressive*` groups, the structured-output and retry tests, and the adjacent importer files. Per-file results are in the private scratch report `tmp/c73_test_results`.
- An early prediction risk-set run failed during implementation. Full-file reruns of `test_a_prediction_over_every_input_row_is_made_for_its_risk_set.py` passed on both the final code and the untouched base. The final-code rerun used `-xq`.
- Passed `test_static_architecture_policy.py`, `test_research_agent_module_graph.py`, `test_repository_hygiene.py`, `test_arch_measure.py`, `test_package_dependency_directions.py`, and `test_execution_kernel_identity.py`. The computed execution-kernel membership matched the base.
- `ruff check --no-cache` passed on the touched Python files, and `git diff --check` passed. Verification covers the unit and adjacent files. The full segmented merge-batch suite remains a separate check.

## Offline replay

- Ran `tools/replay_manuscript_gates.py --corpus "$TMPDIR/c73_corpus_manifest.json" --scratch <private-dir> --output <private-json>` at base and current, with `--compare` against base on the final pass. Matched the full calibrated archive set by its recorded hashes.
- No manuscript newly blocked, no blocking reason changed, and deliveries did not decrease. The replay lacked saved protected cohort proofs, which limited delivery verification at both tips.
