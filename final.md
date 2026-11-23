STATUS: DONE

Changed: tools/check_unrounded_count_comments.py; tools/unrounded_count_comments_allowlist.json; tests/governance/test_count_comment_pins.py; docs/release_checklist.md; final.md.
Per-file SHA-256 pins are mode-specific, multiplicity-aware, regenerated from the base tree; only baselines/ retains a third-party tree exemption.
Failing-first: every new parametrized case failed against the original checker; the synthetic pinned-pass cases failed on missing pinned reporting.
Mutation proof, each in both modes, in private scratch copies:
- test_new_comment_in_sealed_file_blocks: whole-file exemption reinstated; exit-status assertion failed.
- test_pinned_comment_passes: pinned accounting removed; pinned-output assertion failed.
- test_stale_pin_is_reported_without_blocking: stale collection removed; stale-output assertion failed.
- test_duplicate_comment_cannot_reuse_pin: pin consumption removed; exit-status assertion failed.
Test commands: for each named file below, run `PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" ~/easyicu_dev9/venv311/bin/python -m pytest "tests/governance/$name" -q --tb=no --basetemp="$TMPDIR/bt_final_${name%.py}"` separately.
PASS (new test rerun with `--basetemp="$TMPDIR/bt_final_output"` after output-only edit): test_count_comment_pins.py, test_no_unrounded_count_comments.py, test_strict_count_comment_context.py, test_comment_identifier_provenance.py, test_comment_count_context.py, test_repository_hygiene.py, test_static_architecture_policy.py.
PASS: `python tools/check_unrounded_count_comments.py --strict` and `--broad`, on the working tree and with `--ref HEAD` for the base before committing.
PASS: `ruff check tools/check_unrounded_count_comments.py tests/governance/test_count_comment_pins.py`. Repository-wide `ruff check .` fails only in unchanged tracked files: scripts/complete_mined_ideas_demo.py, scripts/launch_easyicu.py, scripts/obesity_paradox_crossdb.py, scripts/r4_crossdb_sofa2_extract.py, scripts/r4_fig4_nature.py, tools/formal/memgate.py.
Full test suite not run: unit rules permit only the named files; full segmented suite remains a merge-batch requirement.
Corpus replay: `python tools/replay_manuscript_gates.py --corpus "$PRIVATE/corpus.json" --scratch "$PRIVATE/replay_scratch" --output "$PRIVATE/corpus_base.json"`, then the same with current output and `--compare "$PRIVATE/corpus_base.json"`; both PASS. Manuscript gate modules are unchanged from the base tip. Newly blocked: suppressed; which: none, so no blocking reason. Deliveries did not decrease; corpus membership matched.
Pinned counts: strict and broad are each suppressed for every file listed below (small-count privacy rule).
- `benchmarks/figure2_canonical9/evaluator/__init__.py`; `benchmarks/figure2_canonical9/evaluator/acceptance.py`; `benchmarks/figure2_canonical9/evaluator/input_binding_v2.py`
- `benchmarks/figure2_canonical9/evaluator/input_freeze_v1.py`; `benchmarks/figure2_canonical9/evaluator/paper_rubric_v2.py`; `benchmarks/figure2_canonical9/evaluator/paper_rubric_v3.py`
- `benchmarks/figure2_canonical9/evaluator/rubric_v1.py`; `benchmarks/figure2_canonical9/evaluator/safety_issuer.py`; `benchmarks/figure2_canonical9/evaluator/safety_protocol_v1.py`
- `benchmarks/figure2_canonical9/evaluator/safety_runner.py`; `benchmarks/figure2_canonical9/evaluator/scoring.py`; `benchmarks/figure2_canonical9/evaluator/scoring_inputs.py`
- `benchmarks/figure2_canonical9/evaluator/suite.py`; `benchmarks/figure2_canonical9/evaluator/validity.py`; `benchmarks/figure2_canonical9/figure2_paper_rubric_v2.json`
- `benchmarks/figure2_canonical9/figure2_paper_rubric_v3.json`; `benchmarks/figure2_canonical9/figure2_paper_rubric_v4.json`; `benchmarks/figure2_canonical9/figure2_rubric_v1.json`
- `benchmarks/figure2_canonical9/successor_v4/DERIVATION.json`; `benchmarks/figure2_canonical9/successor_v4/README.md`; `benchmarks/figure2_canonical9/successor_v4/__init__.py`
- `benchmarks/figure2_canonical9/successor_v4/paper_rubric_v4.py`; `benchmarks/figure2_canonical9/successor_v4/safety_issuer.py`; `benchmarks/figure2_canonical9/successor_v4/scoring.py`
- `benchmarks/figure2_canonical9/successor_v4/scoring_inputs.py`; `src/easyicu/data/concept-dict.json`; `src/easyicu/research_agent/authority/evidence_snapshot.py`
- `src/easyicu/research_agent/authority/evidence_store.py`; `src/easyicu/research_agent/authority/run_input.py`; `src/easyicu/research_agent/authority/run_lock.py`
- `src/easyicu/research_agent/authority/runtime_artifacts.py`; `src/easyicu/research_agent/evaluation_scorecard.py`; `src/easyicu/research_agent/icu_agent_bench.py`
- `src/easyicu/research_agent/icu_rules.py`; `src/easyicu/research_agent/plan_utils.py`; `src/easyicu/research_agent/schema.py`
- `src/easyicu/research_agent/validity_signals.py`; `src/easyicu/research_agent/viability.py`; `src/easyicu/webserver/static/js/screens-guided-pi-confirmation.js`
- `src/easyicu/webserver/static/js/screens-guided-pi.js`
`baselines/`: whole-tree exemption; no per-file pins.
