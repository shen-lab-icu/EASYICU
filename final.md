STATUS: DONE

Changes:
- `src/easyicu/research_agent/planning/question_requirements.py`: identify the signed landmark cutoff mismatch, record its typed clause-level reason, timing, and design alternatives, and carry it into reviewed omissions.
- `src/easyicu/webserver/pi_copilot/question_requirement_notes.py`: project the gap and executable alternatives into the existing forward decision as revision-prefill options; retain the partial-answer decision.
- `src/easyicu/research_agent/reporting/plan_review_limitations.py` and `write_phase.py`: bind the unmet clause, explanation, and alternatives into the partial-answer statement and guard the Abstract against conflicting claims.
- `tests/research_agent/planning/test_s732c28_design_partial_answer.py`: synthetic coverage, confirmation, strict evidence, Abstract, and satisfiable-clause checks.

Failing first: each new test was run individually against the original source with the command pattern below, and each failed before the change. The complete file passes after the change.

Tests (all pytest commands used `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD` and `~/easyicu_dev9/venv311/bin/python -m pytest -q`):
- `tests/research_agent/planning/test_s732c28_design_partial_answer.py -k <selector> --basetemp=$TMPDIR/bt_c28_original_<selector> --tb=no`: expected failures before change.
- `tests/research_agent/planning/test_s732c28_design_partial_answer.py --basetemp=$TMPDIR/bt_c28_label --tb=no`: PASS.
- `tests/research_agent/planning/test_s732c25_survival_design_requirements.py --basetemp=$TMPDIR/bt_c28_paraphrase_c25 --tb=no`: PASS.
- `tests/research_agent/planning/test_s732c10_requested_outcome_scope.py --basetemp=$TMPDIR/bt_c28_release_c10 --tb=no`: PASS.
- `tests/research_agent/reporting/test_a_limitation_the_plan_review_left_is_stated.py --basetemp=$TMPDIR/bt_c28_lim --tb=no`: FAIL; the same test cases fail on the original revision. They are `test_a_finding_without_a_sentence_stops_the_manuscript` and `test_the_sentences_and_the_review_name_the_same_codes`.
- `python3 tools/research_agent_module_graph.py --diff tools/arch_baselines/research_agent_module_graph.json`: PASS, unchanged acyclic baseline.
- `git diff --check`: PASS.

Integration notes: `requirements[].design_gap` and `design_gaps` carry the typed reason, clause, signed timing, explanation, and `alternatives` (`design`, `label`, `executable`, `qualification`). Executable choices also appear as `decision_context.options` with `kind=prefill`, `design`, localized labels and drafts; they use the existing revision path and require their own reviewed authority and suitable data. The sequential-trial alternative is suggested only. No JavaScript was changed.

Limitation: the Abstract audit catches specified positive exclusion formulations and supplies the writer with the approved scope; it is a textual guard and cannot prove the meaning of every possible paraphrase.
