STATUS: DONE

### Comment review

Counts are independently rounded or suppressed under S273.
- (a) Real dataset or run counts — suppressed. Rounded the historical outcome tally and removed run row tallies.
- (b) Synthetic fixtures or examples — suppressed. Described their purpose without exact values.
- (c) Dates, identifiers, or configured values — approximately 10. Kept in `orchestration/profiles.py`, `scores/sicdb_native_aki.py`, `io/scoped_support_events.py`, and `test_bench_submission_profile.py`.

Comment or docstring edits:
- `src/easyicu/concept/callback_apply.py`, `src/easyicu/research_agent/contracts/effect_scale.py`, `src/easyicu/research_agent/schema.py`
- `src/easyicu/webserver/static/js/screens-guided-pi-error-text.js`
- `tests/core/test_aumc_vgcs_batch_invariance.py`, `tests/core/test_concept_outcome_fail_closed.py`, `tests/research_agent/reporting/test_writer_digest_v2.py`

`tools/check_unrounded_count_comments.py` now recognizes count series, labelled tallies, count qualifiers, and long decimal counts in strict mode. Grouped counts and sample-size labels override year-like shape. Bare year-shaped values require a tally cue. Date, code, duration, version, and URL examples have negative coverage.

### Failing first and mutation proof

Every case in new `tests/governance/test_strict_count_comment_context.py` failed span equality with the base checker in scratch and passed with the final checker. Scratch mutations failed the following assertions.

| Guard removed or reverted | Failing cases and assertions |
| --- | --- |
| Recognition of year-sized counts and sample sizes | `year-sized-count`, `year-sized-sample`, `bare-year-sized-tally` — span equality |
| Strict qualifier recognition | `year-sized-count` — span equality |
| Matching backtick fence widths | `double-backtick-boundary` — span equality |
| Strict series recognition | `count-series` — span equality |
| Hexadecimal letter requirement | `long-decimal-count` — span equality |
| Labelled count recognition | `labelled-count`, `bare-year-sized-tally` — span equality |
| Bare-year context, ISO date exclusion, each separately | `bare-year-sized-tally` — negative match |
| Compact date exclusion | `long-decimal-count` — negative match |

### Verification

Each pytest path below ran separately with `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD ~/easyicu_dev9/venv311/bin/python -m pytest -q -p no:cacheprovider --tb=short --color=no --basetemp="$TMPDIR/bt_<label>" <file>` and plugin autoload disabled.

- PASS `tests/governance/test_strict_count_comment_context.py`
- PASS `tests/governance/test_no_unrounded_count_comments.py`, `tests/governance/test_comment_identifier_provenance.py`, `tests/governance/test_comment_count_context.py`
- PASS `tests/governance/test_static_architecture_policy.py`, `tests/governance/test_repository_hygiene.py`, `tests/governance/test_arch_measure.py`
- PASS `tests/research_agent/authority/test_execution_kernel_identity.py`
- PASS `tests/core/test_aumc_vgcs_batch_invariance.py`, `tests/core/test_concept_outcome_fail_closed.py`, `tests/research_agent/reporting/test_writer_digest_v2.py`
- PASS `tests/research_agent/core/test_bench_submission_profile.py` with skips
- PASS `tools/check_unrounded_count_comments.py --strict` and `--broad` with no blocking matches.
- PASS `ruff check --no-cache` and `python -m compileall -q` on scoped Python files and the checker and test. PASS `node --check` on the edited JS and `git diff --check`.
- Scoped Python `ast.dump` matched the base after docstring stripping. The JS diff contained comment lines only. No test assertion or fixture edits in the scoped files.

The offline `tools/replay_manuscript_gates.py --corpus "$CORPUS" --scratch "$SCRATCH" --output "$RESULT" --compare "$BASE_RESULT"` covered approximately 20 archived manuscripts. No newly blocked manuscripts, reason changes, or delivery losses against the base.

Full segmented suite validation remains at the merge-batch level.
