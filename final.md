STATUS: DONE

## Part A — registered cohort columns in the Writer

- Product commit `b0183672b92`. [registered_plan_sources.py](src/easyicu/research_agent/reporting/registered_plan_sources.py#L58) uses the verified research context to restore the sealed cohort roster while validating a raw registered plan. Approved plans use their own sealed roster. An unknown concept still raises `ValidationError`.
- The first-parent bisection found C41, `87af0bef179` (HaibooZhu), after passing parent `9427bfb097e`. Its source commit `ab1b554f900` introduced the raw validation at `manuscript_method_facts.py:357` in C41. The round base `e91fb89b427` also fails. The bisect skipped an unrelated `NameError` at `ab768fbb18c`. C88 moved the raw branch into the shared plan reader.
- New test in [test_registered_plan_cohort_scope.py](tests/research_agent/reporting/test_registered_plan_cohort_scope.py#L61) rejects a newer plan with an unregistered concept and accepts the earlier plan using the sealed column.

| Test | Base | Candidate | Scratch mutation and failure |
| --- | --- | --- | --- |
| `test_a_run_filtering_its_own_column_completes_and_binds_its_plan` | FAIL at write-phase cohort validation | PASS | Removed the verified-context scope. The run failed before the post-run assertions with `ValidationError` for its materialized concept. |
| `test_registered_plan_rejects_a_concept_outside_the_sealed_run_roster` | FAIL when reading the legitimate plan from the same run | PASS | Used all payload predicate names as the roster. The `pytest.raises(ValidationError)` assertion failed. |

- Test commands used the pinned Python, worktree-relative `PYTHONPATH`, one file per invocation, and `--basetemp="$TMPDIR/bt_<label>"`. The commands, per-file statuses, and bisection trace are linked below. The existing development replay test and every adjacent file passed.
- The [execution kernel](src/easyicu/research_agent/execution/kernel_identity.py#L229) enumerated the same 578 paths on base and candidate. Unit verification covered the named and adjacent files. Full segmented verification remains a merge-batch check.

### Offline corpus replay

- Ran `tools/replay_manuscript_gates.py --corpus <selection> --scratch <private-dir> --output <replay.json>` on base and candidate. Replayed the full selection (80 records, rounded) and the attributed archive selection (70, rounded). A rounded 10 entries from the full selection had unavailable archive paths.
- Ran `tools/replay_gate_code_diff.py --replay 1aa6b4261e8 base <base.json> --replay b0183672b92 C117 <candidate.json>` on both matched selections. No manuscript newly blocked, no blocking code changed, and deliveries did not decrease. Missing archive inputs and saved plan/evidence authority limit delivery verification.

## Part B — Figure 2 binding diagnosis

- Last matching bind `eb6e409a65e`. First digest mismatch `ff36bace23e` (C70). The only byte changes at that boundary were `src/easyicu/webserver/target_trial_proposal.py` and `src/easyicu/webserver/target_trial_setup.py`. They change Copilot target-trial proposals and confirmation receipts, which can affect the runs produced for scoring.
- First core membership drift `ca56920f193` (C99). Added `src/easyicu/research_agent/reporting/manuscript_answer_coverage.py`. No removals through the candidate. The [enumerator](benchmarks/figure2_canonical9/successor_v4/paper_rubric_v4.py#L83) includes the new file by path. The runtime import edge is [write_phase.py](src/easyicu/research_agent/reporting/write_phase.py#L36) → `manuscript_answer_coverage.bind_with_reader_coverage`. C99 changes manuscript primary-aim coverage and timing disclosures.
- C113 moved existing disclosure helpers, editorial instructions, and writer-stop constants into `manuscript_surface.py`. It redirects imports and makes the instructions mapping read-only. Its follow-up removes re-exports. These edits add no scorer members and change no scoring logic.
- The full byte-changed file list and the behavior or code-motion classification by merge are linked below. The sealed scorer and direct grading module bytes match the last bind. The tracked Figure 2 test reproduces the digest mismatch at the round base and membership drift on the candidate.

| Scorer tree | SHA-256 |
| --- | --- |
| Digest recorded in sealed manifest | `80115fda1473602ac95dfee551f788977e7ff642060ec3658bfb8c0244c96dc1` |
| Current tree at base | `123028e4f5ca608ea40b90c3f7735edfdac8983da51725f7d2c1b6df68ec0d79` |
| Current tree at candidate | `42bfb6a55f89e87b14f7267c6fe8d97f7ec7ec85352220aacf4335eb3280cb04` |

An approved rebind would replace the manifest digest and replace `scorer_core_files` with the full sorted list linked below. The sealed Figure 2 paths were inspected read-only.

- [Test commands and per-file results](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_117/tmp/c117_test_receipt.md)
- [First-parent test trace](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_117/tmp/bisect_result.txt)
- [Aggregate corpus comparison](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_117/tmp/c117_replay_comparison.txt)
- [Exact scorer byte diff and historical digests](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_117/tmp/figure2_analysis.json)
- [Scorer changes by merge](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_117/tmp/figure2_review.md)
- [Full replacement scorer membership list](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_117/tmp/figure2_current_membership.txt)
