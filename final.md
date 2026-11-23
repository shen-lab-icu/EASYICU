STATUS: STOP E1 protected cohort replay proof unavailable

### Cause and fix

- U33 (`416d01c7d73`) introduced raw-code fallback in the host Table 1 fact. The throwaway-worktree probe still found that fallback on RC3f (`40f175707`). C38 (`9a70a9ed52d`, historical `write_phase.py:3056`) first introduced the coverage regression by projecting the bound body after fact compilation. The probe found exact coverage at the parent and lost it at the merge.
- E1’s `manuscript_scaffold.md:15` and `:95` retain primary claim tokens. `manuscript_quality_audit.json:11` points to the Table 1 fact as the missing Results item. The archived, verified aggregate table now produces a baseline sentence that survives the reader projection verbatim. Unlabelled categories stay in Table 1. [Baseline probe](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_68/tmp/c68-e1-baseline-probe.json)
- The blocking label finding in the live `manifest.json` was separately on the data-quality figure. The C16 (`0b3fb690891`) SVG audit matched part of a distinct source-defined timestamp name as the binary outcome code. The figure audit now recognises that exact name on unscoped data-quality row ticks. The verified archived SVG passes this check. [Figure probe](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_68/tmp/c68-e1-figure-probe.json)
- U40 (`9fc4444f78d`) assigned `delete_unsupported_claim` to STRICT rejections. A citation alone established neither the Writer’s table phrasing nor its asserted absence of exclusions. Reconciliation restores verified Table 1 callouts and documented selection metadata. Exact host cohort facts are reinserted before evidence and numeric binding. Wrong-kind citations without a verified Table 1 remain subject to STRICT.
- Owners changed under `src/easyicu/research_agent/reporting/` are `manuscript_labels.py`, `cohort_and_diagnostic_facts.py`, `descriptive_report_facts.py`, `manuscript_audit_repair.py`, `manuscript_host_convergence.py`, and `manuscript_figures.py`. Missing required metrics now request host refill, including the Abstract Results slot. Added `test_cohort_and_diagnostic_facts_c68.py`.

### Offline replay

17 of 58 records resolved. Replaying with `--explain --compare replay_baseline.json` yielded 0 newly blocked and 0 newly delivered or draft. The immediate base comparison agrees. Label leak totals are 8 → 8 and coverage totals are 5 → 5. The saved corpus still has independent blockers. E1 remains blocked end to end by `replay_protected_proof_missing`. [Comparison](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_68/tmp/c68-corpus-summary.json)

| Record | Immediate base → patch | Registered label leak | Primary coverage incomplete |
|---|---|---|---|
| 1 | blocked → blocked | 0 → 0 | 0 → 0 |
| 2 | blocked → blocked | 0 → 0 | 1 → 0 |
| 3 | blocked → blocked | 1 → 1 | 0 → 0 |
| 4 | blocked → blocked | 0 → 0 | 0 → 0 |
| 5 | blocked → blocked | 1 → 1 | 0 → 1 |
| 6 | blocked → blocked | 0 → 0 | 1 → 0 |
| 7 | blocked → blocked | 0 → 0 | 0 → 0 |
| 8 | blocked → blocked | 0 → 0 | 1 → 0 |
| 9 | blocked → blocked | 1 → 1 | 1 → 1 |
| 10 | blocked → blocked | 0 → 0 | 0 → 0 |
| 11 | blocked → blocked | 1 → 1 | 0 → 0 |
| 12 | blocked → blocked | 1 → 1 | 0 → 0 |
| 13 | blocked → blocked | 1 → 1 | 0 → 1 |
| 14 | blocked → blocked | 1 → 1 | 1 → 1 |
| 15 | blocked → blocked | 1 → 1 | 0 → 1 |
| 16 | blocked → blocked | 0 → 0 | 0 → 0 |
| 17 | blocked → blocked | 0 → 0 | 0 → 0 |

### Tests and mutation proof

`PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" ~/easyicu_dev9/venv311/bin/python -m pytest -q FILE --basetemp="$TMPDIR/bt_N"` ran each requested and adjacent file separately. The reporting/governance run passed all 57 files. The module graph used `-m ""`. [Commands and outcomes](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_68/tmp/c68-tests/results.json)
The figure-owner tests also passed. [Figure binding](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_68/tmp/c68-tests-final/test_manuscript_figures.log) · [Figure revision](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_68/tmp/c68-revision-figures.log) · [PDF hygiene](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_68/tmp/c68-pdf-hygiene.log)

The added regression tests failed before their fixes and passed after. Ruff and `git diff --check` passed. [Failing first](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_68/tmp/c68-failing-expanded.log) · [Figure failing first](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_68/tmp/c68-figure-failing-first.log) · [Final regression file](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_68/tmp/c68-all-new.log)

Each scratch mutation failed its named regression at the indicated assertion. [Mutation results](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_68/tmp/c68-mutation-results.json)

| Regression | Removed guard | Failing assertion |
|---|---|---|
| Unregistered baseline columns and levels | Omit unresolved variable and level | Printed source fields contain only the named variable |
| Baseline survives projection | Render the source-bound name | `missing_primary_result_facts(bound, facts) == {}` |
| Coverage requests refill | Classify primary coverage for host refill | Refill includes Abstract and Results |
| Absent Abstract Results | Create and populate the registered Abstract slot | `missing_primary_result_facts(repaired, facts) == {}` |
| Baseline callout | Recognise the verified display sentence | Canonical bound Table 1 callout exists |
| Cohort source selection | Route the verified context sentence | Documented selection text exists in Methods |
| Exact cohort facts | Reinsert exact source-owned lines before binding | `selected == (fact,)` |
| Data-quality timestamp | Carry the typed data-quality row axis | Reader label audit has no findings |

The archived E1 figure and Table 1 probes used aggregate evidence only. Full E1 delivery and the full segmented repository suite remain unverified.
