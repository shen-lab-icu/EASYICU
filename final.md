STATUS: DONE

Candidate 57a606e49e8326a2b7b0082cfb3f233889623fd8 on s732/pp6. Base fb8fe058d.
Formatted product additions 80. Git diff records product +68/-1 and tests +102/-0.

The agreement driver loads SOFA and sep3 separately for the same stays, hourly interval and retained components. Its explicit SOFA window matches the default used by the sep3 dependency.
The resolver memoizes before recursive SOFA evaluation, keyed by source, cohort, interval, window and score options. [Batch call sites](/home/zhuhb/easyicu_dev9/eval_design_s2432/T/full/workspaces/easyicu/submission/agreement.py:238) [sep3 dependency](/home/zhuhb/workspace/claude-ws/_wt/wt_s732pp6/src/easyicu/data/concept-dict.json:22178) [SOFA evaluator](/home/zhuhb/workspace/claude-ws/_wt/wt_s732pp6/src/easyicu/concept/callbacks.py:3540) [Cache key](/home/zhuhb/workspace/claude-ws/_wt/wt_s732pp6/src/easyicu/concept/__init__.py:1005).
For separate loads, initialize common["sofa_cache"] = {} inside each batch and pass common to both calls. Grouped SOFA and sep3 requests allocate their cache for the call.

| Demo cProfile per batch | load_sofa | sep3 | SOFA computations |
| --- | ---: | ---: | ---: |
| Base | 1 | 1 | 2 |
| Candidate | 1 | 0 | 1 |

| Cohort | Direct SOFA and sep3 vs base | PF1 sofa2_score vs base at 12,288 MiB | PF1 vs sealed r14 |
| --- | --- | --- | --- |
| Public MIMIC-IV demo | sep3 EQUAL / EQUAL (60), sofa EQUAL / EQUAL (14480) | sofa2_score EQUAL / EQUAL (14850) | — |
| Public eICU demo | sep3 EQUAL / EQUAL (220), sofa EQUAL / EQUAL (180400) | sofa2_score EQUAL / EQUAL (183360) | — |
| PF1 MIMIC-IV slice | sep3 EQUAL / EQUAL (7580), sofa EQUAL / EQUAL (1939810) | sofa2_score EQUAL / EQUAL (1972660) | base DIFF (1972660 / 1681640), candidate DIFF (1972660 / 1681640) |

Equality entries show column/schema verdict, file-byte verdict and rounded row count. C138 sorts canonical keys with multiplicity, then hashes Arrow CSV with SHA-256.
The web run uses the MIMIC-IV key miiv and the PF1 cohort cap. PF1 defaults planned 9,216 MiB in the 12-GiB scope and passed the same app comparisons. The table records separate runs with the explicit 12,288-MiB budget.
Final equality runs used the PF1 import environment after a preflight run inherited the test guard’s DuckDB wrapper.
MIMIC-IV source files changed during the direct candidate run. The storage guard stopped the run. Its closed pairs matched base and the remaining batches resumed in a fresh scope after the source stabilized.

| Check | Exit | Full pytest final summary |
| --- | ---: | --- |
| New cache tests | 0 | 4 passed in 1.50s |
| Static architecture | 0 | 2 passed in 0.02s |
| Repository hygiene | 0 | 5 passed in 5.10s |

[Full pytest receipts](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_pp6/pytest_receipt.md) include all collected file summaries and paired base reruns. lint-imports and ruff check exited 0.
Paired pytest timeouts are recorded with the runner exception because those processes stopped before their final summary. The focused cache, Sepsis-3, SOFA time-index and governance checks passed.
[PF1 copy checksums](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_pp6/pf1/SHA256SUMS).

| Mutation | Expected test exit | Full pytest final summary |
| --- | ---: | --- |
| output | 1 | 1 failed in 1.54s |
| repeat | 1 | 1 failed in 1.75s |
| window | 1 | 1 failed in 2.06s |
| option | 1 | 1 failed in 1.58s |
| stays | 1 | 1 failed in 1.97s |
| run_scope | 1 | 1 failed in 1.51s |
