STATUS: DONE
# C152 · RC3m Dev9 time profile and planning repair

Times are seconds. Pilot labels follow driver directory and sorted file order. Archived questions and timestamps link driver and pipeline receipts. A questionless continuation was linked through its study parent.
Brackets show metered LLM/provider seconds from reservation to finish. O/I/C are outer automatic relaunches, structured retries, and compile/full/suffix revision counters. Structured retry wall is nested within plan wall. Follow-up planning includes later jobs.
X/L/A are the extraction/prep upper bound from acquisition-call finish to materialization provenance, literature/hypothesis wall including external retrieval, and acquisition LLM seconds. P/C≤ are the plan-ready-to-pause/execution interval and the upper bound on critique plus unmetered Writer work. Analysis and PDF are host wall. Idle/unplaced includes waits, setup and harness time. Dashes indicate unavailable timing.

| Pilot record | Driver wall | First plan [LLM] | Follow-up drafts [LLM] | Retries O/I/C [I wall] | Prep X/L/A | Analysis [LLM] | Writer + critique [LLM] | Review P/C≤ | Compile/PDF | Idle/unplaced | Modeled after |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P1.1 | 1558 | 101 [70] | 123 [80] | 0/3/0 [107] | 376/54/28 | 287 [—] | 37 [19] | 48/12 | 5 | 385 | 1558 |
| P1.2 | unavailable | — | — | — | — | — | — | — | — | — | unavailable |
| P1_de1.1 | 745 | 245 [228] | 92 [80] | 1/3/2 [95] | —/105/21 | — | — | 5/— | — | 257 | 745 |
| P1_rerun.1 | 1676 | 71 [46] | 747 [530] | 6/4/0 [154] | —/294/59 | — | — | 20/— | — | 365 | 1439 |
| P2.1 | unavailable | — | — | — | — | — | — | — | — | — | unavailable |
| P2.2 | 138 | — | — | — | — | — | — | — | — | 138 unplaced | 138, stage unknown |
| P2.3 | 1347 | 42 [17] | 110 [21] | 0/0/0 [—] | 341/3/26 | 350 [—] | 108 [72] | 39/24 | 4 | 188 | 1347 |
| P2_rerun.1 | 1201 | 97 [75] | 276 [247] | 1/5/0 [197] | 90/109/25 | 199 [—] | 47 [27] | 36/13 | 4 | 205 | 1201 |
| P3.1 | 805 | 126 [111] | 287 [270] | 2/6/0 [214] | —/157/29 | — | — | 4/— | — | 159 | 624 |
| P3.2 | 449 | 195 [189] | <1 [—] | 0/1/2 [48] | —/63/28 | — | — | 1/— | — | 141 | 449 |
| P4.1 | 756 | 322 [302] | 54 [45] | 1/1/2 [75] | —/106/39 | — | — | 3/— | — | 202 | 756 |
| P4.2 | 123 | — | — | — | — | — | — | — | — | 123 unplaced | 123, stage unknown |
| P4_rerun.1 | 818 | 66 [56] | 425 [401] | 4/5/1 [165] | —/9/46 | — | — | 8/— | — | 183 | 615 |

**Writer by section and retry.** Provider intervals match receipt order and exact prompt size. The critique interval also covers the unmetered Writer attempts.
- P1.1 Title and Keywords 1=4, Abstract 1=14, Introduction 1=unmetered, Introduction 2=unmetered
- P2.3 Title and Keywords 1=4, Abstract 1=9, Introduction 1=12, Methods 1=25, Results 1=10, Discussion 1=13, Limitations 1=unmetered, Limitations 2=unmetered
- P2_rerun.1 Title and Keywords 1=4, Abstract 1=10, Introduction 1=13, Methods 1=unmetered, Methods 2=unmetered

Follow-up planning took 2,115 s (1,674 s in Planner calls). Pre-plan literature/hypothesis took 902 s, including 339 s repeated inside repair attempts. Host analysis took 836 s. First-plan work is required. Individual host-step and draft timings are in the [private timing worksheet](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_152/tmp/profile_table.md).

- Web retries formerly recreated the pipeline for each draft. The cap allows one automatic relaunch and keeps the exhausted receipt and pending gap for the C151 handoff. Sealed outline authority drift goes directly to the existing typed stop. The workflow edit is confined to the retry loop. `src/easyicu/webserver/agent_pipeline_runs.py:1759`, `src/easyicu/webserver/agent_pipeline_runs.py:9670`, `src/easyicu/research_agent/orchestration/workflow.py:2288`.
- The job-local literature cache keys consumed research metadata, retrieval settings, the bound seed and the review year by digest. Each hit verifies the registered source bytes and registers the bundle on the new draft. Failed retrievals and refused terms are fetched or judged afresh, and all plan checks still run. `src/easyicu/research_agent/planning/preplan_literature.py:34`, `src/easyicu/research_agent/planning/preplan_literature.py:56`, `src/easyicu/research_agent/planning/preplan_literature.py:111`.

The after column subtracts observed third-draft windows, totaling 621 s across affected records. The eligible cache window adds at most 4 s of potential savings to P1_rerun.1 and is excluded from the estimate. Archived manuscript replay measures neither live transport nor the outcome of an earlier pause. The demo-scale end-to-end target remains unverified.

**Tests.** `~/easyicu_dev9/venv311/bin/python -m pytest <file> -q --basetemp=$TMPDIR/bt_<n>` ran per file with the prescribed PYTHONPATH. The new file failed its four tests on the base, then all four passed. Ruff and the governance, dependency-direction and kernel-identity checks passed. The module graph used `-m ""`.
The adjacent importer run completed across 165 files without remaining failures. The workflow integration file passed 23 tests. The guarded-process check passed from the worktree's physical path. The [per-file test log index](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_152/tmp/verified-test-results.tsv) records results and reruns. The full segmented merge-batch suite remains pending.

| Scratch mutation | Failing assertion in the new test |
|---|---|
| Removed the Web cap override | Gap handoff launched 3 drafts, expected 2 |
| Allowed sealed authority drift through the repair classifier | Drift stop emitted a regeneration notice |
| Disabled the cache hit | Identical inputs built twice, expected one build |
| Replaced the key with a constant | Changed inputs reused the bundle, expected a second build |
| Bypassed cache byte verification | Changed registered bytes failed to raise ValueError |

**Corpus.** Replayed the copied 83-record manifest offline with `replay_manuscript_gates.py` and `calibrate_manuscript_replay.py --explain --compare` against the unit baseline, using the supplied proofs. Selection admitted 17 resolvable records configured as delivered or expected drafts (`tools/replay_manuscript_gates.py:1509`). The other records are outside replay coverage. Calibration used private archive copies for producing-tip checks.
**Replay outcome.** No newly blocked records, new passes, new drafts, or lost deliveries. All 17 already blocked at the base. Each tracked reason stayed flat for each record. [Per-record outcomes and counts](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_152/tmp/replay_per_record.md).
Per-record counts are identical before and after. In order, the four counts are MANUSCRIPT_REGISTERED_LABEL_LEAK, MANUSCRIPT_PRIMARY_RESULT_COVERAGE_INCOMPLETE, MANUSCRIPT_UNVERIFIED_EVIDENCE and MANUSCRIPT_METHOD_RECORD_CONTRADICTION.
Replay ordinals and counts. 1 (0/0/0/0), 2 (0/0/1/0), 3 (1/0/0/0), 4 (0/0/1/0), 5 (1/1/0/0), 6 (0/0/0/0), 7 (0/0/0/0), 8 (0/0/1/0), 9 (1/1/0/0), 10 (0/0/0/0), 11 (1/0/0/0), 12 (1/0/0/0), 13 (1/1/0/0), 14 (1/1/0/0), 15 (1/1/0/0), 16 (0/0/0/0), 17 (0/0/0/0).
