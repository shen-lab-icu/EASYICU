# pi_engine design carry-over (lead-owned)

Lessons from the legacy pipeline that the new engine must honour. Each row names its owner unit.

| Kind | Item | Requirement in pi_engine | Owner | Test |
|---|---|---|---|---|
| Known defect → must fix in the new engine | Job-cancel API did not stop a run in the manuscript-repair phase (pilot2 job ae27b91e8b52; still running ~3 min after POST /api/jobs/<id>/cancel; the web server had to be stopped by pgid) | Cancel reaches the whole process tree of an engine=pi run: the pi main process, any subagent subprocesses and the sandbox subprocess (own process group, then a SIGTERM→SIGKILL escalation). Budget ≤150 lines, a thin wrapper, no new state layer. | PM4 (run lifecycle, wiring the existing cancel API to the engine=pi run), PM5 (the sandbox subprocess runs in its own process group and is killable) | A test that cancels a running engine=pi job (stub model + a long sandbox sleep) and asserts every process in the tree has exited within 10 s |
| Lesson | Phrase-keyed grammar overfit Dev9 (fix ledger flags 1/3/4/6) | Validators are typed-first; text checks have a paraphrase set (≥3 EN + 2 ZH per fact) | PM3, PMP | paraphrase set |
| Lesson | Every new gate surfaced the next stop | No gates or cards in the engine: validators give feedback, pi fixes | all | — |
| Hard line | Privacy | Every model-visible output passes the guard (r10, n<10, no rows or ids); JSONL guard log | PM5, PM4 | adversarial tests |
