STATUS: STOP M1 lacks a registered separate outcome model

## Supervisor gate

| Item | Result | Evidence |
| --- | --- | --- |
| 1. E1, DE1, M1, M3 planning replay | FAIL | E1 and DE1 clear repair. Confirmed M3 clears repair with this patch. M1 still stops for the missing model. |
| 2. Whole-question restore and separate M1 analysis | FAIL | M3's whole question is restored as covered. M1 records `analyse_both` from the researcher. The signed plan has the first owner and has neither an input nor a separate outcome owner for `sofa2_liver` or an alias. The standalone and restored association requirements stay `not_covered`. |
| 3. Why DE1 never reached C131 | PASS | The RC3m heartbeats ended in `plan`, first at `call_failed:_RetryPlan`, then at `call_returned`. The final checkpoint is `pending` with a `question_requirement_not_covered` scientific stop, no approved decision and no execution start receipt. The manifest says `human_review_pending` and `plan_approval_allowed=false`. C131 runs inside the adjusted fit at `src/easyicu/research_agent/execution/runners/adjusted_association_executor.py:733`. [Stage proof](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_147/DE1-stage-proof.json) |
| 4. RC3m H1 | PASS | The pilot3 driver project `demo H1 1124-1308` binds to C141's planning archive from the 13:00Z hour. The card is intended because the second exposure has no input and no owner. C142 supplies the default and confirm action. [Driver binding](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_147/archive-binding-proof.json) · [Card replay](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_147/H1-earlier-choice-aggregate.json) |

## M1 and M3 replay

Extended C141’s replay to use the driver-bound archives and validate the saved plan under its recorded cohort-concept scope. [Offline reproducer](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_147/replay_planning.py)

| Replay input | `80847cfcd` and `72001cbb2` | C147 disposition and reason |
| --- | --- | --- |
| M1 first | Harness stopped during initial setup. No plan review to replay. | Same archive limit. |
| M1 rerun before a saved decision | Competing exposures require a choice. The missingness audit is uncovered. | Choice is still required. The unqualified audit is covered by its registered missingness table. |
| M1 rerun with saved choice | Association and restored statement uncovered for absent separate model. Audit uncovered. | Association and its restored statement still lack an owner. Audit, complete-case attrition and missingness sensitivity are covered in the final draft by typed owners. Methods definitions are `definition_only`. The complete-case versus full-cohort distinction is `attested`. An earlier draft still lacks evidence for its compound complete-case clauses. |
| M3 first | Driver shows a job. Its time window has no attributable planning review. | Archive limit. [First-round scan](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_147/M3-first-review-scan.json) |
| M3 rerun before confirmation | Whole question uncovered. Features and mortality attested in the final snapshot of that attempt. | Features have a grouped owner. The standalone mortality statement is attested and the broader question remains uncovered. |
| M3 rerun after confirmation | Phenotyping covered. Clinical characteristics and mortality by subtype uncovered. Host-restored full question blocked on invalid clause extraction. | Phenotyping and both subtype clauses are covered by typed owners. Sepsis-3 stays `definition_only`. The verified child quotes cover the restored whole sentence and repair clears. |

[Historical requirements and clause reasons](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_147/planning-80847cfcd.json) · [Base replay](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_147/planning-72001cbb2.json) · [C147 replay](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_147/planning-tip.json) · [M1 owner proof](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_147/M1-registered-owner-proof.json) · [M1 intervention proof](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_147/M1-driver-projection-proof.json)

## Changes and unresolved owner

- An unqualified missingness request binds to a registered missingness product. Named audits still require the declared inputs. Clinical comparisons bind to the registered frozen-subtype table and its outcome roster. `src/easyicu/research_agent/planning/question_requirements.py:1726` and `:1819`.
- Repair restores an invalid whole-sentence extraction when current, independently verified child quotes account for the full wording. Substantive omissions remain approval stops. `src/easyicu/research_agent/orchestration/workflow.py:1816`.
- M1's web projection seals an empty alternative-exposure roster. The signed primary binds its own inputs, endpoint and output products. The planning judge requires an executable owner for each chosen exposure. The recorded M1 inputs contain no separate landmark model declaration to replay, so this unit leaves that merge gate open. `src/easyicu/webserver/scientific_runtime_projection.py:2341`, `src/easyicu/research_agent/authority/current_case_scientific_runtime.py:1852`, and `src/easyicu/research_agent/planning/question_requirements.py:2457`.

## Verification

- New file `test_s732c147_registered_clause_owners.py` failed first by assertion on the isolated base source and passed with the fix. C141, C12, C130, C136, governance, kernel identity, dependency directions and the adjacent importer sweep passed. Ruff and `git diff --check` passed. [Per-file results](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_147/verified-tests.tsv) · [Final required reruns](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_147/verified-final-named.tsv) · [Failing first](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_147/test-first-clean2.txt) · [Passing test run](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_147/test-tip-final2.txt)
- Ran one file per command with `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD ~/easyicu_dev9/venv311/bin/python -m pytest -q <file> --basetemp="$TMPDIR/bt_<name>" --tb=short -p no:cacheprovider --show-capture=no -rN`. The module graph used `-m ""`. The acceptance file ran alone with `--tb=no` and its own `--basetemp`.
- `test_deliverable_acceptance.py` passed on the base and with the fix, 86 passed and 0 failed each. The full segmented suite remains a merge-batch check. [Acceptance counts](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_147/acceptance-aggregate.json)

| New regression | Scratch mutation and failing assertion |
| --- | --- |
| Generic missingness audit | Remove the missingness-product check. A measurement-process-only step is wrongly accepted and its `not_covered` assertion fails. |
| Subtype characteristics and outcome | Remove the frozen-group owner validation. A step without assignments is wrongly accepted and its `not_covered` assertion fails. Remove the linked-outcome check and the independent audit loses its owner. The combined owner assertion fails. |
| Whole-sentence recovery | Ignore a source-span validation failure. An omitted substantive clause is wrongly accepted and its `not_covered` assertion fails. |

[Mutation results](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_147/mutation-results.json)

## S2023 manuscript replay

Ran both offline replay tools on the copied corpus with the supplied proof root, `--explain`, and `--compare` against `72001cbb2`. The attributable archive and proof coverage resolved 20 records rounded to the nearest ten. No manuscripts were newly blocked, newly passed, newly delivered as a draft, or lost. Each record's `MANUSCRIPT_REGISTERED_LABEL_LEAK`, `MANUSCRIPT_PRIMARY_RESULT_COVERAGE_INCOMPLETE`, `MANUSCRIPT_UNVERIFIED_EVIDENCE`, and `MANUSCRIPT_METHOD_RECORD_CONTRADICTION` count stayed unchanged. [Replay per record](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_147/artifacts/corpus/replay-record-comparison.json) · [Calibration per record](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_147/artifacts/corpus/calibration-record-comparison.json)
