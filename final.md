STATUS: DONE

## Planning fixes and evidence

- H1. The retry digests identify the incomplete-quote clause rule in `src/easyicu/research_agent/planning/question_requirements.py:714`. The last field is `question_requirements[5].clauses` in `artifacts/h1g6rc3h/diagnostics/research_pipeline_failure.json:315`. Each retry left substantive source text uncovered. Feedback pointed at the clause list as a whole. The outer failure digest at `:47` matches `question_requirement_duplicate`, which occurred when the partial candidate went through whole-list validation at `:275`. The archive redacts clause text and groups duplicate IDs and quotes under the same error. The synthetic case reproduces ID reuse during sibling restoration.
- `family_spec_planner.py:1298` restores omitted source-bound siblings under unused IDs when needed. The validator identifies the uncovered part of the quote. At `family_spec_planner.py:2208`, a partial candidate that still fails requirement validation gets a targeted revision action. Valid partial candidates get the existing confirmation and revision choices in `question_requirement_notes.py:210`.
- H3. The retained baseline table grouped age and Charlson score by sex (`artifacts/h3g6rc3h/pipeline/run_20261123T081918_3c0b17/research_context.json:95`). The signed trajectory suite has no Table 1 owner (`src/easyicu/research_agent/planning/family_spec/request.py:1718`). The old card had a generic edit (`artifacts/h3g6rc3h/quality_gate.json:18`). The planner now targets the baseline table with typed choices to omit it in a fresh candidate or revise the plan. Both choices require fresh approval (`family_spec_planner.py:1759`).
- M3. The saved review defaulted the phenotyping aim (`artifacts/m3g6rc3h/question_requirements_review.json:60`). `question_requirements.py:1307` keeps uncovered primary aims blocking, including legacy family-typed aims with a recorded source question. Automatic revision preserves the role (`orchestration/workflow.py:1897`). `question_requirement_notes.py:176` offers revision for an open primary aim. Rejudging the saved M3 plan reproduced that outcome. Supporting requirements retain default handling.

## Test and mutation evidence

`tests/research_agent/planning/test_planning_blocker_forward_paths.py` was red before the changes and passes afterward. Each mutation ran in the private scratch copy.

| Regression | First red and removed guard | Mutation result |
| --- | --- | --- |
| `test_clause_retries_keep_the_omitted_sibling_when_its_id_is_reused` | Duplicate refused the partial candidate. Removed restored-ID repair, gap-location feedback and partial-confirmation copy separately. | Red on candidate creation, retry message and choice label respectively. |
| `test_invalid_partial_candidate_routes_to_requirement_revision` | The parser raised the family validation error. Removed the typed fallback for a refused partial candidate. | Red at the expected structured revision exception. |
| `test_sealed_suite_baseline_conflict_offers_only_fresh_reviewed_edits` | Only the generic edit was offered. Removed the baseline repair coordinates. | Red at the two typed actions assertion. |
| `test_primary_aim_stays_blocking_when_secondary_default_is_adopted` | Both legacy and explicit primary roles were waived. Removed the adoption and card guards separately. | Both variants red at the disposition assertion and at the forward-offer assertion respectively. |
| `test_automatic_revision_preserves_an_unanswered_primary_aim` | A demoted aim matched its predecessor. Removed the role match and restored-role persistence separately. | Red at the unmatched requirement assertion and at the restored `aim_role` assertion respectively. |

- Per file, `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD ~/easyicu_dev9/venv311/bin/python -m pytest -p no:cacheprovider --basetemp=$TMPDIR/bt_<name> -q <file>`. The module graph used `-m ""`. The required static architecture, module graph, repository hygiene, architecture measure, package dependency and kernel identity checks passed. Ruff passed on the touched Python files.
- Planning, Copilot and adjacent checks passed with the default marker selection. Slow-only files deselected by that filter are listed in private `final-adjacent-results.tsv`. Reviewed-CSV restart and guarded multitable checks passed from the physical worktree path after the workspace symlink triggered secure-directory refusals.

## Archived corpus replay

The changes are confined to planning, intake and card projection. In the local checkout, ran `tools/calibrate_manuscript_replay.py --corpus "$UNIT/artifacts/corpus/corpus.json" --proof-root "$PRIVATE/../tmp_c50cal/proofs" --scratch "$TMPDIR" --output "$PRIVATE/replay-before.json" --diagnostics "$PRIVATE/replay-before-diagnostics.json" --explain`. The candidate used `replay-comparison.json` and `replay-comparison-diagnostics.json` with `--compare "$PRIVATE/replay-before.json"`. `UNIT` is the unit worktree and `PRIVATE` is the assigned scratch directory.

| Measure | Pre-change to post-change |
| --- | --- |
| Coverage | About 20 of about 80 manifest entries resolved to replay inputs. About 20 yielded definitive outcomes. Legacy evidence and `replay_llm_call_required` limit coverage. |
| Newly blocked, newly delivered, newly drafted | None per record. Delivery count unchanged. |
| `MANUSCRIPT_REGISTERED_LABEL_LEAK` | Per-record counts unchanged. |
| `MANUSCRIPT_PRIMARY_RESULT_COVERAGE_INCOMPLETE` | Per-record counts unchanged. |
| `MANUSCRIPT_UNVERIFIED_EVIDENCE` | Per-record counts unchanged. |
| `MANUSCRIPT_METHOD_RECORD_CONTRADICTION` | Per-record counts unchanged. |

The assigned scratch directory contains the first-red and mutation logs, H1 digest checks and `replay-comparison-per-record.json`. The full segmented suite remains a merge-batch check.
