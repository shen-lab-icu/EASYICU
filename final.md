STATUS: DONE

## Diagnosis

- The scientific owner emits `TRAJECTORY_LONGITUDINAL_OWNER_NOT_SEALED` at `src/easyicu/research_agent/planning/scientific_review.py:3225`. Orchestration projects it as a non-approvable plan review at `src/easyicu/research_agent/orchestration/scientific_plan_review_gate.py:406`. The Web run gate displays `human_plan_review_required` at `src/easyicu/webserver/agent_pipeline_runs.py:4729`.
- H3 records the trajectory step as primary in `artifacts/H3run/agent_plan.json:286` and its executable representation as unsealed in `artifacts/H3run/scientific_plan_review.json:547`. C151's scientific omission list excludes that blocker (`src/easyicu/research_agent/orchestration/workflow.py:560`). C151b's secondary fallback requires a verified secondary gap and a covered primary owner. H3's judged requirements are empty (`artifacts/H3run/question_requirements_review.json:9`).
- The archived run follows an earlier configuration compile (`artifacts/H3run/run_context.json:2`). The generic compile guard treated the follow-on gap as a repeat (`pi_copilot/plan_review_progress.py:223`). The fallback then offered revision prefills without a digest-bound confirmation.

## Changes and replay

- `scientific_plan_review_gate.py:429`, `question_requirements.py:3761` and `scientific_review.py:4315` rejudge saved requirements and keep a verified secondary trajectory gap separate from the typed cross-sectional primary. `orchestration/workflow.py:607` allows the covered plan after confirmation, names the missing time-varying variable and fixed observation window, and keeps coverage unsupported. Draft delivery reads the approved open items at `src/easyicu/research_agent/reporting/manuscript_draft_delivery.py:480`.
- `pi_copilot/plan_decisions.py:4085` and `pi_copilot/workflow.py:1987` offer a single recommendation when the signed trajectory compiler can install the missing design. The card states the estimand, proposed window, and grid in both languages. The prior compile guard still applies to generic compiles.
- `pi_copilot/service.py:4329` binds selection to the current study revision, run, card digest, and option. `tools/walk/conversations.py:254` sends the explicit confirmation. The existing choice receipt records it as SYSTEM (`pi_copilot/service.py:4915`). A pending source-consent decision still returns its typed stop and selection action (`pi_copilot/service.py:4805`, `pi_copilot/tools.py:797`).
- `screens-guided-pi-confirmation-data.js:549` suppresses a duplicate button from the timing fallback. The new JS contract is wired in `tools/run_js_contracts.py:144`. The existing card layout and styles render the choice.
- H3 replay reproduced the archived refusal on the base. The candidate offered the fixed-window confirmation because the signed trajectory owner accepted the saved coordinates on a catalog rebuilt from metadata. The replay reconstructed the study revision and prior compile binding from the receipts. It verified prospective planning authority, with no cohort execution. Logs are `$TMPDIR/c176-h3-before.log`, `c176-h3-after.log` and `c176-h3-render.log`.
- Offline corpus replay used `python tools/replay_manuscript_gates.py --corpus artifacts/corpus/corpus.json --scratch "$TMPDIR" --output "$TMPDIR/c176-corpus-base.json"` on the base, then the candidate with `--compare "$TMPDIR/c176-corpus-base.json" --output "$TMPDIR/c176-corpus-final.json"`. No available manuscript was newly blocked, and every disposition, gate reason and delivery matched the base. The gates touched govern pre-execution scope and typed confirmation.

## Verification

- Host tests used the requested Python and PYTHONPATH with `python -m pytest <file> -q --tb=no --basetemp="$TMPDIR/bt_<name>"`, one file per command. The new host tests failed first on the base and passed on the candidate. The new renderer test failed first on the duplicate assertion and passed through `python tools/run_js_contracts.py guided_pi_typed_plan_option_once.test.js`.
- C142 outcome cards, C149 typed choices and method switching, C151/C151b, C152 repair reuse, plan decisions and review, question coverage, C173 source selection, and walk/driver checks passed. The walk smoke was rerun with `-m ""`. Final per-file results are in `$TMPDIR/c176-verified-results.tsv`, with JS results in `$TMPDIR/c176-js-owner-suite.tsv`. The population stop scan passed after the workflow fix. The guarded-worker test passed when rerun from the physical worktree path (its attestation rejects symlink ancestors).
- Static frontend ownership, governance, module graph (`-m ""`), package dependency directions, kernel identity, Ruff and `git diff --check` passed. Kernel membership matches the base. Sealed files and ratchets are untouched.
- The Node renderer replay showed the H3 decision once in each language. Both full browser audits were attempted and stopped at the missing Playwright import in the required environment. The full segmented merge suite was outside this unit's test scope.

## Scratch mutation proof

| Test | Removed guard | Failing assertion |
|---|---|---|
| `test_secondary_longitudinal_gap_runs_the_primary_and_stays_unanswered` | Secondary scope handoff to scientific review | No primary trajectory blocker for the independently owned plan |
| Same secondary test | Eligibility for a verified secondary timing gap | The request carries `exhausted_plan_review` |
| `test_primary_trajectory_has_one_bound_recommendation_with_estimand_scope` | Offer the missing declaration after an earlier compile | The card recommends the typed runtime option |
| `test_driver_confirms_bound_trajectory_as_system` | Digest comparison | The stale digest raises a card mismatch |
| Same driver test | SYSTEM provenance on the compile receipt | The recorded choice is present in `system_choices` |
| Same driver test | Driver dispatch for the typed trajectory card | The driver completes the recommended confirmation |
| `test_source_consent_stays_human_and_has_a_forward_action` | Pending source-consent guard | Confirmation raises the typed consent stop |
| `guided_pi_typed_plan_option_once.test.js` | Timing fallback duplicate guard | The reviewed recommendation appears once |

Every scratch mutation failed the listed test. Logs are `$TMPDIR/c176-mutation-results.tsv` and `$TMPDIR/c176-js-once-mutation.log`.
