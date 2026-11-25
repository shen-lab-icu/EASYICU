STATUS: DONE

## Diagnosis

- The planning owner records attested and definition-only warnings in `src/easyicu/research_agent/planning/question_requirements.py:3482` and `:3510`. The host projects them through `src/easyicu/webserver/pi_copilot/workflow.py:794` and `question_requirement_notes.py:470`. The old Chinese warning comes from `screens-guided-pi-question-requirements.js:101`. The preparation control takes its disabled state from the confirmation owner at `screens-guided-pi-confirmation.js:81` and `:1125`. The saved M1 transcript shows the estimand request and pending rail entry at `artifacts/records/M1.json:4` and `:96`. It lacks the bound review payload that would establish the original disable reason.
- M3 had one missing-policy decision rendered through two paths. The preferred options come from `screens-guided-pi-confirmation.js:1108`. The old timing fallback called the same renderer through `screens-guided-pi-confirmation-data.js:530` and `:552`. The archived log shows both labels at `artifacts/records/M3.json:359` and `:363`.
- The old “这份计划没有回答” maps the whole unmet requirement to one sentence at `screens-guided-pi-question-requirements.js:65`. The exact M3 plan has a typed subtype solution and a declared outcome comparison at `artifacts/M3run/agent_plan.json:366` and `:731`. Its bound judgment could not verify the combined scope at `artifacts/M3run/question_requirements_review.json:229`. The new card records that residual scope as open and names the subtype step already present.

## Addendum

- The three arm-C records show “请明确交付要求” with PDF and references unselected. DE1 also shows open prevalence, mortality comparison and unsupported-estimate reporting. E2_miiv shows the source-selected lactate and hospital-death coordinates and the adult cohort. E3 shows a definition-only definitions/units note and open reporting, missingness and unsupported-estimate requirements. See `artifacts/armc/DE1.json:216`, `E2_miiv.json:215` and `E3.json:241`.
- The actual arm-C hold is deliverable authority. `prefill_plan_deliverables` carries ambiguous choices at `planning/requirement_coverage.py:924`. The workflow prioritizes the delivery stop at `pi_copilot/workflow.py:969`. The confirmation owner routes it to the form at `screens-guided-pi-confirmation.js:667` and the plan-actions owner controls that form at `screens-guided-pi-plan-actions.js:65` and `:101`. The scientific notes are advisory unless a separate scientific integrity gate applies.
- The live stop names the pending `plan_deliverables` fields, Yes/No, and the inline form as the place to set them. One enabled submit leads to a fresh plan when the fields are complete. The form rejects incomplete submissions. A temporarily unavailable review authority offers “Refresh plan review.” Host and JS regression tests cover a live preparation offer with an advisory check, and an actionable control for each authority hold introduced here.

## Changes and replays

- `question_requirement_notes.py` and `workflow.py` project plan-bound recommendations, advisories and M3 open items. Estimate recommendations require a matched typed model pair. `population_spec_review.py`, `service.py`, `screens-guided-pi-events.js` and `screens-guided-pi-plan-actions.js` route the recommended choice through existing SYSTEM provenance at `plan_review_progress.py:379`. The draft remains unmodified when a recommendation is merely shown.
- Rendering is in `screens-guided-pi-plan-decisions.js`, `screens-guided-pi-confirmation-data.js`, `screens-guided-pi-plan-actions.js` and `screens-guided-pi-question-requirements.js`. The line-neutral `confirmation.js` hunks are at `:44` importing refresh markup, `:1105` passing delivery clarification, `:1111` passing existing action presence to the timing fallback, `:1134` marking recovery, and `:1148` appending the refresh control.
- M3 replay used the saved checkpoint and digest-bound plan. One C149 button rendered, with subtype coverage and an open item. M1's reconstructed definition acknowledged through SYSTEM provenance and the unverified estimate roles remained advisory. DE1, E2_miiv and E3 were replayed from the transcript's visible fields as typed delivery stops with in-card form actions. Their original workflow payloads and any newer driver labels were unavailable.

## Verification

- Pytest ran one file per command with the specified Python, `PYTHONPATH`, and private `--basetemp`. The private command/result ledger (`tmp/adjacent/verification.tsv` in the private directory) lists C142/C149 defaults, C151/C151b/C152, plan review and decisions, question coverage, registered source, static ownership, landmark, walk and driver, governance, dependency directions, and kernel identity. The slow ASGI walk passed with `-m ""`.
- The extra synthetic worker test passed after rerunning from the physical checkout path with `cd -P .`. The prepared-continuation file was interrupted in the expanded run. Both tests in it that call the changed workflow projection passed in the focused rerun.
- The new host file and JS contract failed against the base snapshot and passed against the product change. `python tools/run_js_contracts.py` and Ruff on touched Python files passed.
- Offline `tools/replay_manuscript_gates.py --corpus artifacts/corpus/corpus.json ... --compare <base report>` found no new blocks, no changed blocking reasons and equal delivery totals. The baseline replay yielded no deliveries. The change is in plan review presentation and confirmation. It adds no manuscript or question-coverage gate.
- `tools/audit_web_fit.py` and `tools/audit_web_popovers.py` passed at all default viewports against the local server. The narrow Guided entry opener was absent on base and current. A private adapter called the existing entry action at those widths to audit the resulting page. The audit tool sources were used as shipped.
- `git diff --name-only 2efcc8cd8` shows only the scoped product files, contract runner, new tests and this report. Sealed files and kernel membership are intact. The full segmented merge-batch run is outside this unit's file-by-file test scope.

## Mutation proof

| Test | Guard removed in a private copy and failing assertion |
| --- | --- |
| Host definition recommendation | Removed typed definition recommendation. The expected option was absent. |
| Host incomplete definition, attested analysis, unbound estimand, advisory preparation offer | Removed typed advisory projection. Each failed on its missing advisory field. |
| Host matching estimate roles | Removed the model-roster equality check. The unrelated sensitivity got a recommendation. |
| Host SYSTEM provenance | Substituted user provenance and separately removed digest validation. The SYSTEM assertion and the stale-card rejection failed, respectively. |
| Host subtype scope | Removed typed subtype detection. The covered-part assertion failed. |
| Host deliverable authority | Removed the typed authority-stop projection. The exact field/value/location assertion failed. |
| JS one missing-value recommendation | Removed timing fallback suppression. The same control appeared twice. |
| JS subtype and open scope | Removed open-item rendering. The subtype coverage sentence disappeared. |
| JS actionable recommendation with advisory preparation | Removed the pending controls and separately the SYSTEM marker. The corresponding selector assertion failed. |
| JS deliverable form path | Restored the disabled submit and separately removed completeness validation. The actionable submit and incomplete-form assertions failed, respectively. |
| JS missing review authority | Removed refresh rendering. The recovery selector assertion failed. |
