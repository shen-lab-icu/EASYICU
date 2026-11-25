STATUS: DONE

## Finding

- The pilot record shows repeated registered-source labels and no click (artifacts/M1/M1.json:5 and :102). The opening-question branch rendered the export facts directly (src/easyicu/webserver/static/js/screens-guided-pi-data-consent.js:110 and :199). It bypassed C142's plan-decision defaults (tests/webserver/copilot/test_typed_clarification_defaults.py:11).

## Changes

- `dataio.py`, `raw_preparation_dependencies.py`, and `sources.py` carry manifest metadata and recorded cohort aggregates through the planning registry read (src/easyicu/webserver/dataio.py:4040 and src/easyicu/webserver/sources.py:458).
- `pi_copilot/source_recommendation.py` and `contracts.py` project release, date and time, cohort and module counts, directory tail, and short ID. Ranking uses complete coverage of known study requirements, recency, the project's previous export, cohort size, then source ID order. Missing coverage or dates have their own reason codes. Dedupe requires a shared content digest or the same resolved path and manifest (src/easyicu/webserver/pi_copilot/source_recommendation.py:259).
- `pi_copilot/service.py`, `registered_source_offer.py`, `routes/pi_copilot.py`, and `tools/walk/conversations.py` keep the offer pending through explicit confirmation. The driver uses the C151b pattern of exact option, card digest, and study revision, and writes `confirmation_source=system` (src/easyicu/webserver/pi_copilot/plan_decisions.py:6043, src/easyicu/webserver/pi_copilot/registered_source_offer.py:165, and tools/walk/conversations.py:232).
- `screens-guided-pi-data-consent.js` and `guided-pi.css` put the recommended export first, show the reason, add facts where labels collide, and name each button for assistive technology. `tools/run_js_contracts.py` registers the new browser-owner contract.

## Verification

- The new host file failed on the base and passed on the change. The new JS contract failed on the base renderer at its primary-button assertion and passed on the change.
- Ran `python -m pytest -q -o addopts= -p no:cacheprovider --tb=no FILE --basetemp=PRIVATE_PATH`, one file per command, with `-m ""` for the module graph. Source resolution, consent and offer, planning metadata, C142/C151b, walk, frontend ownership, governance, dependency directions and kernel identity passed. Per-file results are in `$TMPDIR/c173_verification.log`.
- Base and branch both fail the timing-default assertion at tests/webserver/copilot/test_a_landmark_needs_a_follow_up_axis_the_host_materializes.py:318 and the whole-plan confirmation assertion at tests/webserver/copilot/test_pi_copilot_static.py:2598. Both remain merge-batch findings and are absent from the current known-failures list. The full segmented suite is outside this unit's permitted pytest scope.
- `python tools/run_js_contracts.py guided_pi_registered_source_choices`, `python tools/run_js_contracts.py guided_pi_typed_clarification_defaults`, and Ruff on touched Python files passed.
- The M1 replay went from duplicate labels on the base renderer to distinct rows and button names on the revised card, and the real browser check passed on phone and desktop. The pilot bundle contains the item record and rendered labels. The replay used synthetic registry metadata because export timestamps and the raw registry snapshot were unavailable.
- `tools/audit_web_popovers.py` and `tools/audit_web_fit.py` passed against the offline synthetic-session server on phone and desktop. The audit logs are `$TMPDIR/c173_audit_popovers_final.log` and `$TMPDIR/c173_audit_fit_final.log`.
- `git diff --name-only ca0348e76` showed the files owned by this change. No sealed files, kernel membership, or manuscript gates changed. Manuscript corpus replay was unnecessary.

## S2015 mutation proof

All mutations were made in a private scratch copy and failed the corresponding test.

| Test | Removed or weakened guard | Failing assertion |
|---|---|---|
| Registry planning facts | Manifest date projection, then saved registry fallback | Manifest date/cohort facts and restored facts at host test lines 39 and 46 |
| Equal-label export facts | Same-date time projection | The exports have distinct times at host test line 54 |
| Default order | Coverage, recency, previous-project source, and cohort tie-breaker, separately | The expected recommended option at host test lines 72 and 75 |
| Export dedupe | Digest dedupe, resolved-path-and-manifest dedupe, and the path requirement, separately | The set of retained exports at host test line 87 |
| Explicit system confirmation | Pending after dedupe, exact option, card digest, study revision, and system provenance, separately | Pending status, refusals, and provenance at host test lines 118, 151, 153, 155, and 170 |
| Driver confirmation | System request flag and opt-in guard, separately | The request flag and no-post-without-opt-in at host test lines 196 and 199 |
| JS registered-source card | Recommended-first order, distinguishing visible text, and accessible button labels, separately | Primary button order, unique text, and accessible names at JS test lines 31, 36, and 38 |

Host tests are in `tests/webserver/copilot/test_question_source_choice_default.py`. The JS contract is in `tests/js/guided_pi_registered_source_choices.test.js`. The scratch proof is in `$TMPDIR/c173_mutation_final.log`.
