STATUS: STOP full corpus replay lacks verified archive paths and protected proof bundles

## Changes

- `manuscript_answer_coverage.py` maps registered primary aims to verified report facts and carries uncovered answers into Abstract Results and Conclusion. It renders timing flags from registered aggregate audits and adds typed editorial items for missing facts or handling rules.
- `write_phase.py`, `manuscript_finding_classes.py`, `manuscript_method_facts.py` and `manuscript_post.py` connect the repair to strict binding and draft delivery. The original binding must succeed before repairs are admitted. Equal flag counts retain separate field coordinates.
- `tools/replay_manuscript_gates.py` carries registered question metadata into the aggregate snapshot and rebinds saved short counts and timing claims.
- Kernel membership remains 578 with no kernel file changes. The draft stage is 485 lines and binding is 443 lines, within the base limit of 443.

## Failing-first and mutation checks

- In the mandated venv and PYTHONPATH, `python -m pytest -q --basetemp="$TMPDIR/bt_21" tests/research_agent/reporting/test_manuscript_primary_aims_and_timing.py` passed. Running the same file against product modules from the base failed each case at its intended assertion.
- Failing-first and pass logs are `$TMPDIR/../failing-commit.log` and `$TMPDIR/../feature-current.log`. Each mutation ran against one scratch source override with `--basetemp="$TMPDIR/bt_<n>"`. The mutation ledger is `$TMPDIR/../mutation-final.jsonl`.

| Removed guard | Failing assertion |
|---|---|
| Missing-aim placement | The contact result appears in Abstract Results and Conclusion. `tests/research_agent/reporting/test_manuscript_primary_aims_and_timing.py:149` |
| Unfillable-aim feedback | Draft eligibility exposes the open items in Abstract and Conclusion. `tests/research_agent/reporting/test_manuscript_primary_aims_and_timing.py:163` |
| Ordered field binding for coincident audit counts | Each flag’s inline reference names its own field in both audit formats. `tests/research_agent/reporting/test_manuscript_primary_aims_and_timing.py:182` |
| The nonzero-flag guard | A zero-flag audit leaves the manuscript unchanged. `tests/research_agent/reporting/test_manuscript_primary_aims_and_timing.py:199` |
| Missing-handling-rule feedback | The timing rule is an editorial open item. `tests/research_agent/reporting/test_manuscript_primary_aims_and_timing.py:212` |
| The report fact’s source-field check | A count from another field never enters the aim sentence. `tests/research_agent/reporting/test_manuscript_primary_aims_and_timing.py:221` |

## Adjacent verification

- Used one pytest invocation per file with the mandated venv and PYTHONPATH and a separate `--basetemp="$TMPDIR/bt_<n>"` for each.
- 113 of 113 distinct importing files passed. 0 failed and 0 remain pending. Per-file commands and results are in `$TMPDIR/../adjacent-results.jsonl` and `$TMPDIR/../supplemental-results.jsonl`.
- Re-ran publication disclosure and protected replay calibration after restoring direct binding and older-tip compatibility. Both files passed.

## Offline corpus replay

- Ran `tools/replay_manuscript_gates.py --corpus <corpus> --scratch "$TMPDIR" --output <report>` at the base and passed `--compare <base-report>` at the candidate. The direct manifest selects a subset. A normalized manifest covered every verified run path, with re-attribution attempted on the rest.
- Replayed 69 of 83 corpus records. The remaining 14 lacked verified archive paths. 26 replayed records also lacked protected proof bundles.
- Newly blocked 0. Deliveries were 0 at base and 0 at candidate. No tracked gate count increased and no record changed status.
- No delivered record gained a sentence. Standalone projection on archived drafts found 0 admissible aim additions and 14 admissible timing-audit additions. 12 drafts with a primary aim lacked replayable fact authority.
- Replay artifacts are `$TMPDIR/../base-all.json`, `$TMPDIR/../candidate-complete.json` and `$TMPDIR/../replay-verification.json`. The full corpus requirement remains unmet.
