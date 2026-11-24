STATUS: STOP RC3m H1 planning archive unavailable and delivery acceptance pending

# C141 — Review of restored requirements

## Cause and repair

- Fixed-input replay reproduces the repair stop at `941c00217`, `924eb8a33`, and `80847cfcd`. M1 `a269b303e4d` skipped clause judgement whenever the statement supplied an exposure roster (`80847cfcd:src/easyicu/research_agent/planning/question_requirements.py:1253`). The host-restoration change `1aec2a2daba` reconstructed a blocking row from retry feedback, using only the prior uncovered clauses and omitting concepts and owners (`80847cfcd:src/easyicu/research_agent/orchestration/workflow.py:2249`). U36 `6877c6776a5` kept that fallback when an attestation could not carry forward. The replays place this defect before C130 and C136.
- E1's first plan lacked a registered coordinate for its prior statement. The revised plan read the needed concepts, but the old judge emitted an attestation without clause verdicts. Repair rejected that as a substitute for the prior host judgement and restored a new blocking row from the sparse feedback. DE1's first primary statement also included report commands that were already covered as a separate delivery row.
- `src/easyicu/research_agent/orchestration/workflow.py:1730`, `:1827` and `:2267` capture the original statement and run the recorded-requirement judge on the revised plan. The result retains clauses, concepts, and analysis roles. A fresh verified verdict can clear the repair stop, and a missing owner remains an approval stop.
- `src/easyicu/research_agent/planning/question_requirements.py:1812` binds occurrence and complementary-group reporting to the typed distribution and selected source owner, including registered official demos. `:2051` sends complete delivery clauses through the typed document contract on both routes. `src/easyicu/research_agent/contracts/product_files.py:184` accepts the ordinary “give” delivery command. The C136 diagnostic input guard remains at `src/easyicu/research_agent/planning/question_requirements.py:2751`.

## Archived planning replay

| Archive | Historical replay | C141 replay |
| --- | --- | --- |
| E1 RC3m | Initial judgement `not_covered`, revised judgement `attested`, repair adds stop at each requested historical tip | First draft remains uncovered where its coordinate lacks an owner. Revised clauses covered and repair clears. |
| DE1 RC3m | Initial primary statement uncovered, separate delivery covered. Repair adds stop at each historical tip. | Scientific and delivery clauses covered, including the embedded paper, PDF and references requests. |
| E3 RC3l | Uncovered at `941c00217`, covered after C130 | Covered with the bound source. |
| H1 RC3l | C130 resolves report and PH clauses and leaves the signed timing conflict | Same disposition. |
| H1 RC3m | The requested post-15:00 UTC archive was unavailable | The earlier pilot3 choice from the 13:00 UTC hour replays as intended for that plan. The second exposure has neither an input nor a typed analysis owner. |

- The earlier H1 card follows the exposure arrangement predicate and reproduces identically at all three historical tips and C141. To cover both exposures, the earlier plan would need an additional required model owning the second exposure or its unambiguous alias, with the same endpoint and a role matching its plan step. An explicit `needs_choice` still calls for a researcher decision. See `src/easyicu/research_agent/planning/question_requirements.py:2404` and `:2420`, and `src/easyicu/webserver/pi_copilot/plan_decisions.py:5215`. The later case cannot be ruled on from the earlier plan.
- The archived replays exercise planning review. They establish coverage of typed report owners and provide no assessment of DE1's database support or downstream document generation.
- [Aggregate planning replay](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_141/planning-final-tip.json) · [Earlier H1 predicate replay](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_141/H1-earlier-choice-aggregate.json)

## Verification

- Each new case fails by assertion in an isolated `80847cfcd` source copy and passes at the unit tip. Commands use `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD ~/easyicu_dev9/venv311/bin/python -m pytest -q <file> --basetemp="$TMPDIR/bt_<n>" --tb=no -p no:cacheprovider --show-capture=no -rN`, one file per command. The module graph runs with `-m ""`. `test_c12_question_abbreviations.py`, `test_s732c130_bound_question_coverage.py`, `test_s732c136_named_diagnostic_input.py`, U36, the product-file contract, governance, and dependency checks passed. Ruff passed. Kernel path membership equals the base at 578.

| New regression | Scratch mutation and failing assertion |
| --- | --- |
| Restored clauses with registered roles | Remove acceptance of a verified revised verdict. The covered disposition assertion fails. |
| Restored clauses with a missing role | Discard the restored statement metadata. The preserved-concepts assertion fails. |
| Compound report on family and outline | Disable independent delivery clause judgement. The covered disposition assertion fails on both routes. |
| Named diagnostic input | Inherit inputs from the diagnostic quote alone. The absent input's `not_covered` assertion fails. |
| Source-scoped occurrence and comparison | Remove the verified demo-source check. The unbound demo's `not_covered` assertion fails. |

- [Failing first](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_141/base-tests.log) · [Mutation assertions](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_141/mutation-results.json) · [Per-file tests](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_141/verified-tests.tsv)
- The adjacent sweep caught legacy exposure-statement and restore-helper compatibility issues. Both passed after correction. The CSV restart passed from the physical worktree path and C89 passed on recheck. The completed importer files passed, including the explicitly enabled slow integration files.
- `test_deliverable_acceptance.py` is still running. Its process has repeatedly waited on the shared filesystem journal. The full segmented suite remains the S2025 merge-batch gate.

## S2023 offline manuscript replay

- Ran `tools/replay_manuscript_gates.py` and `tools/calibrate_manuscript_replay.py` before and after against the copied `corpus83` manifest, with the supplied `--proof-root`, `--explain`, the calibration diagnostics path, and tip `--compare` against baseline. Both resolved 20 records rounded to the nearest ten. Coverage requires attributable archives and available proof bundles.
- Newly blocked manuscripts, new passes or drafts, lost deliveries, and changed blocking reasons were all absent. Per-record counts did not increase for `MANUSCRIPT_REGISTERED_LABEL_LEAK`, `MANUSCRIPT_PRIMARY_RESULT_COVERAGE_INCOMPLETE`, `MANUSCRIPT_UNVERIFIED_EVIDENCE`, or `MANUSCRIPT_METHOD_RECORD_CONTRADICTION`. [Replay comparison](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_141/artifacts/corpus/replay-record-comparison.json) · [Calibrated comparison](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_141/artifacts/corpus/calibration-record-comparison.json)
