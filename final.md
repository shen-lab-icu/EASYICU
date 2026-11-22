STATUS: DONE

`tools/replay_manuscript_gates.py` screens and digest-verifies the saved Writer checkpoint against canonical and superseding Writer ledger records. It copies the corresponding immutable evidence when available. A bound-only attempt reports `writer_input: bound_fallback`. Rejected expanded claims from that attempt carry `replay_writer_scaffold_unavailable` with class `replay_limit`. Independent integrity findings retain their class.
`tools/replay_manuscript_repair.py` produces method diagnostics from the exact text and registered facts used by live sentence adjudication. The replay report projects evidence resolver failures as cited IDs and reason classes, without evidence paths or payloads.
`tests/research_agent/reporting/test_replay_saved_writer_scaffold.py` exercises the replay harness with synthetic archives and the production STRICT binder.

The live packet is written before the Writer runs (`src/easyicu/research_agent/reporting/write_phase.py:1991`). The raw checkpoint is saved after draft-time host placement, before binding (`write_phase.py:2382`), and registered as `manuscript_scaffold_raw` with `on_sha_change="new_id"` (`write_phase.py:2398`). Successful later repairs may update it (`write_phase.py:4445`). `ManuscriptDraftPacket` has no output digest (`src/easyicu/research_agent/schema.py:2589`). The provenance `manuscript_sha256` covers the bound manuscript (`write_phase.py:748`, `src/easyicu/research_agent/reporting/manuscript_provenance.py:787`). The saved claim-token checkpoint is the earliest recoverable starting point for live binding. Replay prefers the verified pipeline-root checkpoint and can use its ledger copy when the root file is absent.

### Failing-first and mutation checks

The new file failed on the base harness, passed on this branch, and each test failed at the listed assertion with its own guard removed in a private scratch copy. The source branch contains none of the mutations.

| Test | Guard removed | Failing assertion |
| --- | --- | --- |
| `test_bound_only_results_report_a_replay_limit` | Bound-only claim finding projection to a replay limit | Outcome must be `legacy_evidence_incompatible`. |
| `test_versioned_checkpoint_passes_strict_claim_authority` | Admission of superseding Writer ledger records | Writer input must be `registered_scaffold`. |
| `test_mismatched_checkpoint_is_never_admitted` | Writer root digest comparison | The scratch snapshot must contain no mismatching scaffold. |
| `test_method_contradiction_explains_registered_field` | Method contradiction diagnostics at production adjudication | `method_record_contradictions` must contain the Methods design field and sentence. |
| `test_unverified_evidence_explains_resolver_failure` | Projection of binder-reported citation failures | `unverified_evidence` must give the cited ID and `not_in_snapshot`. |

### Test commands and results

Each row passed via `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD PYTHONDONTWRITEBYTECODE=1 ~/easyicu_dev9/venv311/bin/python -m pytest -q -p no:cacheprovider --tb=no --basetemp="$TMPDIR/bt_<n>" <file>`, one file per invocation. The module-graph invocation also used `-m ""`.

| `<n>` | `<file>` | Result |
| --- | --- | --- |
| 10 | `tests/research_agent/reporting/test_replay_archive_authority.py` | PASS |
| 11 | `tests/research_agent/reporting/test_replay_current_tip_repairs.py` | PASS |
| 12 | `tests/research_agent/reporting/test_replay_legacy_cohort_flow.py` | PASS |
| 13 | `tests/research_agent/reporting/test_replay_manuscript_gates.py` | PASS |
| 14 | `tests/research_agent/reporting/test_replay_model_disclosure_and_reports.py` | PASS |
| 15 | `tests/research_agent/reporting/test_replay_protected_cohort_proofs.py` | PASS |
| 16 | `tests/research_agent/reporting/test_replay_registered_aggregates.py` | PASS |
| 17 | `tests/research_agent/reporting/test_replay_saved_writer_scaffold.py` | PASS |
| 20 | `tests/governance/test_static_architecture_policy.py` | PASS |
| 21 | `tests/governance/test_research_agent_module_graph.py` | PASS |
| 22 | `tests/governance/test_repository_hygiene.py` | PASS |
| 23 | `tests/governance/test_arch_measure.py` | PASS |
| 24 | `tests/research_agent/core/test_package_dependency_directions.py` | PASS |

`~/easyicu_dev9/venv311/bin/ruff check --no-cache tools/replay_manuscript_gates.py tools/replay_manuscript_repair.py tests/research_agent/reporting/test_replay_saved_writer_scaffold.py` and `git diff --check` passed.

### Lead corpus replay

Archived runs were outside this unit’s read authorization. Newly blocked manuscripts, delivery delta, and any further archive-specific snapshot omissions are unverified. The replay changes affect Writer checkpoint admission and bound-only claim-rejection reporting. The segmented suite remains a merge-batch check beyond the per-file runs above.

Set `S732_CORPUS`, `S732_PROOF_ROOT`, and `S732_BASE_REPLAY` to the lead’s saved corpus list, existing proof root, and current-tip baseline JSON. Run these commands from the merged checkout with private `TMPDIR`.

```sh
PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" PYTHONDONTWRITEBYTECODE=1 ~/easyicu_dev9/venv311/bin/python tools/replay_manuscript_gates.py --corpus "$S732_CORPUS" --proof-root "$S732_PROOF_ROOT" --scratch "$TMPDIR" --output "$TMPDIR/c59-replay.json" --compare "$S732_BASE_REPLAY" --explain
PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" PYTHONDONTWRITEBYTECODE=1 ~/easyicu_dev9/venv311/bin/python tools/calibrate_manuscript_replay.py --corpus "$S732_CORPUS" --proof-root "$S732_PROOF_ROOT" --scratch "$TMPDIR" --output "$TMPDIR/c59-calibrated.json" --compare "$S732_BASE_REPLAY" --diagnostics "$TMPDIR/c59-own-tip-diagnostics.json" --explain
```

- Each RC3 pass previously showing `MANUSCRIPT_UNSUPPORTED_RESULT_CLAIM` should clear that claim gate with a verified checkpoint. Delivery still depends on the remaining live audits and any required offline role.
- The RC3c method block should report the section, contradiction kind, and registered fields when the disputed sentence survives in the verified scaffold. The live classifier found a different method coordinate in the prose than the registered authority.
- The RC3 evidence block should report the failed citation IDs and resolver reason classes if reproduced. The live binder could not verify those citations against current evidence. The reason classes distinguish an absent file, inactive record, conflicted alias, and digest mismatch. The lead must verify whether any absent input is a harness omission.
