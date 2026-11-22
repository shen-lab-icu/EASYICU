STATUS: DONE

## Changes

- `tools/replay_manuscript_gates.py` admits registered step-owned TXT/JSON logs at their immutable evidence paths. The prior allowlist excluded TXT. Snapshot admission verifies SHA-256 and byte length and screens row-marked names, text headers and JSON fields. The writer verifies the copied file and the envelope byte size without a log sidecar. See `tools/replay_manuscript_gates.py:230` and `src/easyicu/research_agent/audits/envelope_consumers.py:181`.
- Replay now retains the registered continuous and prediction aggregate tables used by strict numeric binding, and reads the digest-verified preplan or Writer literature bundle. The existing snapshot covers step summaries, typed plan/context sources and cohort-flow tables. The binder recomputes claims before the quality audit extracts bound literals. See `tools/replay_manuscript_gates.py:426`, `:476`, `:703` and `src/easyicu/research_agent/reporting/descriptive_report_facts.py:1656`.
- `tools/calibrate_manuscript_replay.py` forwards `--explain` to own-tip and current-tip replay. Private JSON reports exception classes, registered evidence/product names and roles, and rounded or suppressed section counts. Diagnostics can associate a failed rebind with a host-added footnote. The Writer adds deferred source-population counts after binding, so this is another path the lead can check if the archive still blocks. See `tools/replay_manuscript_gates.py:654` and `src/easyicu/research_agent/reporting/write_phase.py:3475`.
- `tests/research_agent/reporting/test_replay_registered_aggregates.py` adds synthetic contracts. The replay harness is the only implementation scope.

## Verification

Each new case failed with the base replay module loaded from a scratch copy, then passed with this branch. Mutation checks used the same test file and scratch module copies. Each named case below failed again with the listed guard removed.

| Test case | Removed check or behavior | Failed assertion |
| --- | --- | --- |
| `step_log_is_copied_at_its_verified_evidence_path[text]` | Registered log admission | Writer envelope verifies the immutable path |
| `step_log_is_copied_at_its_verified_evidence_path[json]` | Registered log admission | Writer envelope verifies the immutable path |
| `step_log_digest_mismatch_refuses_snapshot` | Registered digest comparison | Snapshot raises the digest-mismatch error |
| `step_log_without_registered_digest_is_refused_before_open` | Required digest format | Snapshot raises the digest-missing error |
| `step_log_with_inconsistent_read_size_is_refused` | Byte-length comparison | Snapshot raises the size-mismatch error |
| `log_candidates_require_safe_names_step_role_and_registration[row-name]` | Row-marked filename check | Rejected file is absent from the snapshot |
| `log_candidates_require_safe_names_step_role_and_registration[wrong-kind]` | Registered `log` kind | Rejected file is absent from the snapshot |
| `log_candidates_require_safe_names_step_role_and_registration[no-step]` | Step ownership check | Rejected file is absent from the snapshot |
| `log_candidates_require_safe_names_step_role_and_registration[wrong-pattern]` | Canonical step artifact pattern | Rejected file is absent from the snapshot |
| `step_log_with_row_marked_fields_is_refused[text-header]` | Log field screening | Snapshot raises the unsafe-file error |
| `step_log_with_row_marked_fields_is_refused[nested-json-field]` | Log field screening | Snapshot raises the unsafe-file error |
| `aggregate_table_keeps_the_live_numeric_binding[prediction]` | Numeric-table admission | Replay binding equals the live binding without blocker codes |
| `aggregate_table_keeps_the_live_numeric_binding[continuous]` | Numeric-table admission | Replay binding equals the live binding without blocker codes |
| `replay_uses_registered_writer_literature` | Writer-bundle fallback | No untraced-numeric blocker for the cited publication year |
| `replay_refuses_tampered_registered_preplan_literature` | Registered digest comparison | Snapshot raises the digest-mismatch error |
| `explain_reports_typed_binding_failure_with_suppressed_section_count[binder-footnote]` | Typed numeric failure explanation | Exception, source and suppressed section count are present |
| `explain_reports_typed_binding_failure_with_suppressed_section_count[host-footnote]` | Typed numeric failure explanation | Exception, source and suppressed section count are present |

Test command per file was `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD PYTHONDONTWRITEBYTECODE=1 ~/easyicu_dev9/venv311/bin/python -m pytest <file> -q -p no:cacheprovider --basetemp="$TMPDIR/bt_<n>"`.

- `tests/research_agent/reporting/` passed `test_replay_registered_aggregates.py`, `test_replay_legacy_cohort_flow.py`, `test_replay_protected_cohort_proofs.py`, `test_replay_archive_authority.py` and `test_replay_manuscript_gates.py`.
- `tests/governance/` passed `test_static_architecture_policy.py`, `test_research_agent_module_graph.py` with `-m ''`, `test_shared_owners_carry_no_benchmark_answers.py` and `test_repository_hygiene.py`.
- `ruff check --no-cache src tests tools/replay_manuscript_gates.py tools/calibrate_manuscript_replay.py` and `git diff --check` passed. `ruff check --no-cache .` reports pre-existing findings in `scripts/` and `tools/formal/memgate.py`.
- Synthetic `tools/replay_manuscript_gates.py --explain` CLI smoke passed and verified private report permissions.

## Lead verification

Archived corpus replay, newly blocked manuscripts versus base, delivery delta, and the full segmented suite remain lead checks under this unit's synthetic-only and named-file constraints. The particular archived numeric failure remains unconfirmed. The changed replay checks are registered aggregate admission, digest/length/row-marker screening, and registered literature selection.

For same-tip diagnostics run `tools/calibrate_manuscript_replay.py --corpus <manifest> --proof-root <existing-proofs> --scratch <private-dir> --output <baseline> --diagnostics <private-json> --explain` with the unit Python environment. For the corpus delta use `tools/replay_manuscript_gates.py --corpus <manifest> --proof-root <existing-proofs> --scratch <private-dir> --output <current-json> --compare <base-json> --explain`.
