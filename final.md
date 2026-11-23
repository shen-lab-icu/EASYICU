STATUS: DONE

## Archived run

Pipeline filenames below refer to the staged run under `artifacts/m2g6rc3i/pipeline/`.
- `primary_performance` registered Brier in its performance output (`result_tables.json:9`, `:22`). The downstream `calibration_metrics` table also registered the same value (`:183`, `:193`, `:204`). The calibration step summary shown to the Writer was empty (`writer_evidence_digest.md:7`, `:10`).
- The saved Writer scaffold has an empty performance subsection (`manuscript_scaffold.md:142`). Host projection supplied the calibration sentence and correctly bound its Brier to the calibration table (`manuscript_scaffold_bound.blocked.md:172`, `:320`). The summary-only audit then rejected that attribution (`manifest.json:8410`). The available scaffold does not show an original Writer Brier citation.
- C72 recognized Brier. Its separate rebinder error came from the branch requiring a single replacement token and a single owner across the sentence (base `manuscript_post.py:2122`, archive `manifest.json:8366`). The receipt gives neither the sentence nor the token count, so the exact triggering clause is undetermined. The two Brier registrations agree at the archived precision.
- Results coverage independently lacks the repeated-split AUROC fact (`manuscript_quality_audit.json:21`). It is the headline loss reported in Results (`manuscript_audit_repair.json:29`, `:34`). The receipt also records an unbindable Discussion sentence (`:14`, `:20`). The short main Conclusion already consisted of an independent-validation caveat (`manuscript_scaffold.md:177`), explaining the separate section-length and interpretation findings (`manuscript_quality_audit.json:14`, `:30`).

## Changes

- `manuscript_post.py:2051` and `prediction_report_facts.py:191` resolve typed metrics at printed precision. They preserve valid attribution and prefer the planned primary owner, then the unique registering prediction step's verified product. An unresolved sentence can be replaced with a host fact from verified primary performance. The repair records an editorial finding and goes through STRICT binding.
- `write_phase.py:3041` repairs Writer prose before inserting host facts and records replacements in the audit appendix (`:2638`). `manuscript_claims.py:674` checks Brier footnote coordinates against verified product claims. `prediction_report_facts.py:416`, `write_phase.py:3274`, `readiness.py:1896`, `registered_report_inputs.py:324`, and `replay_manuscript_gates.py:904` use that authority in the live, report-only, readiness, and current replay paths.

## Tests and mutation proof

Each regression failed against the base source snapshot and passed on the fix. Regressions are synthetic. Each mutation below ran against the fixed test in a separate scratch source copy.

| Test in `test_c87_prediction_metric_ownership.py` | Removed guard | Failing assertion |
| --- | --- | --- |
| `test_rebind_selects_the_unique_planned_registering_step` | Plan membership, then verified product preference in a separate mutation | Corrected citation equals calibration table citation (`:89`) |
| `test_host_replaces_a_sentence_without_one_verified_citation[different_owners]` | Host replacement and, separately, audit note | Critique has no unsupported claims (`:117`) and the audit notes the replacement (`:124`), respectively |
| `test_host_replaces_a_sentence_without_one_verified_citation[ambiguous_owner]` | Host replacement and, separately, audit note | Critique has no unsupported claims (`:117`) and the audit notes the replacement (`:124`), respectively |
| `test_host_replaces_a_sentence_without_one_verified_citation[unregistered_value]` | Host replacement and, separately, audit note | Critique has no unsupported claims (`:117`) and the audit notes the replacement (`:124`), respectively |
| `test_table_registered_brier_passes_the_numeric_audit` | Exact verified footnote coordinate lookup | Critique has no unsupported claims (`:142`) |

- Test command per file used `~/easyicu_dev9/venv311/bin/python -m pytest <file> --basetemp="$TMPDIR/bt_<n>" -p no:cacheprovider -q --tb=short`, with `-m ""` for the module graph. See `$TMPDIR/run-targeted.py` for the runner and `$TMPDIR/targeted-status.txt` for per-file results. Failing-first, fixed, and mutation receipts are `$TMPDIR/pytest-first.txt`, `pytest-after.txt`, and `mutation-*.txt`.
- The adjacent `test_manuscript_required_section_refill.py` initially failed on the relocated audit notes assertion (`:257`). It passes with the replacement note. Receipts are `$TMPDIR/refill-current.txt` and `refill-final.txt`.
- Governance passed in `test_static_architecture_policy.py`, `test_research_agent_module_graph.py`, `test_repository_hygiene.py`, `test_arch_measure.py`, `test_package_dependency_directions.py`, and `test_execution_kernel_identity.py`.
- All adjacent files in the receipt passed, including `test_c72_prediction_metric_citation.py`, `test_prediction_manuscript_reporting.py`, `test_registered_report_inputs.py`, `test_replay_manuscript_gates.py`, and the writer-recovery and host-convergence files.
- Ruff ran with `ruff check --no-cache <touched Python files>`. Architecture comparison found no new import cycles. Both protected write-phase stages fit the cap with no growth over base.

## Offline replay

Copied the corpus list to `artifacts/corpus/corpus.json`. Ran `tools/calibrate_manuscript_replay.py --explain` at base and on the fix, with the supplied proof root and `--compare "$TMPDIR/cal-base.json"` on the latter. Calibration ran `tools/replay_manuscript_gates.py` offline.

| Replay comparison | Result |
| --- | --- |
| Resolved and gate-auditable coverage | 20 each, rounded. The comparison covers the subset selected and resolved by calibration. |
| Newly blocked | 0 |
| Newly passed or delivered as drafts | None. All matched outcomes agree, so deliveries are preserved. |
| Per-record emitted counts of `MANUSCRIPT_REGISTERED_LABEL_LEAK`, `MANUSCRIPT_PRIMARY_RESULT_COVERAGE_INCOMPLETE`, `MANUSCRIPT_UNVERIFIED_EVIDENCE`, and `MANUSCRIPT_METHOD_RECORD_CONTRADICTION` | Each code is unchanged for every matched record. |

The private per-record receipt is `$TMPDIR/corpus-per-record.json`. The separate live replay returns `replay_evidence_authority_unverified` (`$TMPDIR/live-after.json:12`), so the archived live delivery was not verified. The full segmented suite remains the merge-batch check.
