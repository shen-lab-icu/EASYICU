STATUS: STOP Remaining Writer-recovery and adjacent reporting failures

## Product changes

- `manuscript_audit_repair.py` restores verified dictionary-definition repair through a fresh STRICT bind (a, `64479883a`). In the older definition fixture, the original integrity stop became a verified watermarked draft. Its full-pass assertion still fails on editorial prose floors.
- `manuscript_audit_repair.py` preserves an original section-token authority stop after an unsuccessful host refill (a, `e00dc730e`).
- `authority/manuscript_method_facts.py` and `manuscript_post.py` scope supplementary number scanning to exact registered timing facts (a, `fecfbc92a`). Historical grouping binders and signed survival tests pass.
- `descriptive_report_facts.py` restores the cohort count to primary interval exposure facts and fills callout-only Cohort characteristics (a, `43fdac933`). Both affected cohort/reader-coordinate files pass, as does plan-owned result reporting.
- `manuscript_labels.py` resolves raw label placeholders against source descriptions and handles omitted descriptions (a/c, `1fac60f28` and `c8ed86572`). The affected C11 and C16 reader files pass.
- `write_phase.py` delegates final critique and receipt persistence to the existing `manuscript_state.py` leaf. The write-phase boundary passed after failing at the tip and the baseline. The change preserves the module and function-length ratchets.

## Failing first, fixture changes, and mutation proof

- `test_writer_authority_stop_after_refill.py` failed on the tip and passes on the branch. Removing section-token preservation makes the expected authority exception disappear. Disabling verified-definition retry restores the premature integrity stop.
- `test_a_limitation_the_plan_review_left_is_stated.py` (b, `d381f3bc6`; c, `fa5876a54`). Removing bound-audit failure propagation breaks the finding equality. Removing the registered review code breaks the code-set equality.
- `test_a_manuscript_states_the_population_it_analyzed.py` (b, `c77fa39a9`). Followed the extracted digest stage. Removing the widened digest's population argument breaks the keyword assertion.
- `test_a_misspelled_evidence_id_keeps_the_draft_repair.py` (b/c, `64479883a` and `4f2a6d572`). Supplied run-bound synthetic literature and complete prose. The verified label repair is an open item. Removing STRICT enforcement outside the stale sentence stops the draft before delivery.
- `test_delivered_manuscript_population_and_claims.py` (c, `5c2a12637`). Supplied the typed plan and step fields. Removing the registered grouping-label mismatch check breaks the expected exception message.
- `test_descriptive_question_coverage.py` (c, `5c2a12637` and `64479883a`). Supplied the typed plan and step fields. Removing coverage-to-critique blocking breaks the blocked-status assertion.
- `test_manuscript_required_section_refill.py` (c, `4f2a6d572`). Completed the positive Abstract using a registered metric. Disabling final audit completeness breaks the expected section-floor set.
- `test_post_binding_writer_recovery.py` (b/c, `64479883a` and `4f2a6d572`). Persisted a verified source and bound bytes in the export fixture and completed unrelated Abstract prose in targeted cases. Removing section routing breaks the attempt/critique assertions. Disabling reader-record versioning breaks the new-source assertion. Disabling numeric filtering causes an early STRICT stop. Suppressing stale-evidence feedback breaks the expected Writer call. Removing token preservation and exact numeric authority makes the expected authority exceptions disappear. Removing whole-draft regression rejection breaks the outside-section revalidation assertion. Each edited case passed its focused branch run and failed its scratch mutation.

## Commands and results

- Each command invoked one file with `~/easyicu_dev9/venv311/bin/python -m pytest FILE -p c46_safe_results -p no:cacheprovider -q --tb=no --basetemp="$TMPDIR/bt_PHASE_FILE"`. The runner used `PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD:$TMPDIR"` and selected offline synthetic tests with `-m 'not needs_real_data and not requires_corpus and not requires_docker and not requires_web_server'`.
- The seven named reporting files other than Writer recovery passed on the branch. The complete Writer-recovery file passed at `91f95e9af` and failed at `45b5c04b8`. The full branch run preceding the final fixture-only edits still failed. The targeted reruns of the edited cases passed. The baseline lacks `test_delivered_manuscript_population_and_claims.py` and `test_manuscript_required_section_refill.py`. The limitation, descriptive prose and write-phase files already had red cases there.
- The write-phase, editorial critique, architecture, and import graph files passed. Figure 2 versioned CI passed with the current roster and digest rebound in a scratch manifest. Integration must refresh the tracked digest after source changes.
- The initial adjacent sweep used the reporting files with overlapping direct product imports. Per-test evidence, classifications, introducing commits and mutations are in `$TMPDIR/c46_failure_matrix.tsv`. File exit statuses are in `$TMPDIR/c46_verification_summary.txt`.

## Open work

- Several Writer-recovery and adjacent cases are still open. The ledger identifies which are unclassified. The U40 mixed-failure case still stops on C40's numeric/result integrity classification before host cleanup. The fixture and delivery-policy cases need individual follow-up before merge.
- `tools/replay_manuscript_gates.py` is absent from this tree. Corpus deltas and delivery parity remain unmeasured. Replay the registered-timing binder, primary cohort projection, reader-label projection, the verified-definition retry, and typed authority termination once the tool is available.
