STATUS: STOP archived E2 manuscript delivery could not be verified

## Root cause
- `64479883a` typed STRICT prose refusal and Critic complaints as `MANUSCRIPT_UNSUPPORTED_RESULT_CLAIM` (`write_phase.py:2942` and `:678` at that commit). Its audit owner stopped before repair on typed reasons (`manuscript_audit_repair.py:1571`). `80ce01f33` admitted only recorded-definition and tentative-background cases (`:1507`, `:1625` at that commit). The RC3o repair receipt shows this code and no attempted repair.
- `49b1c5766` vetoed registered label leaks at delivery (`write_phase.py:4724` at that commit). `4f2a6d572` made unregistered reader codes blocking (`manuscript_labels.py:338`, `:354` at that commit). These commits are ancestors of `s732/rc3m_prep3`. C158's `a7dc7bc17` reused the Critic review and kept the veto (`write_phase.py:3341`, `:4624`). The archive proves the RC3o stop mechanism. It cannot establish what changed in the draft compared with RC3m.

## Changes
- `manuscript_audit_repair.py:1619`, `:1970`, `write_phase.py:2985`, and the Writer decision modules target exact rejected sentences using the existing budget. Result replacements select a registered claim. Reader-code rewrites can supply plain clinical prose. The host rebinds each candidate.
- `manuscript_labels.py:917` resolves registered terms first. `manuscript_draft_delivery.py:397` records removals with section, claim kind, original reason, and missing authority. The verified removal receipt follows the same scaffold on resume. `write_phase.py:3876` checks the saved Markdown and TeX bytes used for publication.
- Covered editable Writer prose codes are `MANUSCRIPT_UNSUPPORTED_RESULT_CLAIM`, `MANUSCRIPT_REGISTERED_LABEL_LEAK`, `MANUSCRIPT_UNREGISTERED_READER_CODE`, `MANUSCRIPT_NUMERIC_PROVENANCE_FAILED`, `MANUSCRIPT_CAUSAL_ASSOCIATIONAL_CLAIM`, and `MANUSCRIPT_CLINICAL_RECOMMENDATION`. Record contradictions, binding or authority failures, unverified citations, authority-bearing tokens, and exhibit-only label defects require reconciliation with their source or exhibit owner. They retain their integrity stops.
- `replay_manuscript_gates.py:1210` requires reconstructed bound prose to pass STRICT evidence enforcement before replay attempts repairs. No sealed or kernel member files changed.

## Tests and mutation proof
- Ran `PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" ~/easyicu_dev9/venv311/bin/python -m pytest -q --basetemp="$TMPDIR/bt_<file>" <test-file>` per file. C144, C158, C151/C151b/C152, audit repair, write phase, open-items delivery, adjacent importers, governance, kernel identity, package dependency directions and static frontend ownership passed. Module graph used `-m ""`. Results are in `$TMPDIR/c172_suite/final-status.tsv`. Ruff on changed Python files passed.
- Every case in `test_manuscript_text_integrity_recovery.py` failed against the base and passed after recovery. Base receipts are `$TMPDIR/c172_first.log` and `$TMPDIR/c172_first_labels.log`. The fallback tests compile a watermarked PDF, inspect its extracted text and check the audit appendix.

| New test case | Guard removed in scratch | Failure |
| --- | --- | --- |
| Writer drop | Apply drop decision | Exactly one targeted request assertion |
| Writer selects result | Insert selected claim token | Claim token in primary results assertion |
| Critic rejection | Route typed Critic finding to targeted repair | Delivery raises the unsupported-claim stop |
| Registered display label | Substitute the registered label | Display label in scaffold assertion |
| Unregistered code rephrase | Apply the approved replacement prose | Exactly one targeted request assertion |
| Unregistered code offline | Deterministically delete rejected span | Delivery raises the reader-code stop |
| Resume | Recover verified removal records | Removal notice in resumed draft assertion |
| Invalid decisions | Deterministically delete rejected span | Delivery raises the unsupported-claim stop |
| Invalid decisions | Enforce the targeted round limit | Targeted request limit assertion |
| Writer unavailable | Deterministically delete rejected span | Delivery raises the unsupported-claim stop |
| TeX injection | Compare persisted render bytes | Expected integrity exception is absent and injected number is present in PDF |

## Corpus replay
No newly blocked corpus manuscripts. Both delivery outcomes stayed flat. Counts follow S273 and changes compare exact private aggregates.

| Blocking code | Base | Current | Change |
| --- | --- | --- | --- |
| `MANUSCRIPT_REGISTERED_LABEL_LEAK` | suppressed | suppressed | flat |
| `analysis_validated_not_satisfied` | suppressed | suppressed | flat |
| `critique_unsupported_claims` | suppressed | suppressed | flat |
| `manuscript_critique_blocked` | suppressed | suppressed | flat |
| `manuscript_figures_projection_unverified` | suppressed | suppressed | flat |
| `manuscript_not_generated` | suppressed | suppressed | flat |
| `replay_protected_proof_missing` | 10 | 10 | flat |
| `research_pipeline_article_preview_delivery_unverified` | 10 | 10 | flat |
| `research_pipeline_manuscript_pdf_delivery_unverified` | 10 | 10 | flat |
| `research_pipeline_references_delivery_unverified` | 10 | 10 | flat |
| `strict_evidence_enforcement_failed` | suppressed | suppressed | flat |
| `untraced_numerics_present` | suppressed | suppressed | flat |

## Saved-run replay
`PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" ~/easyicu_dev9/venv311/bin/python tools/replay_manuscript_gates.py "${RUN:-artifacts/E2_rc3o}" --proof-root "$PROOF_ROOT" --scratch "$TMPDIR" --output "$TMPDIR/replay.json" --explain` audits RC3o or a lead-supplied E1/E3 archive.
RC3o is missing its selected evidence ledger and migration marker (`evidence_snapshot.py:687`). The older bundle lacks runnable authority, and its README-linked pilot replay reports missing protected proof and other integrity findings. I ran the replays without patient rows. Archived PDF delivery and rendered-claim verification remain unresolved.
