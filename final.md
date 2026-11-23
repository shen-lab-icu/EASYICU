STATUS: DONE

## Root cause

- The archived failure receipt records `writer_provider_failed` and `provider_budget` (diagnostics/research_pipeline_failure.json:2,12–13). The archived pipeline manifest records pending fallback literature, the dropped approved limitation, and the uncovered registered outcome (manifest.json:8586,8595,8624).
- C43 rebuilt the scaffold without the limitation the main Writer route had projected. It still called C31's editorial draft projection (manuscript_audit_repair.py:1596–1607). The limitation audit emitted an evidence error, which became `MANUSCRIPT_UNVERIFIED_EVIDENCE` at the C65 delivery boundary (write_phase.py:2842–2861,4492–4493 and archived manuscript_audit_repair.json:13,29–30).
- Keywords, the Statistical analysis slot, empty Limitations, declaration sections, and baseline-method coverage were editorial (archived manuscript_quality_audit.json:19–85 and manuscript_finding_classes.py:70–109). The separately recorded missing reviewed-outcome result had no repair fact in the finding and defaulted to integrity (plan_review_limitations.py:536–541 and manuscript_finding_classes.py:114,853–865). Its ordered secondary summary carried the verified continuous statistics (manifest.json:17305,17365).

## Changes

- `manuscript_host_convergence.py` and `write_phase.py` build and register the fallback with verified statistical method coordinates, approved scope limitations, and available administrative authority.
- `descriptive_report_facts.py` uses the continuous-result formatter for verified ordered secondary summaries and carries the owning source through the existing strict bind.
- `manuscript_draft_delivery.py` fills Keywords and declaration templates on eligible drafts, retains the typed items for each missing slot, and routes fallback integrity findings to the blocked-body receipt.
- `test_c80_writer_budget_fallback.py` exercises a synthetic provider-budget failure with a reviewed scope, a verified secondary outcome, and a tampered review.

## Failing first and mutation proof

| Test suffix | Base | Candidate | Scratch mutation and failing check |
| --- | --- | --- | --- |
| delivers_reviewed_scope_with_editorial_items | Delivery receipt assertion failed | Pass | Dropped approved limitations → integrity stop before receipt. Dropped declaration/Keywords template fill → Keywords assertion failed. Removed slot from deduplication → distinct Results slots assertion failed. |
| places_verified_ordered_secondary_outcome | Pending coverage assertion failed | Pass | Disabled ordered fact intake → typed requested-outcome stop before coverage assertion. Rejected absent optional units → reader-label error before delivery. |
| blocks_even_when_editorial_items_can_be_filled | Did not raise | Pass | Removed fallback integrity stop → `pytest.raises(ManuscriptIntegrityError)` failed. |

## Verification

- Used `~/easyicu_dev9/venv311/bin/python -m pytest FILE --basetemp="$TMPDIR/bt_<n>" -p no:cacheprovider -q` one file at a time with the prescribed `PYTHONPATH`. Used `-m ""` for the module graph.
- All owner, adjacent, and governance files passed. The governance and contract files covered architecture policy, module graph, repository hygiene, architecture measurement, package directions, and execution-kernel identity. [Per-file commands](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_80/tmp/c80-adjacent.sh) · [results](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_80/tmp/c80-adjacent-status.txt) · [final revision reruns](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_80/tmp/c80-exact-rerun-status.txt).
- `ruff check` passed on the touched product files and the new test. `git diff --check` passed. Full segmented-suite validation is a merge-batch check.
- [Final test baseline](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_80/tmp/c80-final-baseline-tests.log) · [candidate](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_80/tmp/c80-candidate-tests.log) · [mutation exits](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_80/tmp/c80-mutation-status.txt).

## Offline archive replay

Used `tools/calibrate_manuscript_replay.py` and `tools/replay_manuscript_gates.py` with `--corpus artifacts/corpus/corpus.json --proof-root "$PROOF_ROOT" --explain`, where `PROOF_ROOT` was the supplied `tmp_c50cal/proofs`. Both after-runs used `--compare` against their own pre-change reports. Calibration passed at the producing tips.

The 83-record catalog yielded 17 resolvable archived inputs and 17 completed gate outcomes. Replay limits, including `replay_llm_call_required`, are separate from blocking findings. The synthetic suite exercises the provider-budget route.

| Outcome | Before → After |
| --- | --- |
| `passed` | 0 → 0 |
| `draft_with_open_items` | 0 → 0 |
| `blocked` | 17 → 17 |
| `legacy_evidence_incompatible` | 0 → 0 |
| `replay_llm_call_required` | 0 → 0 |

Newly blocked, newly delivered, and newly drafted were all 0. No record changed outcome and no tracked finding count rose. [Per-record outcomes and counts](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_80/tmp/c80-replay-per-record.md) · [calibration comparison](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_80/tmp/c80-final-calibration.json) · [direct comparison](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_80/tmp/c80-final-replay.json).
