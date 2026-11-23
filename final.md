STATUS: DONE

## Changes

- `tools/replay_gate_code_diff.py` compares per-record code sets across ordered replay JSONs and attributes each record/code/direction to its first transition. Suspects use path hashes only.
- `docs/release_checklist.md:88` limits archived replay to saved prose gates and requires candidate-image end-to-end runs for delivery evidence.
- `tests/research_agent/reporting/test_replay_gate_code_diff.py` covers transitions, classification, exit status, attribution, and invalid inputs.

## Offline replay

- Replayed all 19 points from `e91fb89b427` through `869fda9e7fa` using their own `tools/replay_manuscript_gates.py --corpus "$WORK/corpus_selection.json" --scratch "$WORK/scratch" --output <commit.json>`. C95 and C101 have separate first-parent merges. C84 has no first-parent merge in this range.
- All 83 records were blocked at every point. The manifest supplied 69 attributed paths. Explicit missing inputs represent the 8 uncertain and 6 unattributed records. Newly blocked 0, newly delivered 0. The archives leave delivery unverified.
- Private `$WORK` is `/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_104/gate-code-chain.SyeoJfsr`. The chain and comparison inputs are `attribution.tsv` and `ordered-replays/`. Run `bash "$WORK/diff-chain.sh" > "$WORK/gate-code-diff.md"` from the worktree. Exit 1.

| Code | Class | Change | Records | Commit | Unit |
| --- | --- | --- | ---: | --- | --- |
| MANUSCRIPT_EMPTY_SENSITIVITY_CROSS_REFERENCE | integrity | appeared | 1 | b5f15868a58 | C96 |
| MANUSCRIPT_EMPTY_SENSITIVITY_CROSS_REFERENCE | integrity | disappeared | 5 | b5f15868a58 | C96 |

### Suspects

- b5f15868a58 (C96), appeared integrity MANUSCRIPT_EMPTY_SENSITIVITY_CROSS_REFERENCE: 81718c1fe980348d6ebfa185cb1b419d10a42f53479594f5a5604935baed7a91

Every disappearance mapped to its merge unit. C96 now matches explicit complete-case result references when complete-case Results are absent or unestimable. Review the appearance on the candidate image (`reporting/manuscript_quality.py:1771`).

## Archive assessment

- The plan, approval, authority ledger, and manifest coexist in 42 attributed archive roots. Replay could verify the complete delivery chain in zero records.
- Planning persists `analysis_plan.json` and Plan Lifecycle persists `approved_executable_plan_revision_*.json` during eligible runs (`pipeline.py:2884`, `authority/plan_lifecycle.py:636`).
- EvidenceStore commits `evidence/evidence_authority.json` plus its selectors (`authority/evidence_store.py:1393`). Execute and Finalize persist step receipts in the `per_step_records` of `manifest_partial.json` and `manifest.json` (`execution/phase_support.py:1028`, `orchestration/finalize.py:1320`).
- Include aggregate Writer inputs and the existing host receipt where applicable (`reporting/host_delivery_receipt.py:36`). The separate protected-product proof builder emits digest and footer receipts (`tools/build_replay_cohort_proofs.py:85`). Capture these at archive time where required.
- Keep allowlisted aggregate products and digest-bound metadata. Exclude rows and patient/stay identifiers, round surfaced patient counts to 10, and suppress counts below 10. Core metadata is roughly 2–7 MB/run based on archive file sizes, before aggregate products and proofs.
- Yes for 0.1.6. Capture a coherent, verified archive bundle at run completion and use it to replay the delivery decision offline. Candidate-image end-to-end runs still establish release delivery.

## Verification

Each file ran separately with `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD ~/easyicu_dev9/venv311/bin/python -m pytest <file> -q --tb=line -p no:cacheprovider --basetemp=$TMPDIR/bt_<n>`.

- `tests/research_agent/reporting/test_replay_gate_code_diff.py` (1, 13) — 7 failed first with `ModuleNotFoundError`, then 7 passed.
- `tests/research_agent/reporting/test_replay_manuscript_gates.py` (3) — 5 passed.
- `tests/governance/test_static_architecture_policy.py` (4) — 2 passed.
- `tests/governance/test_repository_hygiene.py` (5, 14) — 5 passed.
- `~/easyicu_dev9/venv311/bin/ruff check --no-cache src tests tools/replay_gate_code_diff.py` passed. The additional whole-tree check reported 17 existing errors in unchanged scripts/tools. Unit verification used the named files. The full segmented suite remains a merge-batch check.

Mutation proof. Each named test ran separately against its own uncommitted scratch copy and failed at the assertion shown (`$WORK/mutation/*.log`).

- `test_code_moving_between_records_appears_and_disappears` — remove the disappearance set difference. The expected table row is missing (`:41`).
- `test_each_record_direction_is_attributed_to_its_first_change` — remove the previously seen record filter. The later appearance count is inflated (`:56`).
- `test_integrity_appearance_exits_one_and_lists_opaque_id` — remove the integrity exit flag. Expected 1, got 0 (`:66`).
- `test_editorial_only_change_exits_zero` — remove the integrity-class requirement. Expected 0, got 1 (`:77`).
- `test_unattributed_disappearance_lists_opaque_id` — remove the unmapped-unit suspect entry. The expected opaque ID is absent (`:85`).
- `test_mismatched_corpora_fail_closed` — remove corpus equality validation and allow missing records. Expected 2, got 0 (`:92`).
- `test_nonopaque_record_id_is_rejected_without_echo` — remove path-hash validation. Expected 2, got 1 (`:102`).
