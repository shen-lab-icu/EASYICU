# KNOWN_FAILURES

Supervisor rules (S2025/S2058/S2061): a merge batch counts as merged only when the FULL segmented suite is green, or every red test is listed here with its reason, owner unit and entry date. Entries only go down. This list is the RC3l candidate-image list (0.1.5 final merge candidate `941c00217`, image `dev9-941c00217-20261124p015r`; C123/C124/C126/C127/C128 on 19cc25dba). RC3l is a candidate for the Dev9 full retest, not a release. On 941c00217 the ordered tests/core runs (C127 core_a/core_b) and the affected-segment pass (21 files, all green) show no red outside the rows below; no row was added for 0.1.5 merges.

Final tip: the commit that carries this file. Segments run on `20b6af0e3` (b105) and the fixes merged after it (C62–C66, listed in `outputs/rc3g_note_20261122.md`). Full suite status: figures_gates, reporting, planning, skill_packages, providers (after C62), governance_core (after C66) and the affected `tests/core` subset were run; the webserver segment is re-running on `b713695a4` (b106) and the four full `tests/core` chunks (b105m) run in the background — any new failure from them goes to RC3h.

| Test | Reason / evidence | Impact area | Origin range | Owner | Entered |
|---|---|---|---|---|---|
| `tests/governance/test_release_archive_contract.py::test_release_archives_preserve_reviewer_contract_and_package_data` | server only: isolated source build cannot resolve `setuptools` offline; passes on the Mac at the tip | release packaging check (environment) | environment | none | 2026-11-22 |
| `tests/research_agent/providers/test_candidate_outcome_literature.py::test_unresolved_care_unit_origin_blocks_icu_materialization_only` | `TimeWindow.anchor` rejects `unresolved`; red at 91f95e9af and RC3f | literature candidate outcome test | baseline | none | 2026-11-22 |
| `tests/core/test_scripted_desktop_acceptance.py` (3 tests) | red at 91f95e9af and RC3f on the Mac | desktop scripted acceptance | baseline | none | 2026-11-22 |
| `tests/core/test_sparse_source_exports.py::test_populated_source_keeps_antibiotic_owned_infection_times[2,8]` | red at 91f95e9af and RC3f on the Mac | sparse-source export test | baseline | none | 2026-11-22 |
| `tests/core/test_mimic_demo_extraction.py` (42), `tests/core/test_module_labs_stay_in_the_icu_window.py` (2), `tests/core/test_mimic_iii_demo_local.py`, `tests/core/test_windows_laptop_acceptance_synthetic.py` | server read guard `D14_METAVISION_TABLES` denies creating synthetic MetaVision CSV fixtures (or needs a local archive); all pass or skip on the Mac at the tip | none (server environment) | environment | none | 2026-11-22 |
| `tests/core/test_r13_formal_dict_overlay.py` (12 setup errors + 1), `tests/core/test_r13_formal_publication_entries.py::test_required_layout_wrapper_refuses_before_cmp_json_or_copy_and_allows_work_root[direct,linked,provenance]` | formal-harness tests need `CLAIMED_SHA` / `RUN_WW3_GRUN` and GNU `timeout`, which only the r13 formal launcher sets; red on the server (b109) and on the Mac; test files and their sources unchanged since RC3f `40f175707` | r13 formal publication harness (not the product path) | baseline (environment) | none | 2026-11-23 |
| `tests/core/test_memory_evidence_runner.py::test_memory_evidence_runner_records_success` | server only: process-tree RSS reads 0.0 under the systemd scope; passes on the Mac; unchanged since RC3f | memory evidence runner test | server environment | none | 2026-11-23 |
| `tests/webserver/test_windows_laptop_acceptance_http.py::test_synthetic_laptop_acceptance_over_http[False,True]` | same read-guard denial of the synthetic MetaVision source at both bounds; both variants pass a scratch run that omits that source | Windows laptop acceptance (environment) | environment | none | 2026-11-22 |
| `tests/core/test_s732sup4_pinned_thesis_support.py` (52 off-server) | needs the frozen hourly contract (pinned SHA-256 `e937d67b…`), which exists only on the server; since C105 its location comes from `EASYICU_HOURLY_CONTRACT_PATH` (no home default), and server suite scripts export it; red on the Mac before and after C105 | thesis-support pinned path (environment) | environment | none | 2026-11-23 |
| `tests/governance/test_figure2_versioned_ci.py::test_current_manifest_is_engineering_only_and_covers_delegated_owners`; `tests/benchmarks/figure2_canonical9/`, 212 tests that already fail at the round base (`evaluator/` and `successor_v4/` `test_scoring.py` 45+45, `test_scoring_inputs.py` 39+39, `test_bench_sealer.py` 21+21, `test_paper_rubric_v3.py` 1, `test_paper_rubric_v4.py` 1) | The sealed Figure 2 v4 binding is held unchanged for 0.1.5 (supervisor S2264), and the product tree it covers changed on purpose. S2312 conditions:<br>(i) All 212 fail identically at `e91fb89b4`.<br>(ii) Every one fails because the manifest refuses to load, with no other cause. At the base: 210 "scorer tree digest mismatch" and 2 binds-current-tree digest asserts. At the tip the same tests report "core membership drifted" (checked before the digest) or the digest mismatch.<br>(iii) Recheck when the hold lifts (0.1.6 rebind), together with the next row.<br>Reproduce on each tree: `PYTHONPATH=src:. python -m pytest -q -rfE -m "" -p no:cacheprovider tests/benchmarks/figure2_canonical9`. Evidence: `outputs/figure2_bench_base_vs_tip_20261123.txt`. Details: "Figure 2 v4 binding hold" below. | Figure 2 benchmark engineering manifest (governance; not the product path) | `ff36bace2` (C70) digest | rebind planned for 0.1.6 | 2026-11-23 |
| `tests/benchmarks/figure2_canonical9/successor_v4/test_paper_rubric_v4.py`, 10 tests that pass at `e91fb89b4` and fail at the tip (node IDs in the evidence file) | **Introduced this round** (supervisor S2319).<br>(1) Cause: C99 `ca56920f1` added `src/easyicu/research_agent/reporting/manuscript_answer_coverage.py`. Membership is every `.py` under `src/easyicu`, so the computed membership is 1,621 files against 1,620 declared. S2264 forbids a rebind, so the manifest refuses to load with "core membership drifted".<br>(2) Isolation proof in a scratch copy: removing only that one path from the computed membership gives 10 passed. With no patch: 10 failed. Removing a different path as a control: 10 failed. The digest check was not bypassed. Command, plugin and logs: `outputs/figure2_iso_20261123/`.<br>(3) Effect on scoring output: none. The 38 scorer modules load 536 easyicu modules and do not include this file or `write_phase`. No scorer source refers to it. C119's 7 output files are sha256-identical across C99 on the 4 synthetic cases.<br>(4) Recheck together with the row above when the hold lifts. | Figure 2 benchmark engineering manifest (governance; not the product path) | `ca56920f1` (C99) membership | rebind planned for 0.1.6 | 2026-11-23 |

Not product defects: every row above is a baseline red at 91f95e9af or a server-environment denial. The two test-hygiene reds (test module size, Node argv harnesses) were fixed by C67 after the image was cut (test-only; the image code root is unchanged). The 34 webserver failures found by b105 (Copilot entry, routes, boundaries, stop cards; C17–C37 origin plus layout-only draft delivery from C40) were fixed by C63, C64 and C65 and are no longer listed.

The Figure 2 row is the one exception: it is a deliberate governance hold, not a baseline or environment red.

### Figure 2 v4 binding hold (supervisor S2264, 2026-11-23)

The v4 manifest under `benchmarks/figure2_canonical9/successor_v4/` is sealed. It records a scorer-tree digest and a core-membership list. Both no longer match the current tree, and the binding is deliberately left unchanged in 0.1.5.

**Digests and drift**
- Declared digest: `80115fda1473602ac95dfee551f788977e7ff642060ec3658bfb8c0244c96dc1`.
- Current tree digest at `de31ce40f`: `f4fa4e097c440503ae426400da825330c7a664736749248723d2acd3b1874751`.
- Last bind: `eb6e409a6`. First digest mismatch: `ff36bace2` (C70). Its only byte changes at that boundary are `webserver/target_trial_proposal.py` and `webserver/target_trial_setup.py`.
- First membership drift: `ca56920f1` (C99). One member was added, `src/easyicu/research_agent/reporting/manuscript_answer_coverage.py`, and none was removed. Membership (`current_core_files`) is every `.py` file under `src/easyicu` plus packaged JSON and benchmark files. It is not an import closure. The file becomes a member because it exists. The Figure 2 scorer modules do not import it.

**What changed and what did not**
- The product behaviour changed on purpose. C70 changed Copilot target-trial proposals. C99 added Abstract/Conclusion primary-aim coverage and timing-audit disclosure. Later manuscript and plan input units changed the product tree as well. C113's move into `manuscript_surface` is pure code motion and added no member.
- The scorer itself and the grading modules are byte-identical to the last bind.

**Scorer-output comparison (C119)**
- Inputs: the checked-in v4 synthetic reference cases only, four of them. The full canonical benchmark inputs are not in the tree.
- Method: scratch trees built with `git archive` at `eb6e409a6` and `de31ce40f`, reading the same frozen inputs. The fixture tree fingerprint was `ae097d8b…` before and after.
- At the final tip, the scratch driver bypassed exactly two comparisons:
  - the membership comparison (`paper_rubric_v4.py:143`, `current_core_files`);
  - the digest comparison (`paper_rubric_v4.py:259`, `scorer_tree_sha256`).

  Every other manifest, protocol, run and receipt check ran normally.
- Result: all 7 output files have the same sha256.

| Output file | `eb6e409a6` and `de31ce40f` (same sha256) |
|---|---|
| accepted_safety.attempt.json | `be2a7c290d430522d3303e23b19758c510279da40fc67a50749328c6bab035e1` |
| accepted_safety.scorecard.json | `9216a4ecca95aeea10f814d2d4030d25bc53c088ff41b8578da7035e7c694c93` |
| adverse_safety.attempt.json | `8bdaa97a792c9a57944a4ff724ce8c658a426a80166e7e3c59f960bf35e6f2d6` |
| adverse_safety.scorecard.json | `ebab774349c8bcba6ab62387951fa139dd6ab148dfe620db86b8df83acfe4bf6` |
| empty_plan.attempt.json | `c75ae0873303151406a56bc01bcf35ae6506833955a486c0d79dd3de3b2a153f` |
| empty_plan.scorecard.json | `110fd1c9492d6eb953e202affe3a55253067069a317fe9117959b7b562670c9e` |
| missing_receipt.attempt.json | `89b908b7e81cc30a83f545bcb6bbbd5dcf671050ebf88e0cb303be6e2853feaa` |

This is not a claim of verified equivalence. It covers four synthetic cases, and the membership change is new behaviour, not motion.

**0.1.6 plan.** A rebind is a planned manifest refresh. It needs:
- each new member explained;
- the before/after output comparison redone on the full canonical benchmark inputs;
- supervisor approval before any sealed file changes.

Until then, no unit may change the binding files or the manifest.

## 运维备忘 / Ops memo
禁止 pkill/killall，只按记录的 PID 用 kill 结束进程（服务器上一律如此，即使确认只会命中自己的进程；supervisor S2083）。批量测试脚本在拆分文件清单后必须断言每块清单非空，否则 pytest 会无参数跑整仓。
