# KNOWN_FAILURES

Supervisor rules (S2025/S2058/S2061): a merge batch counts as merged only when the FULL segmented suite is green, or every red test is listed here with its reason, owner unit and entry date. Entries only go down. This list is the RC3g candidate-image list (final tip below); RC3g is a candidate for pilot2 retest, not a release.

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

Not product defects: every row above is a baseline red at 91f95e9af or a server-environment denial. The two test-hygiene reds (test module size, Node argv harnesses) were fixed by C67 after the image was cut (test-only; the image code root is unchanged). The 34 webserver failures found by b105 (Copilot entry, routes, boundaries, stop cards; C17–C37 origin plus layout-only draft delivery from C40) were fixed by C63, C64 and C65 and are no longer listed.

## 运维备忘 / Ops memo
禁止 pkill/killall，只按记录的 PID 用 kill 结束进程（服务器上一律如此，即使确认只会命中自己的进程；supervisor S2083）。批量测试脚本在拆分文件清单后必须断言每块清单非空，否则 pytest 会无参数跑整仓。
