STATUS: DONE

Updated the public `load_concepts` docstring only, including its `interval=None` entry. The concept metadata helpers and coverage page have no episode-window guidance to reconcile.

- **CORRECTED — Stay selection.** With `hadm_id`, candidates share the subject and hospital admission. The earliest `outtime >= charttime` wins, or the latest outtime if all precede the event. Equal outtimes use the lowest stay ID. `src/easyicu/datasource.py:5479–5480,5495–5503`.
- **VERIFIED — Missing `hadm_id`.** Candidate windows include 24 h on each side of the ICU stay. Source admission intervals containing charttime restrict eligibility. `src/easyicu/datasource.py:5365–5366,5489–5494,5504–5518`.
- **CORRECTED — Lookback.** The 168 h fallback is for attribution of missing-`hadm_id` rows outside all candidate windows to the earliest eligible later ICU admission, with stay ID breaking ties. The ordinary concept clip still applies. `src/easyicu/datasource.py:5367–5371,5520–5531`.
- **VERIFIED — Default clip.** Inclusive −24 h through LOS plus a fixed 24 h before binning. MIMIC uses recorded LOS first, then the stay's timestamps. With neither usable it applies a 366-day upper bound. `src/easyicu/utils/time_units.py:39–44`, `src/easyicu/concept/__init__.py:226–241,7065–7072,7119–7122`, `src/easyicu/utils/icu_window.py:174–188`, `src/easyicu/datasource.py:5595–5605`.
- **VERIFIED — Private override.** `_pre_admission_hours` is an internal phenotype lookback. `src/easyicu/concept/__init__.py:1450–1463`.
- **CORRECTED — ICU-only point labs.** Request one concept with `interval=None`, `aggregate=False`, and `r_compatible=False`. Filter unbinned `charttime` by `stay_id` from zero through that stay's LOS in hours. The default ricu-compatible merge can still bin times. `src/easyicu/concept/__init__.py:1937–1951,6746–6766,8203–8209,11168–11175`, `src/easyicu/utils/compat.py:753–764`.
- **CORRECTED — Alignment flag.** The base public API forwards `**kwargs` at `src/easyicu/api/concepts.py:1899–1913` to `src/easyicu/base.py:1025–1048` and `src/easyicu/concept/__init__.py:1852–1869`. `False` disables the episode clip in SQL and pandas. On the documented unbinned path it retains absolute timestamps and stay attribution. SQL binning still computes hours from ICU admission. `src/easyicu/concept/__init__.py:2149–2155,2364–2370,2975–2985,4494–4498,6746–6766`, `src/easyicu/datasource.py:5600–5605`.
- **VERIFIED — References.** `docs/extraction_changelog.md:44–53,2033–2059` and `docs/ricu_deviations.md:40` cover lab attribution, lookback, and clip details.

Failing-first and S2015 mutation proof are inapplicable to this docs-only change with no new or edited test. The base lacked the section. An AST comparison after removing the target docstring matched the base, and the kernel manifest contains 578 paths.

## Docstring diff

```diff
@@ -1160 +1160 @@ def load_concepts(
-            - None: 使用原始时间点（不对齐）
+            - None: 不指定分箱间隔（保留原始时间精度的方法见下文）
@@ -1203,0 +1204,19 @@ def load_concepts(
+    Stay attribution and time window
+    --------------------------------
+    MIMIC-IV labs with ``hadm_id`` roll within that admission to the earliest
+    ICU discharge at or after the lab time, or the latest if all are earlier.
+    Ties use the lowest stay ID. Without ``hadm_id``, the same rule considers
+    the subject's stays from 24 h before ICU admission through 24 h after
+    discharge, restricted to hospital admissions covering the lab time when
+    known. Outside all stay windows, use the earliest eligible ICU admission
+    up to 168 h later, subject to the same hospital admission restriction.
+    Before binning, the default clip is inclusive, from -24 h through ICU
+    length of stay plus a fixed 24 h. The pre-admission override is internal.
+    For ICU-only point labs, load one concept with ``interval=None``,
+    ``aggregate=False``, and ``r_compatible=False``. Per ``stay_id``, filter
+    ``charttime`` to zero through ICU length of stay in hours before binning.
+    On this unbinned path, adding ``align_to_admission=False`` retains source
+    timestamps and skips the concept clip. Stay attribution still applies.
+    See ``docs/extraction_changelog.md`` (ED lab attribution and pre-ICU
+    lookback) and ``docs/ricu_deviations.md`` (DEV-RICUC-05B).
+
```

## Checks

Each line lists individual invocations of `PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" ~/easyicu_dev9/venv311/bin/python -m pytest -q --tb=no --show-capture=no -p no:cacheprovider --basetemp="$TMPDIR/bt_<n>" <file>`.

- PASS `bt_1` `tests/core/test_database_profiles.py` (signature at line 304), `bt_2` `tests/core/test_api_module_ownership.py`
- PASS `bt_3` `tests/core/test_public_api_compat.py`, `bt_4` `tests/core/test_public_api_window_units.py`
- PASS `bt_5` `tests/core/test_api_cache.py`, `bt_6` `tests/core/test_public_api_concept_sweep_tool.py`
- PASS `bt_7` `tests/governance/test_repository_contract.py`, `bt_8` `tests/governance/test_static_architecture_policy.py`
- PASS `bt_9` `tests/governance/test_research_agent_module_graph.py` with `-m ""`, `bt_10` `tests/governance/test_repository_hygiene.py`
- PASS `bt_11` `tests/governance/test_arch_measure.py`, `bt_12` `tests/research_agent/authority/test_execution_kernel_identity.py`
- PASS `bt_13` `tests/research_agent/core/test_package_dependency_directions.py`
- PASS `ruff check --no-cache src tests`, `git diff --check`, and a scratch synthetic `load_concepts` call for both time modes.

Corpus replay was inapplicable because the change adds no gate. The full segmented suite is a merge-batch check. No patient data was read.
