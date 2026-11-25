STATUS: STOP required report diff is rejected by the held-out vocabulary guard

Moved `PROMPT_ONLY_PATTERNS` unchanged to `tests/support/pi_skills.py`; both consumers import it there. Swapped only the governance owner paths and removed the resolved `KNOWN_FAILURES.md` row. No product modules changed.

Evidence logs are in `/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_211b/`; each starts with the final commit. Counts are privacy-rounded or suppressed, so raw pytest summary lines cannot be published. The quoted final line is the actual process exit recorded by the wrapper.

- Failing-first: `baseline_probe.log`: `pytest exit: 1`; scratch base files reproduce the cross-test-import assertion.
- m1: `m1.log`: `pytest exit: 1`; adding a marker defeats `assert not violations` in `test_reviewed_vocabulary_has_no_source_access`.
- m2: `m2.log`: `pytest exit: 1`; restoring both old paths defeats `assert not unreviewed` in `test_only_reviewed_owners_reference_held_out_sources`.
- `test_held_out_sources_stay_closed.py`: `guard.log`, `pytest exit: 1`; the report path is detected by `assert not unreviewed`. The required verbatim diff in this tracked report contains the guarded marker.
- `test_test_organization.py`: `organization.log`, `pytest exit: 0`; the required exact pass count was verified inside the wrapper.
- `test_pm2_skills.py`: `pm2.log`, `pytest exit: 0`.
- `test_xr2_replication_skills.py`: `xr2.log`, `pytest exit: 0`.
- `test_u4_skill_triggers.py`: `u4.log`, `pytest exit: 0`.
- Scoped lint: `ruff.log`, `All checks passed!`.

Each test was run separately using `~/easyicu_dev9/venv311/bin/python -m pytest -q -p no:cacheprovider --basetemp=$TMPDIR/bt_final_<name> <file>`, with the requested `PYTHONPATH`, through `run_safe.py`. Mutation probes use isolated scratch copies. Scoped lint: `ruff check` on the changed Python files.

| NOTES | Result |
|---|---|
| (i) Plan first | `PLAN_LOC.md` in the private directory; no new contract tests or product lines. |
| (ii) Stop at threshold | The planned nonblank added-line threshold was reached; code was committed before verification. |
| (iii) Off-limits | No named off-limits surface changed. |
| (iv) Broad suite last | All specifically requested files were rerun after the report commit; whole-directory suites were prohibited by unit instructions. |

This is an owner-path relocation, not a new or tightened manuscript gate; corpus replay is not applicable. The full guard cannot pass with the required diff in this tracked report without changing the prohibited governance policy. Exact pytest counts and raw failure output were suppressed under the privacy prefix.

Full governance diff:
```diff
diff --git a/tests/governance/benchmark_vocabulary_only.tsv b/tests/governance/benchmark_vocabulary_only.tsv
index 97ca27aa2..64c002abd 100644
--- a/tests/governance/benchmark_vocabulary_only.tsv
+++ b/tests/governance/benchmark_vocabulary_only.tsv
@@ -12,6 +12,6 @@ ORDINARY_IO_NO_HO	src/easyicu/research_agent/reporting/supplement_inventory.py	{
 ORDINARY_IO_NO_HO	src/easyicu/research_agent/validity_signals.py	{"literals": {"has_heldout": 2}}
 VOCAB_ONLY	tests/evo/test_review_edits.py	{"literals": {"cohort_HO30": 1}}
 VOCAB_ONLY	tests/evo/test_runner.py	{"literals": {"HO30": 1}}
-VOCAB_ONLY	tests/pi_engine/test_pm2_skills.py	{"literals": {"(?<![A-Za-z0-9_])ho30(?![A-Za-z0-9_])": 1}}
+VOCAB_ONLY	tests/support/pi_skills.py	{"literals": {"(?<![A-Za-z0-9_])ho30(?![A-Za-z0-9_])": 1}}
 VOCAB_ONLY	tools/arch_baselines/execution_phase.json
 ORDINARY_IO_NO_HO	tools/verify_figure_presentation.py	{"literals": {"heldout": 2}}
diff --git a/tests/governance/test_held_out_sources_stay_closed.py b/tests/governance/test_held_out_sources_stay_closed.py
index fb527acfd..07d4fa99a 100644
--- a/tests/governance/test_held_out_sources_stay_closed.py
+++ b/tests/governance/test_held_out_sources_stay_closed.py
@@ -83,7 +83,7 @@ _EXPECTED_VOCABULARY = {
     "src/easyicu/research_agent/validity_signals.py": "ORDINARY_IO_NO_HO",
     "tests/evo/test_review_edits.py": "VOCAB_ONLY",
     "tests/evo/test_runner.py": "VOCAB_ONLY",
-    "tests/pi_engine/test_pm2_skills.py": "VOCAB_ONLY",
+    "tests/support/pi_skills.py": "VOCAB_ONLY",
     "tools/arch_baselines/execution_phase.json": "VOCAB_ONLY",
     "tools/verify_figure_presentation.py": "ORDINARY_IO_NO_HO",
 }
```
