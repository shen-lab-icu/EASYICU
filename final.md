STATUS: DONE

Architecture: moved writer digest projection, progressive variable rosters, readiness review artifacts, figure side panels, and robustness variant audits into named sibling owners. Original modules retain the imports needed by callers. The size gate passes without raising its baseline.
Hygiene: the reporting parser accepts numeric text while the existing scalar owner rejects strings, so renamed the local function to describe its distinct contract. The hygiene gate passes.
Resource: the previous outbound-context change added a registered database display name to planner context, increasing planner prompt sizes; coder resources did not drift. This was intentional, so the current snapshot was refreshed with that reason; the historical ceilings remain unchanged and pass.
Graph: refreshed its snapshot only after verifying that module additions account for the reported regression, no old modules disappeared, legacy and dynamic imports remain intact, and there are no cycles. Rebound the permitted versioned source roster and digest.
Changed source: `agents/reporting.py`, `agents/writer_digest_projection.py`, `agents/progressive_planner.py`, `agents/progressive_variable_roster.py`, `reporting/readiness.py`, `reporting/readiness_review_artifacts.py`, `reporting/cohort_and_diagnostic_facts.py`, `figures/skill.py`, `figures/strata_missingness_panels.py`, `execution/runners/deterministic_robustness.py`, and `execution/runners/robustness_variant_audit.py` under `src/easyicu/research_agent/`.
Changed governance files: `tools/arch_baselines/research_agent_module_graph.json`, `tools/arch_baselines/research_agent_resource_context.current.json`, and `benchmarks/figure2_canonical9/figure2_paper_rubric_v4.json`.

Failing first: the requested architecture, hygiene, and resource test nodes each failed on the starting checkout; the private logs are `arch_before.log`, `hygiene_before.log`, and `resource_before.log`. They pass after the fixes. No new tests were added.

Commands below were run from the repository root with `TMPDIR` set to the specified private directory and `PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD"`. Each pytest invocation used `~/easyicu_dev9/venv311/bin/python -m pytest -q`, one listed file or node per command, and a distinct `--basetemp="$TMPDIR/bt_<name>"`.
- `tests/governance/test_arch_measure.py` — pass.
- `tests/governance/test_repository_hygiene.py` — pass.
- `tests/governance/test_research_agent_resource_baseline.py` — pass.
- `tests/governance/test_figure2_versioned_ci.py` — pass.
- `tests/research_agent/planning/test_reporting_prompt_budget.py` — pass.
- `tests/research_agent/planning/test_progressive_planner_v2.py` — pass.
- `tests/research_agent/planning/test_progressive_planner_checkpoints.py` — pass.
- `tests/research_agent/integration/test_pipeline_report_claim_ledger.py` — pass.
- `tests/research_agent/figures/test_typed_distribution_panels.py` — pass.
- `tests/research_agent/core/test_deterministic_robustness_preflight.py` — pass.
- `tests/research_agent/core/test_robustness_variant_equal_to_primary.py` — pass.
- `tests/research_agent/execution/test_ipw_missing_robustness_replay.py` — pass.
- `tests/research_agent/reporting/test_a_cohort_characteristics_keeps_its_own_facts.py` — pass.
- `python tools/research_agent_module_graph.py --diff tools/arch_baselines/research_agent_module_graph.json` — pass, no cycles.
- `python tools/research_agent_resource_baseline.py --verify-current tools/arch_baselines/research_agent_resource_context.current.json` — pass via the resource governance test.
- `git diff --check` — pass.

Limitation: the inherited `TMPDIR` initially pointed to a different workspace data directory. The first attempted test logs were written there, then removed; the tests were rerun with the designated private directory. No system temporary directory was used.
