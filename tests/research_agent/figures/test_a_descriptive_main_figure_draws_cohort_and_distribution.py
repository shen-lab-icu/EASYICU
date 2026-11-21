"""The two-table descriptive main figure carries the cohort ledger and the distribution (0.1.5)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from easyicu.research_agent.contracts.figure_plan import (
    DESCRIPTIVE_COHORT_DISTRIBUTION_COMPOSITE_INPUTS as INPUTS,
)
from easyicu.research_agent.execution.figure_plan_binding import (
    validate_step_planned_figure_contract_binding,
)
from easyicu.research_agent.execution.runners.composite_descriptive_figure_executor import (
    composite_descriptive_figure_executor_owns_step,
    run_composite_descriptive_figure,
)
from easyicu.research_agent.execution.runners.selection import select_standard_executor
from easyicu.research_agent.planning.figure_plan_shaping import bind_deterministic_figure_panels
from easyicu.research_agent.planning.figure_strategy import _role_matches_panel
from easyicu.research_agent.schema import AnalysisPlan, AnalysisStep

FLOW = pd.DataFrame({"concept_id": ["adult_stays", "first_stay"], "n_remaining": [140, 120]})
DISTRIBUTION = pd.DataFrame({
    "row_role": ["exposure_level", "exposure_level", "overall"],
    "exposure_level": [0, 1, -1],
    "n_rows": [80, 40, 120],
    "exposure_denominator": [120, 120, 120],
    "exposure_pct": [66.66666666666667, 33.333333333333336, 100.0],
    "outcome_events": [8, 12, 20],
    "outcome_denominator": [80, 40, 120],
    "outcome_rate_pct": [10.0, 30.0, 16.666666666666668],
})


def _step() -> AnalysisStep:
    return AnalysisStep(
        step_id="05_descriptive_context_figure", planned_analysis_role="auxiliary",
        intent="Render the cohort ledger beside the distribution.", method="visualization",
        inputs=list(INPUTS), expected_outputs=["figure:descriptive_context"],
        input_consumption_contracts=[{"input_key": key, "mode": "all_rows"} for key in INPUTS],
    )


def _bindings(tmp_path: Path, frames: dict[str, pd.DataFrame]) -> dict[str, object]:
    bindings = {}
    for key, frame in frames.items():
        product = key.partition(":")[2]
        path = tmp_path / f"{product}.csv"
        frame.to_csv(path, index=False)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        bindings[key] = {
            "declared_kind": "table", "evidence_kind": "table", "product": product,
            "relative_path": path.name, "sha256": digest, "evidence_id": f"evidence_{product}",
            "product_contract": {"columns": list(frame.columns), "row_count": len(frame)},
            "consumption_contract": {"input_key": key, "mode": "all_rows", "artifact_sha256": digest},
            "identity_row": {"input_key": key, "declared_kind": "table", "product": product,
                             "evidence_id": f"evidence_{product}", "sha256": digest},
        }
    return bindings


def _render(tmp_path: Path):
    step = _step()
    plan = AnalysisPlan(research_question="Describe the cohort.", steps=[step])
    shaped = bind_deterministic_figure_panels(plan=plan)[0].steps[0]
    bindings = _bindings(tmp_path, {INPUTS[0]: FLOW, INPUTS[1]: DISTRIBUTION})
    out_dir = tmp_path / "outputs"
    summary = run_composite_descriptive_figure(
        out_dir=out_dir, run_dir=tmp_path,
        resolved_inputs={"step_id": step.step_id, "inputs": bindings},
        step_id=step.step_id, figure_product="descriptive_context", input_keys=INPUTS,
    )
    return step, shaped, bindings, out_dir, summary


def test_the_two_tables_select_the_host_renderer(tmp_path: Path) -> None:
    step = _step()
    bindings = _bindings(tmp_path, {INPUTS[0]: FLOW, INPUTS[1]: DISTRIBUTION})

    assert composite_descriptive_figure_executor_owns_step(step, resolved_bindings=bindings)
    selection = select_standard_executor(
        step, plan=AnalysisPlan(research_question="Describe.", steps=[step]),
        resolved_bindings=bindings,
    )
    assert selection is not None and selection.host_sealed_renderer is True
    assert selection.consumed_input_keys == INPUTS


def test_the_figure_draws_every_ledger_row_and_each_exposure_level(tmp_path: Path) -> None:
    _step_, _shaped, _bindings_, out_dir, summary = _render(tmp_path)

    assert summary["status"] == "ok" and summary["source_inputs"] == list(INPUTS)
    for suffix in ("png", "svg", "pdf", "tiff", "figure_contract.json"):
        assert (out_dir / f"descriptive_context.{suffix}").stat().st_size > 0
    source = pd.read_csv(out_dir / "cohort_flow_source_data.csv")
    assert source["n_remaining"].tolist() == [140, 120]


def test_the_contract_covers_distribution_and_cohort_accounting_in_one_figure(tmp_path: Path) -> None:
    _step_, _shaped, _bindings_, out_dir, _summary = _render(tmp_path)
    contract = json.loads((out_dir / "descriptive_context.figure_contract.json").read_text())

    roles = {
        (panel["metadata"].get("article_role"), panel["metadata"].get("chart_type"))
        for panel in contract["panels"]
    }

    assert roles == {
        ("cohort_accounting", "cohort_flow"),
        ("distribution", "prevalence_panel"),
        ("descriptive_result", "point_absolute_risk"),
    }


def test_the_planned_panels_match_the_rendered_contract(tmp_path: Path) -> None:
    _step_, shaped, _bindings_, out_dir, summary = _render(tmp_path)

    assert [panel.article_role for panel in shaped.figure_panels] == [
        "cohort_accounting", "distribution", "descriptive_result",
    ]
    assert validate_step_planned_figure_contract_binding(
        step=shaped, out_dir=out_dir, step_summary=summary,
    ) == []


def test_both_required_descriptive_roles_match_a_panel_of_the_one_figure(tmp_path: Path) -> None:
    from easyicu.research_agent.planning.figure_strategy import FigureRoleStrategy

    _step_, _shaped, _bindings_, out_dir, _summary = _render(tmp_path)
    contract = json.loads((out_dir / "descriptive_context.figure_contract.json").read_text())
    panels = [dict(panel) for panel in contract["panels"]]

    def matches(role: str) -> bool:
        strategy = FigureRoleStrategy(role=role, required=True, rationale="r", acceptable_chart_types=())
        return any(_role_matches_panel(strategy, panel) for panel in panels)

    assert matches("distribution") and matches("cohort_accounting")
