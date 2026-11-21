"""Synthetic regression tests for U14 descriptive composite figure strategy & registration."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from easyicu.research_agent.audits.figures import FigureContractQualityValidator
from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.contracts.exposure_outcome_distribution import (
    ExposureOutcomeDistributionSpec,
)
from easyicu.research_agent.contracts.figure_plan import (
    COHORT_FLOW_INPUT,
    EXPOSURE_OUTCOME_DISTRIBUTION_INPUT,
)
from easyicu.research_agent.execution.runners.composite_descriptive_figure_executor import (
    composite_descriptive_figure_executor_owns_step,
    run_composite_descriptive_figure,
)
from easyicu.research_agent.figures.main_figure_strategy import (
    _contract_payload_roles,
    contract_primary_strategy_ready,
)
from easyicu.research_agent.figures.publication import make_figure_contract, save_publication_figure
from easyicu.research_agent.figures.skill import PublicationFigureSkill
from easyicu.research_agent.pipeline import _semantic_aliases_for
from easyicu.research_agent.planning.figure_plan_shaping import (
    bind_deterministic_figure_panels,
    ensure_cohort_accounting_figure_step,
    ensure_descriptive_context_figure_step,
)
from easyicu.research_agent.planning.figure_strategy import (
    summarize_article_figure_strategy_coverage,
)
from easyicu.research_agent.reporting.manuscript_quality import (
    expected_manuscript_display_labels,
)
from easyicu.research_agent.reporting.writer_evidence import (
    _preferred_writer_evidence_names,
)
from easyicu.research_agent.schema import (
    AnalysisPlan,
    AnalysisStep,
    CohortDescriptor,
    ConceptDescriptor,
    ResearchContext,
)


def _context() -> ResearchContext:
    return ResearchContext(
        research_question="Describe biomarker X strata and binary ward transfer among synthetic ICU stays.",
        cohort=CohortDescriptor(database="synth_db", cohort_name="adult_icu", n_stays=200),
        variables=[
            ConceptDescriptor(name="biomarker_x", role="lab", dtype="float64", description="Synthetic biomarker X"),
            ConceptDescriptor(name="ward_transfer", role="outcome", dtype="int64", description="Synthetic ward transfer"),
        ],
        target_outcome="ward_transfer",
    )


def _plan(schema_version: str) -> AnalysisPlan:
    spec_kwargs = dict(
        schema_version=schema_version,
        exposure="biomarker_x",
        outcome="ward_transfer",
        exposure_levels=[1, 2],
        outcome_levels=[0, 1],
        outcome_positive_value=1,
        level_match_policy="exact_typed",
        denominator_policy="observed_outcome_rows",
        missing_outcome_policy="exclude_from_denominator",
    )
    if schema_version.endswith("/3"):
        spec_kwargs.update(
            interval_method="none_counts_only",
            confidence_level=None,
            repeated_unit_interval_method=None,
        )
    else:
        spec_kwargs.update(interval_method="wilson", confidence_level=0.95)
    spec = ExposureOutcomeDistributionSpec(**spec_kwargs)
    return AnalysisPlan(
        analysis_type="descriptive_epidemiology",
        research_question=_context().research_question,
        steps=[
            AnalysisStep(
                step_id="01_cohort_accounting",
                intent="Account for eligible ICU stays.",
                method="cohort_accounting",
                inputs=[],
                expected_outputs=["artifact:analysis_cohort", COHORT_FLOW_INPUT],
            ),
            AnalysisStep(
                step_id="02_exposure_occurrence",
                intent="Summarize biomarker X distribution and ward transfer.",
                method="descriptive",
                planned_analysis_role="primary",
                inputs=["artifact:analysis_cohort", "biomarker_x", "ward_transfer"],
                expected_outputs=[EXPOSURE_OUTCOME_DISTRIBUTION_INPUT],
                exposure_outcome_distribution_spec=spec,
            ),
        ],
    )


def _register_data_quality_figure(run_dir: Path, evidence: EvidenceStore) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dq_dir = run_dir / "steps" / "04_data_quality_figure" / "outputs"
    dq_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(4.0, 2.5))
    ax.barh([0], [5.0])
    ax.set_yticks([0], ["Biomarker X"])
    ax.set_xlabel("Missing (%)")
    contract = make_figure_contract(
        figure_id="figure:data_quality",
        core_claim="Measurement availability and missingness are audited for the synthetic cohort.",
        archetype="quantitative_grid",
        width_mm=120.0,
        height_mm=75.0,
        panels=[
            {
                "panel_id": "missingness",
                "title": "Measurement missingness",
                "role": "data_quality",
                "article_role": "data_quality",
                "chart_type": "availability_panel",
                "claim": "This panel shows recorded missingness percentages across study variables.",
                "evidence_ids": ["table_missingness"],
                "metadata": {"placement": "supplementary"},
            }
        ],
        source_data=["missingness_source_data.csv"],
        statistics_note="Observed missingness percentages from the bound audit table.",
        reader_caption="Recorded missingness across synthetic study variables.",
    )
    save_publication_figure(fig, dq_dir / "data_quality", contract=contract, formats=("png", "svg"), dpi=150)
    plt.close(fig)
    ev_ids = []
    for art in sorted(dq_dir.iterdir()):
        kind = "figure" if art.suffix in {".png", ".svg"} else "log"
        rec = evidence.register_file(
            kind=kind,
            description=art.name,
            source_path=art,
            produced_by_step="04_data_quality_figure",
            generation_mode="deterministic_standard",
            metadata={"figure_role": "analysis_figure"} if kind == "figure" else {},
        )
        ev_ids.append(rec.evidence_id)
    return {"step_id": "04_data_quality_figure", "status": "ok", "evidence_ids": ev_ids, "step_summary": {}}


def _run_composite_pipeline(tmp_path: Path, schema_version: str) -> dict:
    ctx = _context()
    plan = _plan(schema_version)
    shaped, _ = ensure_descriptive_context_figure_step(plan=plan)
    shaped, _ = ensure_cohort_accounting_figure_step(plan=shaped)
    shaped, _ = bind_deterministic_figure_panels(plan=shaped)

    ev = EvidenceStore(tmp_path)
    s1_dir = tmp_path / "steps" / "01_cohort_accounting" / "outputs"
    s1_dir.mkdir(parents=True)
    flow_df = pd.DataFrame([
        {"step_order": 1, "concept_id": "icu_stays", "predicate_kind": "source", "n_before": 200, "n_remaining": 200, "n_excluded": 0},
        {"step_order": 2, "concept_id": "biomarker_x", "predicate_kind": "observed", "n_before": 200, "n_remaining": 180, "n_excluded": 20},
    ])
    flow_csv = s1_dir / "cohort_flow.csv"
    flow_df.to_csv(flow_csv, index=False)
    flow_rec = ev.register_file(
        kind="table", description="Cohort flow", source_path=flow_csv,
        produced_by_step="01_cohort_accounting", aliases=["cohort_flow"],
    )

    s2_dir = tmp_path / "steps" / "02_exposure_occurrence" / "outputs"
    s2_dir.mkdir(parents=True)
    dist_df = pd.DataFrame([
        {"row_role": "overall", "exposure_level": -1, "n_rows": 180, "exposure_denominator": 180, "exposure_pct": 100.0, "outcome_events": 36, "outcome_denominator": 180, "outcome_rate_pct": 20.0},
        {"row_role": "exposure_level", "exposure_level": 1, "n_rows": 100, "exposure_denominator": 180, "exposure_pct": 100.0 * 100 / 180, "outcome_events": 12, "outcome_denominator": 100, "outcome_rate_pct": 12.0},
        {"row_role": "exposure_level", "exposure_level": 2, "n_rows": 80, "exposure_denominator": 180, "exposure_pct": 100.0 * 80 / 180, "outcome_events": 24, "outcome_denominator": 80, "outcome_rate_pct": 30.0},
    ])
    dist_csv = s2_dir / "exposure_outcome_distribution.csv"
    dist_df.to_csv(dist_csv, index=False)
    dist_rec = ev.register_file(
        kind="table", description="Exposure outcome distribution", source_path=dist_csv,
        produced_by_step="02_exposure_occurrence", aliases=["exposure_outcome_distribution"],
    )

    bindings = {}
    for key, csv_path, rec, df in (
        (COHORT_FLOW_INPUT, flow_csv, flow_rec, flow_df),
        (EXPOSURE_OUTCOME_DISTRIBUTION_INPUT, dist_csv, dist_rec, dist_df),
    ):
        product = key.partition(":")[2]
        bindings[key] = {
            "declared_kind": "table",
            "evidence_kind": "table",
            "product": product,
            "relative_path": str(csv_path.relative_to(tmp_path)),
            "sha256": rec.sha256,
            "evidence_id": rec.evidence_id,
            "product_contract": {"columns": list(df.columns), "row_count": len(df)},
            "consumption_contract": {"input_key": key, "mode": "all_rows", "artifact_sha256": rec.sha256},
            "identity_row": {
                "input_key": key, "declared_kind": "table", "product": product,
                "evidence_id": rec.evidence_id, "sha256": rec.sha256,
            },
        }

    comp_step = next(
        (step for step in shaped.steps if composite_descriptive_figure_executor_owns_step(step, resolved_bindings=bindings)),
        None,
    )
    assert comp_step is not None, f"Expected composite descriptive figure step for {schema_version}"
    assert comp_step.inputs == [COHORT_FLOW_INPUT, EXPOSURE_OUTCOME_DISTRIBUTION_INPUT]
    assert not any("cohort_accounting_figure" in step.step_id for step in shaped.steps)

    comp_dir = tmp_path / "steps" / comp_step.step_id / "outputs"
    comp_dir.mkdir(parents=True)
    fig_product = comp_step.expected_outputs[0].partition(":")[2]
    run_composite_descriptive_figure(
        out_dir=comp_dir,
        run_dir=tmp_path,
        resolved_inputs={"step_id": comp_step.step_id, "inputs": bindings},
        step_id=comp_step.step_id,
        figure_product=fig_product,
        input_keys=tuple(comp_step.inputs),
        display_labels={"biomarker_x=1": "Low", "biomarker_x=2": "Elevated", "ward_transfer": "Ward transfer"},
    )
    contract_path = comp_dir / f"{fig_product}.figure_contract.json"
    contract_json = json.loads(contract_path.read_text(encoding="utf-8"))

    ev_ids = []
    for art in sorted(comp_dir.iterdir()):
        aliases = _semantic_aliases_for(comp_step, art)
        kind = (
            "figure" if art.suffix in {".png", ".pdf", ".svg", ".tiff"}
            else ("statistic" if art.name == "step_summary.json" else ("log" if art.suffix == ".json" else "table"))
        )
        rec = ev.register_file(
            kind=kind,
            description=art.name,
            source_path=art,
            produced_by_step=comp_step.step_id,
            aliases=aliases,
            generation_mode="deterministic_standard",
            metadata={"figure_role": "publication_figure"} if kind == "figure" else {},
        )
        ev_ids.append(rec.evidence_id)

    dq_record = _register_data_quality_figure(tmp_path, ev)
    per_step = [
        {"step_id": "01_cohort_accounting", "status": "ok", "evidence_ids": [flow_rec.evidence_id], "step_summary": {}},
        {"step_id": "02_exposure_occurrence", "status": "ok", "evidence_ids": [dist_rec.evidence_id], "step_summary": {}},
        {"step_id": comp_step.step_id, "status": "ok", "evidence_ids": ev_ids, "step_summary": json.loads((comp_dir / "step_summary.json").read_text())},
        dq_record,
    ]
    skill = PublicationFigureSkill()
    first = skill.run(run_dir=tmp_path, context=ctx, evidence=ev, plan=shaped)
    promoted_rec = ev.get("publication_figure_contract")
    promoted_path = (tmp_path / promoted_rec.relative_path) if promoted_rec is not None else None
    promoted_contract = (
        json.loads(promoted_path.read_text(encoding="utf-8"))
        if promoted_path is not None and promoted_path.exists()
        else None
    )
    promoted_quality_findings = (
        FigureContractQualityValidator().audit_contract_file(
            promoted_path, manuscript_facing=True,
        )
        if promoted_path is not None and promoted_path.exists()
        else []
    )
    strategy = summarize_article_figure_strategy_coverage(
        context=ctx, run_dir=tmp_path, per_step_records=per_step, analysis_family="descriptive",
    )
    quality_findings = FigureContractQualityValidator().audit_contract_file(
        contract_path, manuscript_facing=True,
    )
    return {
        "ctx": ctx,
        "evidence": ev,
        "per_step": per_step,
        "contract_json": contract_json,
        "promoted_contract": promoted_contract,
        "promoted_quality_findings": promoted_quality_findings,
        "quality_findings": quality_findings,
        "first_skill": first,
        "strategy": strategy,
    }


def _assert_registered_panel_evidence(ev: EvidenceStore, payload: dict) -> None:
    for panel in payload.get("panels") or []:
        eids = panel.get("evidence_ids") or []
        assert eids, f"Panel {panel.get('panel_id')} has no evidence_ids"
        for eid in eids:
            assert not str(eid).startswith(("table:", "figure:")), f"Unregistered typed id {eid}"
            assert ev.get(str(eid)) is not None, f"Panel evidence_id {eid} is not registered"
        claim = str(panel.get("claim") or "")
        assert "table:" not in claim and "figure:" not in claim, f"Typed product leaked into claim: {claim}"


def test_counts_only_descriptive_plan_binds_composite_main_figure_and_satisfies_strategy(
    tmp_path: Path,
) -> None:
    res = _run_composite_pipeline(tmp_path, "easyicu.exposure_outcome_distribution/3")

    assert _contract_payload_roles(res["contract_json"]) >= {
        "cohort_accounting", "distribution", "descriptive_result",
    }
    assert contract_primary_strategy_ready(res["ctx"], res["contract_json"]) is True
    assert res["quality_findings"] == []
    _assert_registered_panel_evidence(res["evidence"], res["contract_json"])

    assert res["first_skill"].generated is True
    assert res["first_skill"].contract_evidence_id == "publication_figure_contract"
    assert res["first_skill"].findings == []
    assert res["promoted_contract"] is not None
    assert contract_primary_strategy_ready(res["ctx"], res["promoted_contract"]) is True
    assert res["promoted_quality_findings"] == []
    _assert_registered_panel_evidence(res["evidence"], res["promoted_contract"])

    assert res["strategy"]["article_figure_strategy_complete"] is True
    assert res["strategy"]["article_figure_strategy_errors"] == []

    preferred = _preferred_writer_evidence_names(res["evidence"], res["per_step"])
    resolvable = set(res["evidence"].current_resolvable_names(res["per_step"]))
    assert "publication_figure_contract" in preferred
    assert "publication_figure_contract" in resolvable
    assert "Figure 1" in expected_manuscript_display_labels(sorted(resolvable))


def test_interval_descriptive_composite_figure_contract_is_strategy_ready_and_reader_facing(
    tmp_path: Path,
) -> None:
    res = _run_composite_pipeline(tmp_path, "easyicu.exposure_outcome_distribution/2")

    assert _contract_payload_roles(res["contract_json"]) >= {
        "cohort_accounting", "distribution", "descriptive_result",
    }
    assert contract_primary_strategy_ready(res["ctx"], res["contract_json"]) is True
    assert res["quality_findings"] == []
    _assert_registered_panel_evidence(res["evidence"], res["contract_json"])

    assert res["first_skill"].generated is True
    assert res["first_skill"].contract_evidence_id == "publication_figure_contract"
    assert res["first_skill"].findings == []
    assert res["promoted_contract"] is not None
    assert contract_primary_strategy_ready(res["ctx"], res["promoted_contract"]) is True
    assert res["promoted_quality_findings"] == []
    _assert_registered_panel_evidence(res["evidence"], res["promoted_contract"])

    assert res["strategy"]["article_figure_strategy_complete"] is True
    assert res["strategy"]["article_figure_strategy_errors"] == []
