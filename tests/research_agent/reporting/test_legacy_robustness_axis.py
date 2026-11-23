import json

import pytest

from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.figures.skill import PublicationFigureSkill
from easyicu.research_agent.reporting.manuscript_audit_repair import (
    NUMERIC_REMOVAL,
    _filter_instruction,
    _scope_evidence_enforcement_rejections,
)
from easyicu.research_agent.reporting.manuscript_post import repair_single_variant_robustness_metric_prose
from easyicu.research_agent.reporting.robustness_consistency import robustness_consistency
from easyicu.research_agent.reporting.writer_evidence import (
    _render_robustness_panel_block,
    repair_writer_sensitivity_counts,
)
from easyicu.research_agent.robustness.panel import load_robustness_panel, numeric_digest_for_panel
from easyicu.research_agent.schema import AnalysisPlan, ResearchContext


@pytest.fixture(params=[{}, {"axis": ""}], ids=["omitted", "blank"])
def legacy_panel(tmp_path, request):
    estimate = {
        "n": 100, "point_estimate": 0.74, "ci_low": 0.71, "ci_high": 0.77, "converged": True,
        "effect_scale": "AUROC", "estimand_id": "synthetic_effect", "contrast_id": "contrast",
        "effect_unit": "units", "notes": "metric=AUROC",
    }
    path = tmp_path / "robustness_panel.json"
    path.write_text(json.dumps({"rows": [
        dict(estimate, spec_id="primary", axis="primary", evidence_id="primary_estimate"),
        dict(estimate, spec_id="synthetic_variant", evidence_id="variant_estimate", **request.param),
    ]}), encoding="utf-8")
    evidence = EvidenceStore(tmp_path)
    evidence.register_json(
        kind="statistic", description="Synthetic primary summary", payload=estimate,
        filename="step_summary.json", evidence_id="primary_estimate",
    )
    evidence.register_file(
        kind="statistic", description="Synthetic legacy panel", source_path=path,
        evidence_id="robustness_panel", producer="pipeline", generation_mode="system",
    )

    return load_robustness_panel(path), evidence


def test_legacy_panel_with_unknown_axis_cannot_authorize_a_sensitivity_count(legacy_panel):
    panel, evidence = legacy_panel
    assert panel.n_variants is None
    assert panel.range_low is None and panel.range_high is None
    digest = numeric_digest_for_panel(panel)
    assert "n_variants" not in digest and "worst__point_estimate" not in digest
    assert digest["primary_point_estimate"] == 0.74
    assert robustness_consistency(panel).independent_count is None
    lines = _render_robustness_panel_block(run_dir=evidence.root, evidence=evidence)
    assert any("axis" in line and "unavailable" in line for line in lines)
    assert not any("n_independent=" in line or "n_variants=" in line for line in lines)

    prose = "The robustness panel reported an AUROC of 0.74 {evidence:robustness_panel}."
    assert repair_single_variant_robustness_metric_prose(prose, panel=panel) == (prose, [])
    scaffold = "## Methods\nWe prespecified two sensitivity analyses.\n"
    findings = []
    assert repair_writer_sensitivity_counts(
        scaffold, evidence=evidence, records=[], findings=findings,
    ) == scaffold
    assert len(findings) == 1
    finding = findings[0]
    assert finding.validator == "manuscript_numeric_auditor" and finding.severity == "error"
    assert finding.detail["metric"] == "independent_sensitivity_variant_count"
    assert finding.detail["registered"] is None
    assert not evidence.authoritative_numeric_claims([])
    feedback, = _scope_evidence_enforcement_rejections(
        scaffold, (NUMERIC_REMOVAL,), {"numeric_mismatches": [finding.model_dump()]}, finding.message,
    )
    assert "Omit the unsupported count." in _filter_instruction(feedback)


def test_legacy_panel_with_unknown_axis_cannot_render_convergence_counts(legacy_panel):
    _, evidence = legacy_panel
    context = ResearchContext(
        research_question="Describe the synthetic effect.",
        cohort={"cohort_name": "synthetic", "database": "synthetic", "n_stays": 100},
        variables=[],
    )
    plan = AnalysisPlan(research_question=context.research_question, steps=[])

    result = PublicationFigureSkill().run(
        context=context, plan=plan, evidence=evidence, run_dir=evidence.root,
    )

    assert result.skipped_reason == "robustness_panel_render_failed"
    assert any("lacks an axis" in finding.message for finding in result.findings)
