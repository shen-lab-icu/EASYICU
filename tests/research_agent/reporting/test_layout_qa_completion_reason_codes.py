"""Project figure layout reason codes when the host verifies the draft render."""

from easyicu.research_agent.reporting.completion import apply_host_delivery_completion, completion_outcomes
from easyicu.research_agent.reporting.manuscript_draft_delivery import readiness_editorial_draft_state
from easyicu.research_agent.schema import ValidationFinding
from tests.support.manuscript_delivery import record_synthetic_draft_render


def test_layout_qa_reason_codes_follow_verified_draft_delivery(tmp_path):
    bound = "# Synthetic draft\n\nThe grouped observations are shown in the figure.\n"
    (tmp_path / "manuscript_scaffold_bound.md").write_text(bound, encoding="utf-8")
    code = "svg_legend_overlap"
    finding = ValidationFinding(
        validator="publication_figure_export",
        severity="error",
        message="The legend overlaps panel text.",
        detail={"reason": code},
    )
    gates = dict(
        execution_complete=True, analysis_validated=True, manuscript_ready=False,
        numeric_verified=True, evidence_complete=True,
    )
    gates.update(readiness_editorial_draft_state(
        run_dir=tmp_path, manuscript_text=bound, active_findings=[finding],
        plan_truncated=False, manuscript_generated=True, missing_evidence_count=0,
        stop_after_analysis=False, writer_probe_mode=False, force_diagnostic_only=False, **gates,
    ))

    [item] = gates["manuscript_open_editorial_items"]
    assert item["code"] == code
    preliminary = {"status": "draft_with_open_items", "reason_code": None}
    assert completion_outcomes(gates)["manuscript_outcome"] == preliminary

    record_synthetic_draft_render(tmp_path)
    apply_host_delivery_completion(gates, plan=None, run_dir=tmp_path)
    assert completion_outcomes(gates)["manuscript_outcome"] == {**preliminary, "reason_codes": (code,)}
    assert gates["manuscript_ready"] is False
