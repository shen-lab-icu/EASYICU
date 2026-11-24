"""Layout advisories preserve the data-integrity verdict of the same audit."""

from easyicu.research_agent.gates.visual import _demote_cosmetic_visual_findings
from easyicu.research_agent.schema import ValidationFinding


def test_text_outside_the_canvas_is_advisory():
    finding = ValidationFinding(
        validator="visual_qa", severity="error", message="The annotation extends beyond the canvas.",
        detail={"reason": "svg_text_outside_canvas"},
    )
    retained, blockers = _demote_cosmetic_visual_findings([finding])
    assert retained[0].severity == "warning"
    assert not blockers


def test_layout_code_cannot_hide_a_figure_value_mismatch():
    layout = ValidationFinding(
        validator="visual_qa", severity="error", message="The annotation extends beyond the canvas.",
        detail={"reason": "svg_text_outside_canvas"},
    )
    mismatch = layout.model_copy(update={"detail": {**layout.detail, "value_mismatch": True}})
    retained, blockers = _demote_cosmetic_visual_findings([layout, mismatch])
    assert blockers == [mismatch]
    assert retained[0].severity == "warning"
