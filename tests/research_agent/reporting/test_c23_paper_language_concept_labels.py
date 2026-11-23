"""Registered concept labels follow the paper language on reader displays."""

from hashlib import sha256
from io import BytesIO
import json
import re

from matplotlib.figure import Figure
import pandas as pd
import pytest

from easyicu.concept import catalog, loader
from easyicu.research_agent.execution.runners.bound_variable_display import load_bound_variable_display
from easyicu.research_agent.execution.runners.robustness_figure_executor import (
    _draw_specification_table,
    _reader_legend,
)
from easyicu.research_agent.figures.association import _concept_label
from easyicu.research_agent.reporting.latex import scaffold_to_latex
from easyicu.research_agent.reporting.manuscript_reader import project_and_audit_reader_displays
from easyicu.research_agent.schema import AnalysisPlan, AnalysisStep, EvidenceRecord, ResearchContext


_COLUMN = "synthetic_exposure"
_CONCEPT = "synthetic_marker_max_24h"
_ZH = "合成测量峰值𠀀"
_EN = "Peak synthetic marker"
_CJK = re.compile(r"[\u3400-\u9fff\uf900-\ufaff\U00020000-\U000323af]")


@pytest.fixture
def context(monkeypatch):
    monkeypatch.setattr(catalog, "CONCEPT_DICTIONARY", {_CONCEPT: (_EN, _ZH)})
    monkeypatch.setattr(loader, "_load_concept_dict_cached", lambda: {})
    return ResearchContext(
        research_question="Describe the synthetic marker.",
        cohort={"cohort_name": "synthetic", "database": "synthetic", "n_stays": 40},
        variables=[{
            "name": _COLUMN, "source_concept": _CONCEPT, "description": "Physical input column",
            "dtype": "float64", "role": "lab", "unit": "mg/L",
        }],
    )


def _write(root, name, content):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content if isinstance(content, bytes) else content.encode("utf-8"))
    return {"relative_path": name, "sha256": sha256(path.read_bytes()).hexdigest()}


def _json(root, name, value):
    return _write(root, name, json.dumps(value, ensure_ascii=False))


@pytest.mark.parametrize("registry_label", [_EN, None])
def test_locked_contrast_caption_and_drawn_text_use_english_label(tmp_path, context, monkeypatch, registry_label):
    if registry_label is None:
        monkeypatch.setattr(catalog, "CONCEPT_DICTIONARY", {})
    manifest = {
        "step_id": "sensitivity",
        "context": _json(tmp_path, "context.json", context.model_dump(mode="json")),
        "plan": _json(tmp_path, "plan.json", {"display_labels": {_COLUMN: _ZH}}),
    }
    label = load_bound_variable_display(
        run_dir=tmp_path, manifest=manifest, step_id="sensitivity", column=_COLUMN,
    )
    variant = {
        "axis": "functional_form",
        "spec_label": "Nonlinear contrast", "contrast_label": f"{label.label}: 8 vs 4",
        "effect_unit": label.unit, "__label": "Nonlinear contrast",
        "__drawable": True, "__estimate": 1.2, "__low": 1.1, "__high": 1.3,
    }
    primary = dict(variant, axis="primary", spec_label="Primary contrast", __label="Primary contrast")
    rows = pd.DataFrame([primary, variant])
    ax = Figure().subplots()
    _draw_specification_table(ax, rows, "OR", False, None)
    drawn = " ".join(" ".join(artist.get_text().split()) for artist in ax.texts)
    caption = _reader_legend(
        panel_title="Specification estimates", chart_type="specification_grid", effect_scale="OR",
        declared_identity=True, multiplicative_axis=False, null_value_shown=False,
        anchor_line_shown=False, has_nonestimable_row=False, narrow_rows=(),
        axis_authorized=False, complete_case_n=None, rows=rows,
    )
    expected = registry_label or "Synthetic marker max 24h"
    assert not _CJK.search(drawn + caption), "reader figure contains CJK"
    assert f"{expected}: 8 vs 4" in drawn
    assert f"{expected}: 8 vs 4 (mg/L)" in caption
    assert "The figure shows 1 independent sensitivity variant." in caption
    assert _concept_label(context, _COLUMN, {_COLUMN: _ZH}) == f"{expected} (mg/L)"


def _record(binding, *, kind, evidence_id, **kwargs):
    return EvidenceRecord(
        **binding, kind=kind, evidence_id=evidence_id, description="Synthetic display",
        produced_by_step="display", producer="runner", generation_mode="deterministic_standard",
        **kwargs,
    )


def _displays(root, text, *, svg_text=_EN):
    plan = AnalysisPlan(
        research_question="Describe the synthetic marker.",
        steps=[AnalysisStep(
            step_id="display", intent="Display aggregate results", inputs=[_COLUMN],
            expected_outputs=["table:protocol", "figure:results"],
        )],
        display_labels={_COLUMN: _ZH},
    )
    table = _record(_write(root, "evidence/protocol.csv", f"item,specification\nmarker,{text} at baseline\n"),
                    kind="table", evidence_id="protocol")
    summary = _record(_json(root, "evidence/step_summary.json", {
        "output_files": {"table:protocol": "protocol.csv"},
        "manuscript_tables": [{
            "schema_version": "easyicu.manuscript_table/1", "product": "table:protocol",
            "caption": f"Protocol for {text}", "notes": [f"Units for {text} are mg/L."],
            "body": {"layout": "protocol_rows", "item_labels": {"marker": "Exposure"}},
        }],
    }), kind="statistic", evidence_id="summary")
    contract = _record(_json(root, "evidence/results.figure_contract.json", {
        "figure_id": "figure:results", "core_claim": "Synthetic contrasts",
        "reader_caption": f"Sensitivity estimates for {text}.",
        "panels": [{"panel_id": "A", "title": "Sensitivity", "role": "descriptive_result",
                    "claim": "Synthetic contrasts"}],
    }), kind="log", evidence_id="results_contract")
    image = Figure()
    image.text(0.2, 0.5, _EN)
    pdf_bytes = BytesIO()
    image.savefig(pdf_bytes, format="pdf")
    pdf = _record(_write(root, "evidence/results.pdf", pdf_bytes.getvalue()),
                  kind="figure", evidence_id="results_pdf",
                  inputs=[contract.evidence_id],
                  metadata={"contract_evidence_id": contract.evidence_id})
    svg = _record(_write(root, "evidence/results.svg", f"<svg><desc>{svg_text}</desc><text>{_EN}</text></svg>"),
                  kind="figure", evidence_id="results_svg")
    return plan, (table, summary, contract, pdf, svg)


def test_registered_label_in_legacy_caption_note_and_cell_follows_tex_language(tmp_path, context):
    plan, records = _displays(tmp_path, _ZH)
    for language, expected in [("en", _EN), ("zh", _ZH)]:
        tables, gallery, findings = project_and_audit_reader_displays(
            "## Results\n\nSynthetic results.", plan=plan, context=context,
            records=records, run_dir=tmp_path, language=language,
        )
        tex = scaffold_to_latex(
            markdown="## Results\n\nSynthetic results.", figures=gallery.figures,
            tables=tables, language=language,
        )
        assert not any(finding.blocking for finding in findings)
        sentence_label = "peak synthetic marker" if language == "en" else expected
        assert f"Sensitivity estimates for {sentence_label}." in tex
        assert f"Units for {sentence_label} are mg/L." in tex
        assert f"{expected} at baseline" in tex
        assert bool(_CJK.search(tex)) == (language == "zh")
        (tmp_path / f"paper_{language}.tex").write_text(tex, encoding="utf-8")
    assert plan.display_labels[_COLUMN] == _ZH


def test_english_reader_audit_blocks_unresolved_note_caption_and_svg_alt_text(tmp_path, context):
    plan, records = _displays(tmp_path, "𠀀", svg_text="𠀀")
    for language in ("en", "zh"):
        tables, gallery, findings = project_and_audit_reader_displays(
            "## Results\n\nSynthetic results.", plan=plan, context=context,
            records=records, run_dir=tmp_path, language=language,
        )
        blocked = {finding.surface for finding in findings if finding.blocking}
        if language == "en":
            assert {"table note", "figure caption", "figure label"} <= blocked
            with pytest.raises(ValueError, match="unresolved CJK"):
                scaffold_to_latex(
                    markdown="## Results\n\nSynthetic results.",
                    figures=gallery.figures, tables=tables, language=language,
                )
        else:
            assert not blocked
