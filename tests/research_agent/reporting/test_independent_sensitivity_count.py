import json
from types import SimpleNamespace

import pytest

from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.reporting import write_phase
from easyicu.research_agent.reporting.manuscript_post import bind_numeric_values
from easyicu.research_agent.reporting.robustness_consistency import robustness_consistency
from easyicu.research_agent.reporting.writer_evidence import _render_writer_evidence_digest
from easyicu.research_agent.robustness.panel import RobustnessPanel, RobustnessPanelRow


def _panel():
    rows = [
        ("reference", "primary", True, True),
        ("second_contrast", "primary", True, True),
        ("restatement", "missing", False, True),
        ("window", "cohort", True, True),
        ("adjustment", "model", True, True),
        ("outcome", "outcome", True, False),
    ]
    return RobustnessPanel.from_rows([
        RobustnessPanelRow(
            spec_id=spec, axis=axis, independent_variant=independent, converged=estimated,
            point_estimate=1.3 if estimated else None, ci_low=1.1 if estimated else None,
            ci_high=1.6 if estimated else None, se=None, evidence_id="", n=100,
            effect_scale="OR", estimand_id="synthetic_effect", contrast_id="contrast",
            effect_unit="units",
        )
        for spec, axis, independent, estimated in rows
    ], primary_spec_id="reference")


def test_host_summary_counts_the_grid_and_keeps_nonestimable_variants_visible():
    text = robustness_consistency(_panel()).text_en

    assert "3 independent sensitivity variants" in text
    assert "2 estimated variants" in text
    assert "could not be estimated" in text


def test_executed_writer_fact_uses_the_grid_count(tmp_path):
    evidence = EvidenceStore(tmp_path)
    summary = {
        "analysis_family": "robustness_sensitivity",
        "n_converged_variants": 2,
        "robustness_rows": [row.to_dict() for row in _panel().rows],
    }
    evidence.register_json(
        kind="statistic", description="Synthetic executed sensitivity rows", payload=summary,
        filename="step_summary.json", evidence_id="synthetic_summary", produced_by_step="refit",
    )
    records = [{
        "step_id": "refit", "status": "ok",
        "evidence_ids": ["synthetic_summary"],
        "step_summary": summary, "step_summary_evidence_id": "synthetic_summary",
    }]

    digest = _render_writer_evidence_digest(records, run_dir=tmp_path, evidence=evidence)

    assert "n_converged=2, n_independent=3" in digest


def test_writer_total_is_repaired_before_adjudication(monkeypatch, tmp_path):
    evidence = EvidenceStore(tmp_path)
    source = tmp_path / "robustness_panel.json"
    source.write_text(json.dumps(_panel().to_dict()))
    evidence.register_file(
        kind="statistic", description="Synthetic sensitivity rows", source_path=source,
        evidence_id="robustness_panel", producer="pipeline", generation_mode="system",
    )
    evidence.register_numeric_claim(
        value="3", canonical=3, evidence_id="robustness_panel",
        step_id="robustness_panel", source_field="n_variants",
    )
    scaffold = (
        "## Abstract\nWe prespecified six sensitivity analyses.\n\n"
        "## Methods\nWe prespecified 6 sensitivity analyses.\n\n"
        "## Results\nThe grid included 6 sensitivity analyses. "
        "One sensitivity analysis could not be estimated.\n"
    )
    findings = []

    class ReachedAdjudication(Exception):
        pass

    def check_adjudication(text, *args, **kwargs):
        assert text.count("3 independent sensitivity variants") == 3
        assert text.count("{evidence:robustness_panel}") == 3
        assert "One sensitivity analysis could not be estimated." in text
        bound = evidence.bind_manuscript(text, per_step_records=[])
        _, bindings, untraced = bind_numeric_values(bound, evidence=evidence, per_step_records=[])
        assert not untraced
        assert {claim.source_field for claim in bindings.values()} == {"independent_sensitivity_variant_count"}
        raise ReachedAdjudication

    monkeypatch.setattr(write_phase, "adjudicate_registered_sentences", check_adjudication)
    with pytest.raises(ReachedAdjudication):
        write_phase._bind_and_review_manuscript(
            SimpleNamespace(), critic=None, evidence=evidence, findings=findings,
            literature=None, per_step_records=[], current_evidence_names=["robustness_panel"],
            scaffold=scaffold, writer_error_message=None, writer_probe_mode=False,
            writer_probe_failed_steps=[], run_dir=tmp_path, reader_display_labels={},
            manuscript_language="en",
        )
    assert all(item.validator == "manuscript_numeric_auditor" and item.severity == "warning"
               for item in findings)
    assert [item.detail["registered"] for item in findings] == [3, 3, 3]
    claims = evidence.authoritative_numeric_claims([])
    assert any(claim.source_field == "independent_sensitivity_variant_count"
               and claim.canonical == 3 for claim in claims)
