"""Reader labels must cover host-inserted prose and rendered figure text."""

import json
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import pandas as pd
from easyicu.research_agent.authority.evidence_store import EvidenceEnforcementMode, EvidenceStore
from easyicu.research_agent.execution.runners import cohort_flow_figure_executor as cohort_flow
from easyicu.research_agent.execution.runners.exposure_outcome_distribution_render import (
    run_exposure_outcome_distribution_figure,
)
from easyicu.research_agent.reporting import write_phase
from easyicu.research_agent.reporting.manuscript_labels import audit_reader_display_labels
from easyicu.research_agent.schema import (
    AnalysisPlan, CohortDescriptor, ConceptDescriptor, CritiqueReport, ResearchContext,
)
from tests.support.exposure_outcome_distribution_cases import (
    PRODUCT, RENDER_STEP_ID, bound_table, produced_table,
)


def test_late_host_prose_is_projected_before_the_reader_label_gate(tmp_path, monkeypatch):
    evidence = EvidenceStore(tmp_path, enforcement_mode=EvidenceEnforcementMode.STRICT)
    labels = {"marker_code": "Referral pathway"}
    plan = AnalysisPlan(research_question="Describe the synthetic cohort.", steps=[], display_labels=labels)
    context = ResearchContext(
        research_question=plan.research_question,
        variables=[ConceptDescriptor(name="unregistered_marker", dtype="float64")],
        cohort=CohortDescriptor(cohort_name="Synthetic cohort", database="synthetic", n_stays=30),
    )
    # Model text has already passed the first projection when the host adds
    # this Results line. An unregistered name in the same line must still block.
    def place_host_results(scaffold, **kwargs):
        return scaffold + "\n\nThe marker_code and unregistered_marker characterized the cohort.\n", (), ()

    monkeypatch.setattr(write_phase, "_project_registered_report_content", place_host_results)
    monkeypatch.setattr(write_phase, "_persist_manuscript_quality_artifacts", lambda **kwargs: [])
    binding = write_phase._bind_and_review_manuscript(
        SimpleNamespace(_evidence_enforcement_mode=EvidenceEnforcementMode.STRICT),
        critic=SimpleNamespace(review_manuscript=lambda **kwargs: CritiqueReport(
            reviewer="synthetic", status="pass",
        )),
        evidence=evidence, findings=[], literature=None, per_step_records=(), current_evidence_names=(),
        scaffold="## Methods\n\nThe design is described.\n\n## Results\n",
        writer_error_message=None, writer_probe_mode=False, writer_probe_failed_steps=(),
        run_dir=tmp_path, reader_display_labels=labels, manuscript_language="en", plan=plan, context=context,
    )
    assert "The referral pathway and unregistered_marker" in binding.bound
    assert [(finding.surface, finding.key, finding.blocking) for finding in binding.reader_label_findings] == [
        ("prose", "unregistered_marker", True),
    ]
    assert binding.manuscript_critique.status == "blocked"


def test_cohort_flow_uses_registered_names_in_stage_labels():
    frame = pd.DataFrame({
        "predicate_kind": ["source", "inclusion"],
        "concept_id": ["", "marker_code"],
    })
    labels = {"marker_code": "Referral pathway"}
    rendered = cohort_flow._display_labels(frame, complete=True, reader_labels=labels)
    assert rendered == ["Source cohort", "Inclusion · Referral pathway"]
    assert not audit_reader_display_labels("", labels, figure_labels=rendered)


def test_descriptive_figure_covariance_is_reader_text(tmp_path, monkeypatch):
    exposure, outcome = "marker_code", "response_flag"
    frame = pd.DataFrame({
        exposure: [0, 0, 1, 1, 0, 1, 0, 1] * 10,
        outcome: [0, 1, 0, 1, 0, 1, 1, 1] * 10,
        "synthetic_cluster": [group for group in range(40) for _ in range(2)],
    })
    table = produced_table(
        tmp_path, monkeypatch, frame=frame, exposure=exposure, outcome=outcome,
        spec_updates={
            "risk_difference_contrast": {"reference_exposure_level": 0, "comparison_exposure_level": 1},
            "dependence": {
                "variance_estimator": "cluster_robust", "cluster_unit": "patient",
                "group_source": "synthetic_cluster", "group_derivation": "identity",
            },
        },
    )
    run_dir, binding = bound_table(tmp_path, table)
    out = tmp_path / "render"
    summary = run_exposure_outcome_distribution_figure(
        out_dir=out, run_dir=run_dir, resolved_inputs=binding, step_id=RENDER_STEP_ID, figure_product=PRODUCT,
    )
    svg = ET.parse(out / f"{PRODUCT}.svg")
    text = tuple("".join(node.itertext()) for node in svg.iter() if node.tag.rsplit("}", 1)[-1] == "text")
    assert any("cluster-robust" in line for line in text)
    assert not audit_reader_display_labels("", {}, figure_labels=text)
    caption = json.loads((out / summary["figure_contract"]).read_text())["reader_caption"]
    assert "using cluster-robust covariance" in caption
    assert not audit_reader_display_labels("", {}, figure_captions=(caption,))
