"""Contract tests for provider-free replay of saved manuscript artifacts."""

import json
from pathlib import Path

import pytest

from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.authority.result_envelope_sidecar import publish_terminal_step_result_envelope_sidecar
from easyicu.research_agent.contracts.result_envelope import normalize_step_result_shadow
from easyicu.research_agent.reporting.administrative_authority import (
    render_manuscript_administrative_sections,
)
from easyicu.research_agent.reporting.manuscript_post import bind_numeric_values
from easyicu.research_agent.schema import AnalysisPlan


def _json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def archived_run(tmp_path):
    root = tmp_path / "archive"
    root.mkdir()
    store = EvidenceStore(root, enforcement_mode="strict")
    summary = {"cohort_n": 240, "contrast_estimate": 0.78, "sensitivity_estimate": 0.67}
    record = store.register_json(
        kind="statistic",
        description="Synthetic aggregate summary",
        payload=summary,
        filename="step_summary.json",
        evidence_id="widget_summary",
        produced_by_step="widget_step",
    )
    store.register_step_summary_numerics(
        step_id="widget_step", evidence_id=record.evidence_id, summary=summary,
    )
    envelope = normalize_step_result_shadow(
        step_id="widget_step", step_summary=summary, output_dir=root, status="ok",
    )
    sidecar = publish_terminal_step_result_envelope_sidecar(
        snapshot_envelope=envelope, step_id="widget_step", attempt_id="synthetic_attempt",
        checkpoint_id="synthetic_checkpoint", script_evidence_id="synthetic_script",
        terminal_status="ok", evidence_store=store,
    )
    store.publish_success_aliases(sidecar.evidence_id, aliases=[sidecar.alias])
    steps = [{
        "step_id": "widget_step", "status": "ok",
        "evidence_ids": [record.evidence_id, sidecar.evidence_id],
        "step_summary_evidence_id": record.evidence_id, "step_summary": summary,
        "attempt_id": "synthetic_attempt", "checkpoint_id": "synthetic_checkpoint",
        "script_evidence_id": "synthetic_script",
    }]
    plan = AnalysisPlan(
        research_question="How does the synthetic widget vary in a validation cohort?",
        analysis_type="association_study",
        display_labels={"widget_internal": "widget score"},
        steps=[],
    )
    _json(root / "analysis_plan.json", plan.model_dump(mode="json"))
    _json(root / "manifest.json", {"per_step_records": steps})
    _json(root / "run_status.json", {
        "gates": {"execution_complete": True, "analysis_validated": True},
        "manuscript_outcome": {"status": "passed"},
    })
    evidence = "{evidence:widget_summary}"
    scaffold = f"""# Synthetic widget validation in an observational cohort

**Keywords:** widget evaluation, observational analysis, validation cohort, synthetic study

## Abstract

**Background:** Widget evaluation requires transparent reporting in observational analyses.

**Methods:** We assessed widget performance using the registered aggregate summary {evidence}.

**Results:** The validation cohort comprised 240 ICU stays with a recorded widget measurement {evidence}.

**Conclusions:** The analysis describes the widget distribution in the validation cohort.

## Introduction

Transparent reporting of synthetic metrics supports reproducible statistical interpretation [@synth].
The widget was selected as a transparent example for evaluating the reporting workflow.

## Methods

### Study design and cohort
We conducted an observational analysis using a predefined validation cohort {evidence}.

### Variables
The widget score was the registered measurement and event status was recorded separately {evidence}.

### Statistical analysis
The prespecified analysis summarized the distribution of the widget score and reported the contrast estimate {evidence}.

### Software and reproducibility
Analyses used versioned host scripts and registered summary artifacts for reproducibility {evidence}.

## Results

### Cohort characteristics
The validation cohort comprised 240 ICU stays with a recorded widget measurement {evidence}.

### Primary association
The contrast estimate was 0.78 {evidence}.
The prespecified sensitivity estimate was 0.67 for the same contrast in the validation cohort {evidence}.

## Discussion

The analysis describes the observed distribution of the synthetic widget in this cohort.
These findings can guide the design of future validation exercises [@synth].

## Limitations

Independent validation will require a separate sample drawn from a wider population.
The synthetic evaluation also limits generalization to clinical decision making.

## Conclusion

The observed widget distribution provides a descriptive basis for subsequent checks.
Independent cohorts will be needed to evaluate whether the distribution generalizes.
"""
    scaffold += "\n" + render_manuscript_administrative_sections(None)
    (root / "manuscript_scaffold.md").write_text(scaffold, encoding="utf-8")
    linked = store.bind_manuscript(scaffold, per_step_records=steps)
    bound, _, _ = bind_numeric_values(linked, evidence=store, per_step_records=steps)
    (root / "manuscript_scaffold_bound.md").write_text(bound, encoding="utf-8")
    return root


def _replay(root, tmp_path):
    from tools.replay_manuscript_gates import replay_run

    return replay_run(root, scratch=tmp_path)


def _edit_bound(root, before, after):
    bound = root / "manuscript_scaffold_bound.md"
    text = bound.read_text(encoding="utf-8")
    assert before in text
    bound.write_text(text.replace(before, after, 1), encoding="utf-8")


def test_saved_manuscript_passes(archived_run, tmp_path):
    result = _replay(archived_run, tmp_path)
    assert result["outcome"] == "passed"
    assert result["blocking_reasons"] == []
    assert result == _replay(archived_run, tmp_path)
    assert str(archived_run) not in json.dumps(result)


def test_registered_label_leak_blocks(archived_run, tmp_path):
    _edit_bound(archived_run, "The widget score was", "The widget_internal was")
    result = _replay(archived_run, tmp_path)
    assert result["outcome"] == "blocked"
    assert {
        "code": "MANUSCRIPT_REGISTERED_LABEL_LEAK",
        "module": "manuscript_labels",
        "class": "integrity",
    } in result["blocking_reasons"]


def test_mismatched_number_blocks(archived_run, tmp_path):
    _edit_bound(archived_run, "estimate was 0.78", "estimate was 0.99")
    result = _replay(archived_run, tmp_path)
    assert result["outcome"] == "blocked"
    assert any(reason["code"] == "untraced_numerics_present" for reason in result["blocking_reasons"])


def test_number_cannot_borrow_another_registered_binding(archived_run, tmp_path):
    _edit_bound(archived_run, "estimate was 0.78", "estimate was 0.67")
    result = _replay(archived_run, tmp_path)
    assert result["outcome"] == "blocked"
    assert any(reason["code"] == "replay_numeric_binding_mismatch" for reason in result["blocking_reasons"])


def test_snapshot_refuses_symlink_before_open(tmp_path):
    from tools.replay_manuscript_gates import ReplayError, _read_archive_file

    archive_data = tmp_path / "cohort.csv"
    archive_data.touch()
    (tmp_path / "manifest.json").symlink_to(archive_data)
    with pytest.raises(ReplayError, match="replay_unsafe_archive_file"):
        _read_archive_file(tmp_path, Path("manifest.json"))
