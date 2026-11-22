"""Synthetic contracts for the current-tip manuscript replay."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.authority.result_envelope_sidecar import publish_terminal_step_result_envelope_sidecar
from easyicu.research_agent.contracts.exposure_group_rules import (
    EXPOSURE_GROUP_CONTRASTS_KEY,
    EXPOSURE_GROUP_LABELS_KEY,
    planned_group_column,
)
from easyicu.research_agent.reporting.administrative_authority import (
    render_manuscript_administrative_sections,
)
from easyicu.research_agent.contracts.result_envelope import normalize_step_result_shadow
from easyicu.research_agent.reporting.manuscript_post import bind_numeric_values
from easyicu.research_agent.schema import AnalysisPlan, CohortDescriptor, ResearchContext
from tools import calibrate_manuscript_replay as calibration
from tools import replay_manuscript_gates as replay


@pytest.fixture
def archive(tmp_path):
    root = tmp_path / "archive"
    root.mkdir()
    evidence = EvidenceStore(root, enforcement_mode="strict")
    summary = {"cohort_n": 280, "mean_age": 0.73}
    record = evidence.register_json(
        kind="statistic", description="Synthetic aggregate summary",
        payload=summary, filename="step_summary.json", evidence_id="gauge_summary",
        produced_by_step="gauges",
    )
    evidence.register_step_summary_numerics(
        step_id="gauges", evidence_id=record.evidence_id, summary=summary,
    )
    envelope = normalize_step_result_shadow(
        step_id="gauges", step_summary=summary, output_dir=root, status="ok",
    )
    sidecar = publish_terminal_step_result_envelope_sidecar(
        snapshot_envelope=envelope, step_id="gauges", attempt_id="synthetic_attempt",
        checkpoint_id="synthetic_checkpoint", script_evidence_id="synthetic_script",
        terminal_status="ok", evidence_store=evidence,
    )
    evidence.publish_success_aliases(sidecar.evidence_id, aliases=[sidecar.alias])
    steps = [{
        "step_id": "gauges", "status": "ok", "evidence_ids": [record.evidence_id, sidecar.evidence_id],
        "step_summary_evidence_id": record.evidence_id, "step_summary": summary,
        "attempt_id": "synthetic_attempt", "checkpoint_id": "synthetic_checkpoint",
        "script_evidence_id": "synthetic_script",
    }]
    plan = AnalysisPlan(
        research_question="How does the gauge vary in the observation sample?",
        display_labels={"gauge_internal": "gauge reading"}, steps=[],
    )
    evidence.register_json(
        kind="log", description="Synthetic plan", payload=plan.model_dump(mode="json"),
        filename="analysis_plan.json", evidence_id="analysis_plan", producer="pipeline",
        generation_mode="system",
    )
    evidence.register_json(
        kind="log", description="Synthetic literature", filename="literature_bundle.json",
        evidence_id="literature_bundle", producer="pipeline", generation_mode="system",
        payload={
            "research_question": plan.research_question,
            "citations": [{"key": "gauges", "title": "Gauge documentation", "year": "2010",
                           "doi": "10.0000/synthetic.gauge"}],
            "screening_decisions": [{"citation_key": "gauges", "disposition": "include",
                                     "source": "synthetic", "evidence_role": "definition",
                                     "rationale": "Synthetic definition"}],
        },
    )
    (root / "analysis_plan.json").write_text(plan.model_dump_json())
    (root / "manifest.json").write_text(json.dumps({"per_step_records": steps}))
    (root / "run_status.json").write_text(json.dumps({
        "gates": {"execution_complete": True, "analysis_validated": True},
        "manuscript_outcome": {"status": "passed"},
    }))
    cite = "{evidence:gauge_summary}"
    scaffold = f"""# Gauge measurements in a synthetic observation sample

**Keywords:** gauge measurement, descriptive analysis, sample, observation

## Abstract

**Background:** Gauge measurements require transparent reporting in observational analyses.

**Methods:** We examined gauge measurements in a synthetic sample {cite}.

**Results:** The cohort included 280 observations {cite}.

**Conclusions:** This study describes baseline characteristics.

## Introduction

Transparent reporting of synthetic measurements supports reproducible interpretation [@gauges].
The gauge provides an example of measurement reporting.

## Methods

### Study design and cohort
We used a predefined synthetic sample {cite}.

### Variables
The gauge reading was the recorded measurement {cite}.

### Statistical analysis
The summary describes the distribution of the gauge reading {cite}.

### Software and reproducibility
We documented the analysis using registered summary artifacts [@gauges] {cite}.

## Results

### Cohort characteristics
The sample contained 280 observations {cite}.

### Primary association
The mean age was 0.73 {cite}.

## Discussion

The analysis describes the observed distribution of the gauge reading.
Synthetic observations provide a starting point for subsequent validation [@gauges].

## Limitations

Independent validation will require a separate sample drawn from a wider population.
Synthetic observations limit generalization to other populations.

## Conclusion

Independent validation is required.
"""
    scaffold += "\n" + render_manuscript_administrative_sections(None)
    bound, _, _ = bind_numeric_values(
        evidence.bind_manuscript(scaffold, per_step_records=steps),
        evidence=evidence, per_step_records=steps,
    )
    (root / "manuscript_scaffold_bound.md").write_text(bound)
    return evidence


def _edit(archive, before, after):
    path = archive.root / "manuscript_scaffold_bound.md"
    text = path.read_text()
    assert before in text
    path.write_text(text.replace(before, after, 1))


def _current(archive, scratch):
    return replay.replay_run(archive.root, scratch=scratch, explain=True, repair=True)


def test_current_tip_repairs_registered_label_leak(archive, tmp_path):
    _edit(archive, "The gauge reading was", "The gauge_internal was")
    result = _current(archive, tmp_path)
    assert result["outcome"] in {"passed", "draft_with_open_items"}, result["blocking_reasons"]
    assert result["input"] == "host_repair"
    assert result["blocking_reasons"] == []
    assert "gauge_internal" not in json.dumps(result)


def test_current_tip_cannot_repair_away_unbound_number(archive, tmp_path):
    _edit(archive, "The gauge reading was", "The gauge_internal was")
    _edit(archive, "mean age was 0.73", "mean age was 0.89")
    result = _current(archive, tmp_path)
    assert result["outcome"] == "blocked"
    assert not result.get("replay_limitations")
    assert "untraced_numerics_present" in {reason["code"] for reason in result["blocking_reasons"]}


def test_current_tip_reports_unavailable_critic_during_host_repair(archive, tmp_path):
    _edit(archive, "The gauge reading was", "The gauge_internal was")
    result = _current(archive, tmp_path)
    assert {"code": "replay_llm_call_required", "role": "critic"} in result["replay_limitations"]
    assert result["outcome"] in {"draft_with_open_items", "replay_llm_call_required"}
    assert not result["blocking_reasons"]


def _old_grouped_context(archive, *, with_declaration):
    parameters = {
        "concept": "gauge", "scale": "nominal", "window": None,
        "groups": [
            {"id": "g1", "rule": {"summary": "first", "op": "<", "value": 5, "unit": "unitless"}},
            {"id": "g2", "rule": "otherwise"},
        ],
        "source_columns": {"first": "gauge_reading"}, "unmeasured": "exclude",
    }
    contrast = {"reference": 1, "contrast": 2}
    provenance = {EXPOSURE_GROUP_CONTRASTS_KEY: [{"variable": "gauge_band", **contrast}]}
    if with_declaration:
        declaration = planned_group_column(
            variable="gauge_band", parameters=parameters, labels={"g1": "Lower", "g2": "Higher"},
            compared=contrast, groupings_record_sha256="a" * 64,
        )
        provenance["exposure_groups"] = [declaration.record()]
    context = ResearchContext(
        research_question="How does the gauge vary in the observation sample?",
        cohort=CohortDescriptor(cohort_name="synthetic", database="synthetic", n_stays=280, provenance=provenance),
        variables=[],
    )
    archive.register_json(
        kind="log", description="Synthetic registered context", payload=context.model_dump(mode="json"),
        filename="research_context.json", evidence_id="research_context", producer="pipeline",
        generation_mode="system",
    )
    (archive.root / "research_context.json").write_text(context.model_dump_json())


def test_current_tip_backfills_grouping_from_registered_plan_declaration(archive, tmp_path, monkeypatch):
    _old_grouped_context(archive, with_declaration=True)
    original = (archive.root / "research_context.json").read_bytes()
    audit = replay._audit_candidate
    group_labels = []

    def observe(root, text, origin, evidence, steps, plan, context, *args, **kwargs):
        group_labels.extend(context.cohort.provenance.get(EXPOSURE_GROUP_LABELS_KEY, ()))
        return audit(root, text, origin, evidence, steps, plan, context, *args, **kwargs)

    monkeypatch.setattr(replay, "_audit_candidate", observe)
    result = _current(archive, tmp_path)
    assert result["explanation"]["backfilled"] == [f"cohort.provenance.{EXPOSURE_GROUP_LABELS_KEY}"]
    assert [row["levels"] for row in group_labels] == [json.loads(original)["cohort"]["provenance"]["exposure_groups"][0]["labels"]]
    assert result["outcome"] in {"passed", "draft_with_open_items"}
    assert (archive.root / "research_context.json").read_bytes() == original


def test_current_tip_names_unrecoverable_grouping_field(archive, tmp_path):
    _old_grouped_context(archive, with_declaration=False)
    result = _current(archive, tmp_path)
    assert result["outcome"] == "legacy_evidence_incompatible"
    assert result["explanation"]["missing_fields"] == [{
        "field": f"cohort.provenance.{EXPOSURE_GROUP_LABELS_KEY}",
        "registered_object": "research_context",
    }]
    assert not result["blocking_reasons"]


def test_calibration_selects_audit_only_at_producing_tip(tmp_path, monkeypatch):
    modes = []

    def child(args, **kwargs):
        modes.append("--audit-only" in args)
        Path(args[args.index("--output") + 1]).write_text(json.dumps({"schema_version": replay._SCHEMA, "runs": []}))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(calibration.subprocess, "run", child)
    calibration._run_replay(tmp_path / "producing", tmp_path, "own", {}, tmp_path / "proofs")
    calibration._run_replay(calibration._REPO, tmp_path, "current", {}, tmp_path / "proofs")
    assert modes == [True, False]


def test_comparison_does_not_treat_replay_limits_as_gate_blocks():
    base = {"runs": [
        {"run_id": name, "outcome": "passed", "blocking_reasons": []}
        for name in ("legacy", "model", "integrity")
    ]}
    current = {"runs": [
        {"run_id": "legacy", "outcome": "legacy_evidence_incompatible", "blocking_reasons": []},
        {"run_id": "model", "outcome": "replay_llm_call_required", "blocking_reasons": []},
        {"run_id": "integrity", "outcome": "blocked", "blocking_reasons": []},
    ]}
    diff = replay.compare_replays(base, current)
    assert diff["newly_blocked"] == ["integrity"]
    assert diff["legacy_evidence_incompatible"] == ["legacy"]
    assert diff["replay_llm_call_required"] == ["model"]
    assert diff["replay_limit_counts"] == {"legacy_evidence_incompatible": 1, "replay_llm_call_required": 1}
