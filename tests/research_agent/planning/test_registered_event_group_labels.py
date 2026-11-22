"""Registered events own their display labels across planning and reporting."""

import json
from types import SimpleNamespace

import pytest

from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.canonical_json import canonical_sha256
from easyicu.research_agent.planning.progressive_compiler import compile_progressive_plan
from easyicu.research_agent.planning.progressive_contract import ProgressivePlanSkeleton
from easyicu.research_agent.reporting import readiness, write_phase
from easyicu.research_agent.reporting.manuscript_state import ManuscriptState, render_not_generated
from easyicu.research_agent.reporting.manuscript_tables import validate_manuscript_exposure_labels
from easyicu.research_agent.schema import AnalysisStep, ResearchContext
from easyicu.webserver.agent_pipeline_runs import _gate_from_axes, _readiness_axes


EXPOSURE = "synthetic_flag"
TERM = "synthetic alert with at least 2 points"
DESCRIPTION = "Registered synthetic alert definition"
WRONG_LABEL = "Synthetic alert with at least 1 point"
PROJECTION_BLOCK = "manuscript_table_projection_blocked"


def _context():
    return ResearchContext.model_validate({
        "research_question": "Describe the synthetic alert and the observed outcome by alert group.",
        "cohort": {
            "cohort_name": "synthetic", "database": "synthetic", "n_stays": 120,
            "id_columns": ["stay_key"], "provenance": {"analysis_unit": "icu_stay"},
        },
        "variables": [
            {"name": "stay_key", "dtype": "int64", "role": "id"},
            {
                "name": EXPOSURE, "dtype": "int64", "description": DESCRIPTION,
                "observed_domain": {"is_binary": True, "levels": [0, 1]},
                "observation_semantics": {
                    "kind": "positive_only_event", "representative_column": EXPOSURE,
                    "event_count_column": "alert_count", "measured_column": "alert_recorded",
                },
                "clinical_definition": {
                    "contract_id": "synthetic_alert", "definition": TERM, "version": "synthetic",
                    "source_id": "synthetic_registry", "status": "registered",
                    "validation_status": "synthetic", "canonical_definition": True,
                },
            },
            {
                "name": "result_flag", "dtype": "int64", "role": "outcome",
                "observed_domain": {"is_binary": True, "levels": [0, 1]},
            },
        ],
        "primary_exposure": EXPOSURE, "target_outcome": "result_flag",
        "user_preferences": {"inferred_analysis_family": "descriptive_epidemiology"},
    })


def _compile(context, labels):
    skeleton = ProgressivePlanSkeleton.model_validate({
        "analysis_type": "descriptive_epidemiology",
        "cohort": {"name": "synthetic", "selection_mode": "all_input_rows"},
        "display_labels": [{"key": key, "value": label} for key, label in labels.items()],
        "steps": [
            {
                "step_id": "cohort", "module_id": "cohort_definition",
                "planned_analysis_role": "auxiliary", "raw_inputs": ["stay_key"],
                "objective": "Account for the source cohort.",
            },
            {
                "step_id": "distribution", "module_id": "exposure_outcome_distribution",
                "planned_analysis_role": "primary", "depends_on": ["cohort"],
                "objective": "Summarize the synthetic outcome by alert group.",
                "raw_inputs": [EXPOSURE, "result_flag"],
                "primary_exposure": EXPOSURE, "outcome": "result_flag", "event_level_index": 1,
                "denominator_policy": "all_declared_rows", "missing_exposure_policy": "fail_closed",
                "missing_outcome_policy": "fail_closed",
            },
        ],
        "rationale": "Describe the synthetic cohort and its observed outcome.",
    })
    return compile_progressive_plan(skeleton=skeleton, context=context)


def test_compiler_replaces_the_planners_unregistered_threshold():
    context = _context()
    labels = {
        EXPOSURE: DESCRIPTION,
        f"{EXPOSURE}=0": f"No recorded {TERM} event",
        f"{EXPOSURE}=1": WRONG_LABEL,
        f"{EXPOSURE}=True": WRONG_LABEL,
        "result_flag=1": "Observed outcome",
    }
    plan, receipt = _compile(context, labels)

    assert plan.display_labels == {
        **labels, f"{EXPOSURE}=1": f"Recorded {TERM} event", f"{EXPOSURE}=True": f"Recorded {TERM} event",
    }, "compiled plan retained planner labels for a registered event"
    assert [entry.model_dump() for entry in receipt.display_label_replacements] == [
        {
            "reason_code": "display_label_replaced_by_registered", "key": f"{EXPOSURE}={code}",
            "planner_label": WRONG_LABEL, "registered_label": f"Recorded {TERM} event",
        }
        for code in ("1", "True")
    ]
    assert receipt.analysis_plan_sha256 == canonical_sha256(plan.model_dump(mode="json"))
    validate_manuscript_exposure_labels(plan, context)


def test_compiler_supplies_registered_labels_without_a_planner_label():
    context = _context()
    plan, receipt = _compile(context, {})

    assert plan.display_labels[f"{EXPOSURE}=0"] == f"No recorded {TERM} event"
    assert plan.display_labels[f"{EXPOSURE}=1"] == f"Recorded {TERM} event"
    assert not receipt.display_label_replacements
    validate_manuscript_exposure_labels(plan, context)


def test_corrupted_label_blocks_projection_before_writer(tmp_path, monkeypatch):
    context = _context()
    plan, _ = _compile(context, {
        EXPOSURE: DESCRIPTION,
        f"{EXPOSURE}=0": f"No recorded {TERM} event",
        f"{EXPOSURE}=1": f"Recorded {TERM} event",
    })
    plan = plan.model_copy(update={
        "display_labels": {**plan.display_labels, f"{EXPOSURE}=1": WRONG_LABEL},
        "steps": [*plan.steps, AnalysisStep(
            step_id="preview", intent="Deliver the requested article preview.",
            host_delivery_kind="article_preview",
        )],
    })
    records = [{"step_id": step.step_id, "status": "ok"} for step in plan.execution_steps]
    evidence = EvidenceStore(tmp_path)
    evidence.register_json(kind="log", description="Synthetic activation", payload={},
                           filename="activation.json", evidence_id="user_extension_activation")
    pipeline = SimpleNamespace(_user_extension_activation=SimpleNamespace(receipt={}))
    findings = []
    def unexpected_drafting(*args, **kwargs):
        pytest.fail("writer ran despite the manuscript projection block")

    monkeypatch.setattr(write_phase, "_draft_bind_and_repair_manuscript", unexpected_drafting)
    result = write_phase.run_write_phase(
        pipeline,
        plan_result=SimpleNamespace(
            context=context, agent_context=context, evidence=evidence, findings=findings,
            role_resolver=lambda _: object(), prompt_version=None,
        ),
        execute_result=SimpleNamespace(plan=plan, runtime_state={}, per_step_records=records),
        run_dir=tmp_path, run_id=tmp_path.name, stop_after_analysis=False,
        manuscript_title=None, manuscript_authors=None, run_language="en", emit_progress=lambda *a, **k: None,
    )
    assert result.manuscript_critique.status == "blocked"
    concern, = result.manuscript_critique.concerns
    assert concern == "Grouping label does not match the registered exposure definition"

    gates, _ = readiness.write_readiness_artifacts(
        context=context, plan=plan, findings=findings, per_step_records=records, evidence=evidence,
        run_dir=tmp_path, manuscript_path=result.bound_path, stop_after_analysis=False,
    )
    status = json.loads((tmp_path / "run_status.json").read_text(encoding="utf-8"))
    outcome = status["manuscript_outcome"]
    assert status["analysis_outcome"]["status"] == "completed"
    assert outcome["status"] == "not_passed"
    assert outcome["reason_code"] == PROJECTION_BLOCK
    assert outcome["concern"] == concern
    assert "registered event labels" in outcome["forward_action"]
    assert "host_delivery_failure" not in gates
    assert not gates.get("host_delivery_steps")

    gate = _gate_from_axes(_readiness_axes(tmp_path), pending=False)
    assert gate["status"] == "blocked"
    assert gate["reason"] == PROJECTION_BLOCK
    assert gate["manuscript_outcome"] == outcome
    assert gate["manuscript_detail"] == {key: value for key, value in outcome.items() if key != "status"}

    later_text = render_not_generated(ManuscriptState.blocked("later_writer_failure"), "Later writer failure.")
    active, superseded, _ = readiness.current_validation_findings(
        context=context, plan=plan, findings=findings, per_step_records=records, evidence=evidence,
        run_dir=tmp_path, manuscript_text=later_text,
    )
    assert findings[-1] in superseded
    assert findings[-1] not in active
