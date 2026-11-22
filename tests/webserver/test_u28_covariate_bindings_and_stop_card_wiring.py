"""Failing-first tests for U28 host-derived covariate bindings and operationalization stop card wiring.

Synthetic variable names only (no benchmark names or private data):
- (b) Host-derived covariate bindings produced by runtime projection persist into run
      artifacts and project onto plan_review_summary.host_derived_covariate_bindings
      as user-reviewable rows (unreviewed bindings remain visible).
- (c) Absent or ambiguous exact covariates fail closed with a typed plan_decision_pending
      card projected into plan_review_summary.authorization_questions with executable
      options; after a user selects on the card (PiCopilotService.confirm_plan_decision),
      the card clears and the runtime
      projection succeeds so a plan can be produced.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest

from easyicu.research_agent.planning.sensitivity_authority import (
    PrespecifiedSensitivitySpec,
)
from easyicu.webserver import agent_pipeline_runs, study_contexts
from easyicu.webserver.pi_copilot import (
    plan_decisions,
    plan_review_progress,
    service as service_module,
    tools,
)
from easyicu.webserver.pi_copilot.contracts import (
    AuthorityBinding,
    PiSessionRecord,
    ToolExecutionContext,
)
from easyicu.webserver.pi_copilot.workflow import (
    _enrich_plan_review,
    build_research_workflow_snapshot,
)
from easyicu.webserver.scientific_runtime_projection import (
    WebScientificRuntimeProjectionError,
    compile_web_scientific_runtime_projection,
)
from tests.support.covariate_decisions import assert_covariate_omission_option


def _landmark_specs() -> tuple[PrespecifiedSensitivitySpec, ...]:
    return (
        PrespecifiedSensitivitySpec.model_validate(
            {
                "spec_id": "landmark_24h_u28",
                "axis": "timing",
                "strategy": "landmark",
                "landmark_hours": 24,
                "require_alive_at_landmark": True,
                "exclude_negative_event_times": True,
                "event_time_variable": "death_time_hours",
                "observation_duration_variable": "hospital_followup_time_hours",
                "observation_duration_unit": "hours",
            }
        ),
    )


def _write_universe(tmp_path: Path, columns: dict[str, list[Any]]) -> Path:
    path = tmp_path / "syn_universe.parquet"
    pd.DataFrame(columns).to_parquet(path, index=False)
    return path


def _base_columns() -> dict[str, list[Any]]:
    return {
        "syn_exposure": [False, True, False, True],
        "death": [0, 1, 0, 1],
        "death_time_hours": [float("nan"), 48.0, float("nan"), 72.0],
        "hospital_followup_time_hours": [96.0, 48.0, 120.0, 72.0],
        "syn_age": [55.0, 67.0, 48.0, 74.0],
    }


def _study_payload(
    *,
    study_id: str,
    covariates: list[str],
    operationalizations: dict[str, str] | None = None,
) -> dict[str, Any]:
    return {
        "id": study_id,
        "question": f"Assess syn_exposure with death adjusted for {', '.join(covariates)}.",
        "primary_exposure": "syn_exposure",
        "outcome": "death",
        "covariates": list(covariates),
        "covariate_selection": "exact",
        "covariate_authority": "user",
        "covariate_rationales": {
            cov: "Synthetic baseline confounder." for cov in covariates
        },
        "covariate_temporal_roles": {cov: "baseline_static" for cov in covariates},
        "covariate_operationalizations": dict(operationalizations or {}),
        "execution_concepts": {
            "primary_exposure": "syn_exposure",
            "outcome": "death",
            "covariates": list(covariates),
        },
        "analysis_design": {
            "analysis_family": "association_study",
            "analysis_unit": "icu_stay",
            "variance_estimator": "model_based",
        },
        "data_source": {"database": "miiv"},
    }


def _wire_service_for_run(
    monkeypatch: pytest.MonkeyPatch,
    *,
    project_root: Path,
    run_dir: Path,
    study: dict[str, Any],
    run_id: str,
) -> tuple[service_module.PiCopilotService, PiSessionRecord, dict[str, Any], dict[str, Any]]:
    manifest = json.loads((run_dir / "source_run_manifest.json").read_text(encoding="utf-8"))
    qg = json.loads((run_dir / "quality_gate.json").read_text(encoding="utf-8"))
    payloads = {
        "source_run_manifest.json": manifest,
        "quality_gate.json": qg,
    }
    run_row = {
        "run_id": run_id,
        "study_id": study["id"],
        "project_dir": str(run_dir),
        "run_type": "full",
        "engine": "easyicu.research_agent.pipeline",
        "run_status": manifest.get("status", "failed"),
        "gate_status": qg["gate"]["status"],
        "gate_reason": qg["gate"]["reason"],
        "scientific_configuration_sha256": study_contexts.scientific_configuration_sha256(study),
        "artifact_names": ["source_run_manifest.json", "quality_gate.json"],
    }
    monkeypatch.setattr(service_module, "research_pipeline_project_root", lambda _sid=None: project_root)
    monkeypatch.setattr(service_module, "list_bound_run_history", lambda **_kw: [run_row])
    monkeypatch.setattr(tools, "research_pipeline_project_root", lambda _sid=None: project_root)
    monkeypatch.setattr(tools, "list_bound_run_history", lambda **_kw: [run_row])
    monkeypatch.setattr(
        service_module.agent_runs,
        "read_run_review",
        lambda _p: {"ok": True, "project_dir": str(run_dir), "artifact_payloads": payloads},
    )
    monkeypatch.setattr(
        tools.agent_runs,
        "read_run_review",
        lambda _p: {"ok": True, "project_dir": str(run_dir), "artifact_payloads": payloads},
    )

    service = service_module.PiCopilotService.__new__(service_module.PiCopilotService)
    record = PiSessionRecord(
        session_id=f"sess-{run_id}",
        project_id=str(study["id"]),
        agent_mode="research",
        binding=AuthorityBinding(
            study_context_id=str(study["id"]),
            study_revision=int(study["revision"]),
            run_id=run_id,
        ),
    )
    monkeypatch.setattr(service, "_scoped_record", lambda *a, **kw: record)
    monkeypatch.setattr(service, "_stale_details", lambda *a: {})
    monkeypatch.setattr(service, "_save_record", lambda *a: None)
    monkeypatch.setattr(
        service,
        "_binding_for_context",
        lambda ctx, run_id=None: AuthorityBinding(
            study_context_id=str(ctx["id"]),
            study_revision=int(ctx["revision"]),
            run_id=run_id or record.binding.run_id,
        ),
    )
    return service, record, run_row, payloads


def test_host_derived_covariate_bindings_persist_and_project_onto_plan_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_root = tmp_path / "state"
    state_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(study_contexts, "_CONFIG_PATH", state_root / "contexts.json")

    universe = _write_universe(
        tmp_path,
        {**_base_columns(), "syn_comorb_index": [1.0, 2.0, 1.0, 3.0]},
    )
    study = study_contexts.upsert_context(
        _study_payload(
            study_id="study-u28-host-derived",
            covariates=["syn_age", "Syn-Comorb-Index"],
            operationalizations={"Syn-Comorb-Index": "Syn-Comorb-Index"},
        ),
        active=True,
    )
    digest = study_contexts.scientific_configuration_sha256(study)

    projection = compile_web_scientific_runtime_projection(
        study=study,
        sensitivity_specs=_landmark_specs(),
        primary_exposure="syn_exposure",
        primary_exposure_source="syn_exposure",
        target_outcome="death",
        declared_covariates=("syn_age", "Syn-Comorb-Index"),
        covariate_operationalizations=study["covariate_operationalizations"],
        target_is_event_status=True,
        universe_path=universe,
        scientific_configuration_sha256=digest,
    )
    assert projection is not None
    assert len(projection.host_derived_covariate_bindings) == 1

    wrapper_dir = tmp_path / "run_host_derived_01"
    acquisition = SimpleNamespace(
        selection=SimpleNamespace(selected_concepts=["syn_exposure", "death", "syn_age", "syn_comorb_index"]),
        materialized_concepts=["syn_exposure", "death", "syn_age", "syn_comorb_index"],
        coverage=SimpleNamespace(sufficient=True),
    )
    agent_pipeline_runs._write_projection(
        wrapper_dir=wrapper_dir,
        study=study,
        provider={"provider": "synthetic", "model": "synthetic-m1"},
        acquisition=acquisition,
        run_dir=None,
        pending=None,
        host_derived_covariate_bindings=projection.host_derived_covariate_bindings,
    )

    manifest = json.loads((wrapper_dir / "source_run_manifest.json").read_text(encoding="utf-8"))
    run_context = json.loads((wrapper_dir / "run_context.json").read_text(encoding="utf-8"))
    assert "host_derived_covariate_bindings" in manifest
    assert "host_derived_covariate_bindings" in run_context
    assert manifest["host_derived_covariate_bindings"][0]["declared"] == "Syn-Comorb-Index"
    assert manifest["host_derived_covariate_bindings"][0]["materialized"] == "syn_comorb_index"
    assert manifest["host_derived_covariate_bindings"][0]["source"] == "host_derived"
    assert manifest["host_derived_covariate_bindings"][0]["user_reviewed"] is False

    # Workflow snapshot + enrichment exposes reviewable rows on plan_review_summary.
    run_row = {
        "run_id": wrapper_dir.name,
        "study_id": study["id"],
        "project_dir": str(wrapper_dir),
        "run_type": "full",
        "engine": "easyicu.research_agent.pipeline",
        "run_status": "human_review_pending",
        "gate_status": "blocked",
        "gate_reason": "human_plan_review_required",
        "scientific_configuration_sha256": digest,
        "artifact_names": ["source_run_manifest.json", "run_context.json"],
    }
    review_authority = {
        "run_id": wrapper_dir.name,
        "study_id": study["id"],
        "scientific_configuration_sha256": digest,
        "resumable_here": True,
        "plan_approval_allowed": True,
        "requests": [
            {
                "review_id": "rev_1",
                "kind": "plan_review",
                "reason_code": "operator_plan_approval_required",
                "approval_allowed": True,
            }
        ],
        "scientific_plan_review": {"status": "approved", "findings": []},
        "host_derived_covariate_bindings": manifest["host_derived_covariate_bindings"],
    }
    snapshot = build_research_workflow_snapshot(
        study=study,
        active_export_present=True,
        active_job=None,
        latest_run=run_row,
        plan_review_authority=review_authority,
    )
    enriched = _enrich_plan_review(
        snapshot,
        study=study,
        review={
            "project_dir": str(wrapper_dir),
            "artifact_payloads": {
                "source_run_manifest.json": manifest,
                "run_context.json": run_context,
                "agent_plan.json": {"steps": [], "design_selection": {"candidates": []}},
                "scientific_plan_review.json": {"status": "approved", "findings": []},
            },
        },
        run=run_row,
    )
    card_bindings = (enriched.plan_review_summary or {}).get("host_derived_covariate_bindings")
    assert isinstance(card_bindings, list) and len(card_bindings) == 1
    row = card_bindings[0]
    assert row["declared"] == "Syn-Comorb-Index"
    assert row["materialized"] == "syn_comorb_index"
    assert row["source"] == "host_derived"
    assert row["resolution_basis"] == "normalized_concept_id"
    assert row["user_reviewed"] is False
    assert "Syn-Comorb-Index" in row["note_en"]
    assert "syn_comorb_index" in row["note_en"]


def test_ambiguous_covariate_stop_projects_card_and_typed_button_enables_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_root = tmp_path / "state"
    state_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(study_contexts, "_CONFIG_PATH", state_root / "contexts.json")
    monkeypatch.setattr(plan_review_progress.state_paths, "state_root", lambda: state_root)

    universe = _write_universe(
        tmp_path,
        {
            **_base_columns(),
            "syn_panel_first": [1.1, 2.2, 1.5, 3.0],
            "syn_panel_max": [1.9, 2.8, 2.1, 3.7],
        },
    )
    study = study_contexts.upsert_context(
        _study_payload(
            study_id="study-u28-cov-ambig",
            covariates=["syn_age", "syn_panel"],
        ),
        active=True,
    )
    digest = study_contexts.scientific_configuration_sha256(study)

    with pytest.raises(WebScientificRuntimeProjectionError) as caught:
        compile_web_scientific_runtime_projection(
            study=study,
            sensitivity_specs=_landmark_specs(),
            primary_exposure="syn_exposure",
            primary_exposure_source="syn_exposure",
            target_outcome="death",
            declared_covariates=("syn_age", "syn_panel"),
            covariate_operationalizations={},
            target_is_event_status=True,
            universe_path=universe,
            scientific_configuration_sha256=digest,
        )
    assert caught.value.code == "web_covariate_operationalization_required"

    pipeline_err = agent_pipeline_runs.ResearchPipelineRunError(
        caught.value.code,
        str(caught.value),
        details=caught.value.details,
    )
    project_root = state_root / "runs" / study["id"]
    run_dir = project_root / "run_u28_cov_ambig_01"
    run_dir.mkdir(parents=True, exist_ok=True)
    agent_pipeline_runs._record_pipeline_failure(
        wrapper_dir=run_dir,
        study=study,
        provider={},
        exc=pipeline_err,
        code=pipeline_err.code,
        execution_retry_id=None,
    )

    stop_result = plan_decisions.covariate_operationalization_stop_result(run_dir)
    assert stop_result is not None
    assert stop_result["status"] == "plan_decision_pending"

    service, record, run_row, payloads = _wire_service_for_run(
        monkeypatch,
        project_root=project_root,
        run_dir=run_dir,
        study=study,
        run_id=run_dir.name,
    )

    snapshot = build_research_workflow_snapshot(
        study=study,
        active_export_present=True,
        active_job=None,
        latest_run=run_row,
    )
    enriched = _enrich_plan_review(
        snapshot,
        study=study,
        review={"project_dir": str(run_dir), "artifact_payloads": payloads},
        run=run_row,
    )
    assert enriched.next_action_code == "plan_scientific_changes_required"
    assert enriched.plan_execution_ready is False
    questions = (enriched.plan_review_summary or {}).get("authorization_questions") or []
    assert len(questions) == 1
    q = questions[0]
    assert q["code"] == plan_decisions.COVARIATE_OPERATIONALIZATION_DECISION
    assert q["requires_user_authorization"] is True
    option_ids = [opt["option_id"] for opt in q["decision_context"]["options"]]
    assert "bind_column__syn_panel__syn_panel_first" in option_ids
    assert "bind_column__syn_panel__syn_panel_max" in option_ids
    assert_covariate_omission_option(q["decision_context"]["options"], ["syn_panel"])

    # User clicks typed bind option via PiCopilotService.confirm_plan_decision.
    receipt = service.confirm_plan_decision(
        record.session_id,
        project_id=record.project_id,
        decision_code=plan_decisions.COVARIATE_OPERATIONALIZATION_DECISION,
        option_id="bind_column__syn_panel__syn_panel_first",
        expected_revision=int(study["revision"]),
        run_id=run_dir.name,
        card_sha256=q["decision_context"]["card_sha256"],
    )
    assert receipt["code"] == "plan_decision_confirmed"
    assert receipt["next_action"] == "replan"

    updated = study_contexts.get_context(study["id"])
    assert updated is not None
    assert updated["covariate_operationalizations"]["syn_panel"] == "syn_panel_first"

    # Re-projecting clears the covariate decision card.
    after_snapshot = build_research_workflow_snapshot(
        study=updated,
        active_export_present=True,
        active_job=None,
        latest_run=run_row,
    )
    after_enriched = _enrich_plan_review(
        after_snapshot,
        study=updated,
        review={"project_dir": str(run_dir), "artifact_payloads": payloads},
        run=run_row,
    )
    after_questions = (after_enriched.plan_review_summary or {}).get("authorization_questions") or []
    assert not any(
        item.get("code") == plan_decisions.COVARIATE_OPERATIONALIZATION_DECISION
        for item in after_questions
    )

    # Re-running runtime projection with the recorded choice succeeds so a plan can be produced.
    next_projection = compile_web_scientific_runtime_projection(
        study=updated,
        sensitivity_specs=_landmark_specs(),
        primary_exposure="syn_exposure",
        primary_exposure_source="syn_exposure",
        target_outcome="death",
        declared_covariates=tuple(updated["covariates"]),
        covariate_operationalizations=dict(updated["covariate_operationalizations"]),
        target_is_event_status=True,
        universe_path=universe,
        scientific_configuration_sha256=study_contexts.scientific_configuration_sha256(updated),
    )
    assert next_projection is not None
    assert next_projection.authority["required_adjustment_columns"] == [
        "syn_age",
        "syn_panel_first",
    ]


def test_absent_covariate_omission_blocks_chat_and_typed_click_enables_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_root = tmp_path / "state"
    state_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(study_contexts, "_CONFIG_PATH", state_root / "contexts.json")
    monkeypatch.setattr(plan_review_progress.state_paths, "state_root", lambda: state_root)

    universe = _write_universe(tmp_path, _base_columns())
    study = study_contexts.upsert_context(
        _study_payload(
            study_id="study-u28-cov-absent",
            covariates=["syn_age", "syn_absent_cov"],
        ),
        active=True,
    )
    digest = study_contexts.scientific_configuration_sha256(study)

    with pytest.raises(WebScientificRuntimeProjectionError) as caught:
        compile_web_scientific_runtime_projection(
            study=study,
            sensitivity_specs=_landmark_specs(),
            primary_exposure="syn_exposure",
            primary_exposure_source="syn_exposure",
            target_outcome="death",
            declared_covariates=("syn_age", "syn_absent_cov"),
            covariate_operationalizations={},
            target_is_event_status=True,
            universe_path=universe,
            scientific_configuration_sha256=digest,
        )
    pipeline_err = agent_pipeline_runs.ResearchPipelineRunError(
        caught.value.code,
        str(caught.value),
        details=caught.value.details,
    )
    project_root = state_root / "runs" / study["id"]
    run_dir = project_root / "run_u28_cov_absent_01"
    run_dir.mkdir(parents=True, exist_ok=True)
    agent_pipeline_runs._record_pipeline_failure(
        wrapper_dir=run_dir,
        study=study,
        provider={},
        exc=pipeline_err,
        code=pipeline_err.code,
        execution_retry_id=None,
    )

    service, record, run_row, payloads = _wire_service_for_run(
        monkeypatch,
        project_root=project_root,
        run_dir=run_dir,
        study=study,
        run_id=run_dir.name,
    )
    snapshot = build_research_workflow_snapshot(
        study=study,
        active_export_present=True,
        active_job=None,
        latest_run=run_row,
    )
    enriched = _enrich_plan_review(
        snapshot,
        study=study,
        review={"project_dir": str(run_dir), "artifact_payloads": payloads},
        run=run_row,
    )
    (q,) = (enriched.plan_review_summary or {}).get("authorization_questions") or ()
    option_ids = [opt["option_id"] for opt in q["decision_context"]["options"]]
    assert not any(oid.startswith("bind_column__") for oid in option_ids)
    omission = assert_covariate_omission_option(q["decision_context"]["options"], ["syn_absent_cov"])

    tool_ctx = ToolExecutionContext(
        session=record,
        user_message="",
        allowed_actions={"configure"},
        confirm_plan_decision=lambda **kw: service.confirm_plan_decision(
            record.session_id,
            project_id=record.project_id,
            expected_revision=int(study["revision"]),
            run_id=run_dir.name,
            **kw,
        ),
    )
    choice = {
        "decision_code": plan_decisions.COVARIATE_OPERATIONALIZATION_DECISION,
        "option_id": omission,
        "card_sha256": q["decision_context"]["card_sha256"],
    }
    res = tools.execute_tool("easyicu_confirm_plan_decision", choice, tool_ctx)
    assert res["status"] == "blocked"
    assert res["code"] == "plan_decision_card_click_required"
    assert study_contexts.get_context(study["id"]) == study

    receipt = service.confirm_plan_decision(
        record.session_id,
        project_id=record.project_id,
        expected_revision=int(study["revision"]),
        run_id=run_dir.name,
        **choice,
    )
    assert receipt["code"] == "plan_decision_confirmed"
    assert receipt["next_action"] == "replan"
    updated = study_contexts.get_context(study["id"])
    assert updated is not None
    assert updated["covariates"] == ["syn_age"]
    assert updated["confirmations"][plan_decisions.COVARIATE_DROPPED_LIMITATION_KEY] is True
    assert updated["covariate_operationalization_omissions"] == {"syn_absent_cov": "absent"}
    assert plan_decisions.pending_covariate_operationalization_question(updated, payloads) is None

    next_projection = compile_web_scientific_runtime_projection(
        study=updated,
        sensitivity_specs=_landmark_specs(),
        primary_exposure="syn_exposure",
        primary_exposure_source="syn_exposure",
        target_outcome="death",
        declared_covariates=tuple(updated["covariates"]),
        covariate_operationalizations=dict(updated["covariate_operationalizations"]),
        target_is_event_status=True,
        universe_path=universe,
        scientific_configuration_sha256=study_contexts.scientific_configuration_sha256(updated),
    )
    assert next_projection is not None
    assert next_projection.authority["required_adjustment_columns"] == ["syn_age"]
