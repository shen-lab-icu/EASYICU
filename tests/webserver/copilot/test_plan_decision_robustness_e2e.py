"""End-to-end plan-review decision flow for robustness & user-authorization stops (U12).

Verifies with synthetic studies (no benchmark variables or private tables):
1. Button path: empty robustness variant menu stops at ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE
   -> workflow exposes two typed options -> confirm_plan_decision records typed decision ->
   pending_authorization_questions becomes empty -> re-review on updated StudyContext becomes
   approvable (analysis_only) -> workflow exposes operator_plan_approval_required -> approval
   resumes execution via fake runner -> report limitations include the recorded robustness limitation.
2. Chat path: agent-facing tool ``easyicu_confirm_plan_decision`` records the exact same typed
   decision through the same owner, requires the Configure grant, invalidates turn authority,
   and never approves plan execution.
3. Negative checks: approval without the typed decision is refused; ambiguous/invalid/prefill-only
   option ids record nothing; scientifically unexecutable blockers expose forward prefill options
   and cannot be waived via confirm_plan_decision.
4. Shared mechanism coverage: ROBUSTNESS_AXES_TOO_NARROW and the remaining dead-end
   ``requires_user_authorization=True`` findings expose typed options and follow the same contract.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from easyicu.research_agent.authority.evidence_store import (
    EvidenceEnforcementMode,
    EvidenceStore,
)
from easyicu.research_agent.canonical_json import canonical_sha256
from easyicu.research_agent.contracts.endpoint import EndpointSpec
from easyicu.research_agent.contracts.model_terms import ModelTermSpec
from easyicu.research_agent.authority.plan_review import (
    HumanReviewRequest,
    PlanReviewAuthority,
)
from easyicu.research_agent.orchestration.scientific_plan_review_gate import (
    SCIENTIFIC_PLAN_REVIEW_EVIDENCE_ID,
)
from easyicu.research_agent.planning.cohort_contract import CohortDefinition
from easyicu.research_agent.planning.design_selection import (
    ResearchDesignCandidate,
    ResearchDesignSelection,
)
from easyicu.research_agent.planning.robustness_contract import RobustnessSpec
from easyicu.research_agent.planning.robustness_variant_menu import build_variant_menu
from easyicu.research_agent.planning.scientific_review import (
    build_plan_scientific_review,
)
from easyicu.research_agent.reporting.manuscript_method_facts import (
    place_manuscript_method_facts,
)
from easyicu.research_agent.reporting.plan_review_limitations import (
    PLAN_REVIEW_LIMITATION_SENTENCES,
    audit_bound_plan_review_limitations,
    writer_plan_review_limitations,
)
from easyicu.research_agent.schema import (
    AnalysisPlan,
    AnalysisStep,
    CohortDescriptor,
    ConceptDescriptor,
    PlannedModelRequirement,
    ResearchContext,
    UserPreferences,
    VariableRole,
)
from easyicu.webserver import agent_pipeline_runs, study_contexts
from easyicu.webserver.agent_review_recovery import PendingReviewEntry
from easyicu.webserver.app import app
from easyicu.webserver.pi_copilot import (
    plan_decisions,
    plan_review_progress,
    service as service_module,
    tools,
    workflow as workflow_module,
)
from easyicu.webserver.pi_copilot.contracts import (
    AuthorityBinding,
    PiCopilotError,
    PiSessionRecord,
    ToolExecutionContext,
)
from easyicu.webserver.routes import pi_copilot as pi_copilot_route

SYNTHETIC_MODEL_VARS = ["marker_flag", "event_flag", "cov_a", "cov_b"]


def _synthetic_empty_menu_context(
    *, confirmations: dict[str, bool] | None = None, covariate_selection: str | None = None,
    covariates: list[str] | None = None,
    covariate_rationales: dict[str, str] | None = None,
    covariate_temporal_roles: dict[str, str] | None = None,
) -> ResearchContext:
    variables = [
        ConceptDescriptor(
            name="marker_flag",
            role=VariableRole.INTERVENTION,
            dtype="int64",
            observed_domain={"n_unique": 2, "is_binary": True, "levels": [0, 1]},
        ),
        ConceptDescriptor(
            name="event_flag",
            role=VariableRole.OUTCOME,
            dtype="int64",
            description="In-hospital binary study outcome during hospital stay.",
            analysis_window="whole_hospital_stay",
            observed_domain={"n_unique": 2, "is_binary": True, "levels": [0, 1]},
        ),
        ConceptDescriptor(
            name="cov_a",
            role=VariableRole.DEMOGRAPHIC,
            dtype="float64",
            observed_domain={"n_unique": 40, "min": 20.0, "max": 85.0},
        ),
        ConceptDescriptor(
            name="cov_b",
            role=VariableRole.DEMOGRAPHIC,
            dtype="object",
            observed_domain={"n_unique": 2, "is_binary": False, "levels": ["L0", "L1"]},
        ),
    ]
    constraints: dict[str, Any] = {
        "cohort": {"exclude_readmissions": True},
        "stated_adjustments": [
            {
                "variable": name,
                "concept": name,
                "words": f"adjusted for {name}",
                "source_status": "available",
            }
            for name in ("cov_a", "cov_b")
        ],
    }
    if confirmations:
        constraints["confirmations"] = dict(confirmations)
    prefs_kwargs: dict[str, Any] = {
        "inferred_analysis_family": "association_study",
        "covariate_selection": covariate_selection or "exact",
        "covariates": list(covariates) if covariates is not None else ["cov_a", "cov_b"],
        "covariate_rationales": (
            dict(covariate_rationales)
            if covariate_rationales is not None
            else {
                "cov_a": "Baseline clinical severity confounder measured at ICU admission.",
                "cov_b": "Baseline demographic confounder fixed before ICU admission.",
            }
        ),
        "covariate_temporal_roles": (
            dict(covariate_temporal_roles)
            if covariate_temporal_roles is not None
            else {
                "cov_a": "baseline_static",
                "cov_b": "baseline_static",
            }
        ),
        "data_constraints": json.dumps(constraints),
    }
    return ResearchContext(
        research_question=(
            "Estimate the association between marker_flag and event_flag "
            "adjusted for cov_a and cov_b."
        ),
        cohort=CohortDescriptor(
            cohort_name="synthetic_empty_menu_cohort",
            database="miiv",
            n_stays=180,
            n_patients=180,
            id_columns=["stay_id", "patient_id"],
            outcome_columns=["event_flag"],
        ),
        variables=variables,
        primary_exposure="marker_flag",
        target_outcome="event_flag",
        endpoint=EndpointSpec(
            name="event_flag",
            kind="binary",
            absence_semantics="no_absent_rows",
            levels=[0, 1],
        ),
        user_preferences=UserPreferences(**prefs_kwargs),
    )


def _synthetic_association_plan(
    *,
    robustness_specs: list[RobustnessSpec] | None = None,
    covariates: list[str] | None = None,
) -> AnalysisPlan:
    covs = ["cov_a", "cov_b"] if covariates is None else list(covariates)
    specs = (
        [
            RobustnessSpec(
                spec_id="complete_case",
                axis="missing",
                description="Refit the declared model on complete observations.",
                missing_override={
                    "strategy": "complete_case",
                    "variables": list(SYNTHETIC_MODEL_VARS),
                },
            )
        ]
        if robustness_specs is None
        else robustness_specs
    )
    model_terms = [
        ModelTermSpec(
            name="marker_flag",
            role="exposure",
            coding="binary",
            levels=["0", "1"],
            reference_level="0",
            transform="treatment_contrast",
        )
    ]
    if "cov_a" in covs:
        model_terms.append(
            ModelTermSpec(
                name="cov_a",
                role="covariate",
                coding="continuous",
                transform="identity",
            )
        )
    if "cov_b" in covs:
        model_terms.append(
            ModelTermSpec(
                name="cov_b",
                role="covariate",
                coding="binary",
                levels=["L0", "L1"],
                reference_level="L0",
                transform="treatment_contrast",
            )
        )
    return AnalysisPlan(
        research_question=(
            "Estimate the association between marker_flag and event_flag "
            "adjusted for cov_a and cov_b."
        ),
        analysis_type="association_study",
        cohort=CohortDefinition(name="primary", selection_mode="all_input_rows"),
        design_selection=ResearchDesignSelection(
            execution_tier="article",
            claim_ceiling="analysis_only",
            candidates=[
                ResearchDesignCandidate(
                    design_id="synthetic_adjusted_association",
                    analysis_type="association_study",
                    estimand="Adjusted marker_flag contrast for event_flag.",
                    time_zero="ICU admission",
                    observation_window="ICU stay",
                    primary_method="Adjusted logistic regression",
                    required_variables=["marker_flag", "event_flag"],
                    assumptions=["Baseline covariates precede exposure."],
                    novelty_positioning="Synthetic test study.",
                    figure_role="Primary adjusted effect plot.",
                    supports="Adjusted association.",
                    cannot_prove="Causal effect.",
                    reviewable_plan=[
                        "One row per synthetic ICU stay.",
                        "Baseline marker_flag.",
                        "In-stay binary event_flag.",
                        "Logistic regression adjusted for cov_a and cov_b.",
                        "Complete-case check on model variables.",
                        "Robustness replay and missingness audit.",
                    ],
                    disposition="selected",
                    decision_reason="Matches the stated association question.",
                ),
                ResearchDesignCandidate(
                    design_id="rejected_crude",
                    analysis_type="association_study",
                    estimand="Unadjusted marker_flag contrast.",
                    time_zero="ICU admission",
                    observation_window="ICU stay",
                    primary_method="Unadjusted comparison",
                    required_variables=["marker_flag", "event_flag"],
                    assumptions=["No confounding."],
                    novelty_positioning="Comparator.",
                    figure_role="Crude contrast.",
                    supports="Crude difference.",
                    cannot_prove="Adjusted association.",
                    disposition="rejected",
                    decision_reason="Omits stated covariates.",
                ),
            ],
        ),
        robustness_specs=specs,
        steps=[
            AnalysisStep(
                step_id="05_primary",
                planned_analysis_role="primary",
                intent="Estimate the prespecified adjusted association.",
                inputs=["marker_flag", "event_flag", *covs],
                expected_outputs=["table:adjusted_association_estimates"],
                method="adjusted_association_models",
                model_requirements=[
                    PlannedModelRequirement(
                        requirement_id="primary",
                        outcome="event_flag",
                        outcome_type="binary",
                        method_family="statsmodels_glm_binomial",
                        exposure_source="marker_flag",
                        analysis_role="primary",
                        analysis_set="source_aware",
                        covariates=covs,
                        model_terms=model_terms,
                    )
                ],
            ),
        ],
    )


def _write_run_artifacts(
    run_dir: Path,
    *,
    context: ResearchContext,
    plan: AnalysisPlan,
    review_dict: dict[str, Any],
    study_digest: str,
    run_id: str,
) -> dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=True)
    ctx_bytes = context.model_dump_json(indent=2).encode("utf-8")
    plan_bytes = plan.model_dump_json(indent=2).encode("utf-8")
    rev_bytes = json.dumps(review_dict, indent=2, sort_keys=True).encode("utf-8")
    (run_dir / "research_context.json").write_bytes(ctx_bytes)
    (run_dir / "agent_plan.json").write_bytes(plan_bytes)
    (run_dir / "scientific_plan_review.json").write_bytes(rev_bytes)
    manifest = {
        "run_id": run_id,
        "status": "human_review_pending",
        "scientific_configuration_sha256": study_digest,
    }
    (run_dir / "source_run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return {
        "research_context": hashlib.sha256(ctx_bytes).hexdigest(),
        "agent_plan": hashlib.sha256(plan_bytes).hexdigest(),
        "scientific_plan_review": hashlib.sha256(rev_bytes).hexdigest(),
    }


def _make_pending_entry(
    *,
    run_id: str,
    wrapper_dir: Path,
    study: dict[str, Any],
    plan: AnalysisPlan,
    review_dict: dict[str, Any],
    digests: dict[str, str],
    fake_runner_calls: list[dict[str, Any]],
) -> PendingReviewEntry:
    reason = (
        "operator_plan_approval_required"
        if review_dict.get("approval_allowed") is True
        else "plan_scientific_changes_required"
    )
    authority = PlanReviewAuthority.create(
        plan=plan,
        evidence_sha256={
            "research_context": digests["research_context"],
            SCIENTIFIC_PLAN_REVIEW_EVIDENCE_ID: digests["scientific_plan_review"],
        },
    )
    req = HumanReviewRequest.create(
        kind="protocol_claim" if review_dict.get("approval_allowed") is True else "scientific_stop",
        summary="Review the scientific plan before execution.",
        authority_sha256=canonical_sha256(authority.model_dump(mode="json")),
        payload={
            "reason": reason,
            "approval_allowed": bool(review_dict.get("approval_allowed")),
            "plan_review_authority": authority.model_dump(mode="json"),
        },
    )

    class _FakePipeline:
        _config = SimpleNamespace(runner_kind="fake_runner")

        def resume(self, pending, decisions, *, progress_callback=None):
            fake_runner_calls.append(
                {
                    "run_id": pending.run_id,
                    "decisions": list(decisions),
                    "approval_allowed": review_dict.get("approval_allowed"),
                }
            )
            return SimpleNamespace(
                status="completed",
                run_id=pending.run_id,
                run_dir=pending.run_dir,
                final_report_path=str(Path(pending.run_dir) / "report.md"),
                evidence_records=[],
            )

    pending = SimpleNamespace(
        run_id=run_id,
        run_dir=str(wrapper_dir),
        requests=[req],
        plan=plan,
    )
    return PendingReviewEntry(
        pipeline=_FakePipeline(),
        pending=pending,
        wrapper_dir=wrapper_dir,
        study=dict(study),
        provider={},
        acquisition=None,
        created_at=1_700_000_000.0,
        budget_mode="full_reviewed",
        prepared_package_binding={"export_sha256": "e" * 64},
    )


def _setup_service_for_stop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    review_dict: dict[str, Any],
    plan: AnalysisPlan,
    context: ResearchContext | None = None,
    study_id: str = "study-u12-e2e",
    run_id: str = "run_u12_stop_001",
    confirmations: dict[str, bool] | None = None,
) -> dict[str, Any]:
    monkeypatch.setenv("EASYICU_HOME", str(tmp_path))
    export_dir = tmp_path / "synthetic_export"
    export_dir.mkdir(parents=True, exist_ok=True)
    study_row = study_contexts.upsert_context(
        {
            "id": study_id,
            "question": (
                "Estimate the association between marker_flag and event_flag "
                "adjusted for cov_a and cov_b."
            ),
            "purpose": "Synthetic U12 robustness stop end-to-end verification.",
            "data_source": {
                "database": "miiv",
                "path": str(export_dir),
                "label": "Synthetic MIIV Export",
            },
            "outcome": "event_flag",
            "primary_exposure": "marker_flag",
            "analysis_design": {
                "analysis_family": "association_study",
                "analysis_unit": "icu_stay",
                "variance_estimator": "model_based",
            },
            "confirmations": dict(confirmations or {"extraction_completed": True}),
        },
        lifecycle_write=False,
    )
    study_digest = study_contexts.scientific_configuration_sha256(study_row)
    run_dir = tmp_path / "runs" / run_id
    bound_context = context if context is not None else _synthetic_empty_menu_context(
        confirmations=study_row.get("confirmations")
    )
    digests = _write_run_artifacts(
        run_dir,
        context=bound_context,
        plan=plan,
        review_dict=review_dict,
        study_digest=study_digest,
        run_id=run_id,
    )
    run_row = {
        "run_id": run_id,
        "run_type": "full",
        "engine": "easyicu.research_agent.pipeline",
        "gate_status": "blocked",
        "run_status": "human_review_pending",
        "project_dir": str(run_dir),
        "scientific_configuration_sha256": study_digest,
        "pending_review_reason_codes": [
            "operator_plan_approval_required"
            if review_dict.get("approval_allowed") is True
            else "plan_scientific_changes_required"
        ],
        "plan_approval_allowed": bool(review_dict.get("approval_allowed")),
        "artifact_names": [
            "agent_plan.json",
            "scientific_plan_review.json",
            "research_context.json",
            "source_run_manifest.json",
        ],
    }

    service = service_module.PiCopilotService.__new__(service_module.PiCopilotService)
    record = PiSessionRecord(
        session_id="sess-u12",
        project_id=study_id,
        binding=AuthorityBinding(
            study_context_id=study_id,
            study_revision=int(study_row["revision"]),
            run_id=run_id,
        ),
    )
    monkeypatch.setattr(service, "_scoped_record", lambda *a, **kw: record)
    monkeypatch.setattr(service, "_stale_details", lambda *a: {})
    monkeypatch.setattr(service, "_save_record", lambda *a: None)
    monkeypatch.setattr(
        service,
        "_binding_for_context",
        lambda updated, run_id=None: AuthorityBinding(
            study_context_id=str(updated["id"]),
            study_revision=int(updated["revision"]),
            run_id=run_id,
        ),
    )
    monkeypatch.setattr(
        service_module,
        "list_bound_run_history",
        lambda **kw: [dict(run_row)],
    )
    monkeypatch.setattr(
        service_module,
        "research_pipeline_project_root",
        lambda *a: str(tmp_path / "runs"),
    )
    monkeypatch.setattr(
        tools,
        "list_bound_run_history",
        lambda **kw: [dict(run_row)],
    )
    monkeypatch.setattr(
        tools,
        "research_pipeline_project_root",
        lambda *a: str(tmp_path / "runs"),
    )
    review_payload = {
        "run_id": run_id,
        "project_dir": str(run_dir),
        "artifact_payloads": {
            "agent_plan.json": plan.model_dump(mode="json"),
            "scientific_plan_review.json": review_dict,
            "source_run_manifest.json": {
                "run_id": run_id,
                "status": "human_review_pending",
                "scientific_configuration_sha256": study_digest,
            },
        },
    }
    monkeypatch.setattr(
        service_module.agent_runs,
        "read_run_review",
        lambda *a, **kw: review_payload,
    )
    return {
        "service": service,
        "record": record,
        "study": study_row,
        "run_row": run_row,
        "run_dir": run_dir,
        "digests": digests,
        "review_payload": review_payload,
        "context": bound_context,
    }


def test_button_path_end_to_end_from_empty_menu_stop_to_execution_and_report_limitation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Button path: stop -> refusal before decision -> confirm_plan_decision -> approvable -> execute -> report limitation."""
    plan = _synthetic_association_plan()
    stop_context = _synthetic_empty_menu_context()
    assert all(
        not entry.available
        for entry in build_variant_menu(stop_context, model_variables=SYNTHETIC_MODEL_VARS)
    )

    # 1. Plan review stops with ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE blocker.
    stop_review = build_plan_scientific_review(context=stop_context, plan=plan)
    assert stop_review.approval_allowed is False
    assert stop_review.status == "changes_required"
    stop_finding = next(
        f for f in stop_review.findings if f.code == "ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE"
    )
    assert stop_finding.severity == "blocker"
    assert stop_finding.requires_user_authorization is True
    stop_review_dict = stop_review.model_dump(mode="json")

    env = _setup_service_for_stop(
        tmp_path,
        monkeypatch,
        review_dict=stop_review_dict,
        plan=plan,
        context=stop_context,
    )
    study = env["study"]
    run_row = env["run_row"]
    service = env["service"]
    record = env["record"]

    # 2. Workflow projection exposes the two typed options on the stop card.
    snapshot = workflow_module.build_research_workflow_snapshot(
        study=study,
        active_export_present=True,
        active_job=None,
        latest_run=run_row,
        plan_review_authority={
            **run_row,
            "resumable_here": True,
            "scientific_plan_review": stop_review_dict,
        },
    )
    enriched = workflow_module._enrich_plan_review(
        snapshot, study=study, review=env["review_payload"], run=run_row
    )
    assert enriched.next_action_code == "plan_scientific_changes_required"
    questions = enriched.plan_review_summary["authorization_questions"]
    assert len(questions) == 1
    assert questions[0]["code"] == "ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE"
    options = questions[0].get("decision_context", {}).get("options") or []
    by_id = {opt["option_id"]: opt for opt in options}
    assert set(by_id) >= {"analysis_results_only", "add_variables_new_version"}
    assert by_id["analysis_results_only"]["kind"] == "decision"
    assert by_id["add_variables_new_version"]["kind"] == "prefill"
    assert by_id["add_variables_new_version"]["draft_en"]
    assert by_id["add_variables_new_version"]["draft_zh"]

    # 3. Negative check: without the typed decision, plan approval is refused.
    fake_runner_calls: list[dict[str, Any]] = []
    stop_entry = _make_pending_entry(
        run_id=run_row["run_id"],
        wrapper_dir=env["run_dir"],
        study=study,
        plan=plan,
        review_dict=stop_review_dict,
        digests=env["digests"],
        fake_runner_calls=fake_runner_calls,
    )
    monkeypatch.setattr(agent_pipeline_runs._PENDING_REVIEWS, "get", lambda key: stop_entry if key == run_row["run_id"] else None)
    monkeypatch.setattr(agent_pipeline_runs.dataio, "validate_research_pipeline_source", lambda *a, **kw: None)
    monkeypatch.setattr(agent_pipeline_runs, "verify_first_observed_execution_inputs", lambda **kw: None, raising=False)
    monkeypatch.setattr(agent_pipeline_runs.run_patient_grouping, "require_patient_groups_for_approval", lambda *a, **kw: None)
    with pytest.raises(agent_pipeline_runs.ResearchPipelineRunError) as refused:
        agent_pipeline_runs.resume_research_pipeline(
            run_id=run_row["run_id"],
            study_context_id=study["id"],
            decision="approved",
            reviewer="synthetic_reviewer",
            note="",
            job=SimpleNamespace(id="job-refuse", emit=lambda *a, **kw: None),
            current_study_context=study,
        )
    assert refused.value.code == "scientific_plan_review_changes_required"
    assert fake_runner_calls == []

    # 4. Button path: record typed decision via HTTP route -> service.confirm_plan_decision.
    monkeypatch.setattr(pi_copilot_route, "get_pi_copilot_service", lambda: service)
    client = TestClient(app)
    response = client.post(
        f"/api/copilot/pi/sessions/{record.session_id}/plan-decision-selection",
        json={
            "project_id": study["id"],
            "decision_code": "ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE",
            "option_id": "analysis_results_only",
            "expected_revision": int(study["revision"]),
            "run_id": run_row["run_id"],
        },
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["ok"] is True
    assert payload["code"] == "plan_decision_confirmed"
    assert payload["decision_code"] == "ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE"
    assert payload["option_id"] == "analysis_results_only"
    assert payload["remaining_decision_codes"] == []
    assert payload["next_action"] == "replan"

    updated_study = study_contexts.get_context(study["id"])
    assert updated_study is not None
    assert updated_study["confirmations"]["plan_robustness_analysis_only"] is True
    assert plan_decisions.decision_is_resolved(
        updated_study, "ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE"
    ) is True
    assert (
        plan_decisions.pending_authorization_questions(updated_study, questions) == []
    )

    # 5. Fresh review on updated StudyContext -> approvable (analysis_only) with limitation recorded.
    updated_context = _synthetic_empty_menu_context(
        confirmations=updated_study["confirmations"]
    )
    approved_review = build_plan_scientific_review(context=updated_context, plan=plan)
    assert approved_review.approval_allowed is True
    assert approved_review.status == "analysis_only"
    assert approved_review.top_journal_candidate is False
    kept_finding = next(
        f
        for f in approved_review.findings
        if f.code == "ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE"
    )
    assert kept_finding.severity == "major"
    assert kept_finding.remediation_route == "study_authority_change"
    assert kept_finding.requires_user_authorization is False
    assert kept_finding.authorization_question is None
    approved_review_dict = approved_review.model_dump(mode="json")

    # 6. Workflow now shows operator_plan_approval_required -> approval starts execution (fake runner).
    fresh_run_id = "run_u12_approvable_002"
    fresh_digest = study_contexts.scientific_configuration_sha256(updated_study)
    fresh_run_dir = tmp_path / "runs" / fresh_run_id
    fresh_digests = _write_run_artifacts(
        fresh_run_dir,
        context=updated_context,
        plan=plan,
        review_dict=approved_review_dict,
        study_digest=fresh_digest,
        run_id=fresh_run_id,
    )
    fresh_run_row = {
        **run_row,
        "run_id": fresh_run_id,
        "project_dir": str(fresh_run_dir),
        "scientific_configuration_sha256": fresh_digest,
        "pending_review_reason_codes": ["operator_plan_approval_required"],
        "plan_approval_allowed": True,
    }
    approvable_snapshot = workflow_module.build_research_workflow_snapshot(
        study=updated_study,
        active_export_present=True,
        active_job=None,
        latest_run=fresh_run_row,
        plan_review_authority={
            **fresh_run_row,
            "resumable_here": True,
            "scientific_plan_review": approved_review_dict,
        },
    )
    assert approvable_snapshot.next_action_code == "operator_plan_approval_required"
    assert approvable_snapshot.plan_execution_ready is True

    approvable_entry = _make_pending_entry(
        run_id=fresh_run_id,
        wrapper_dir=fresh_run_dir,
        study=updated_study,
        plan=plan,
        review_dict=approved_review_dict,
        digests=fresh_digests,
        fake_runner_calls=fake_runner_calls,
    )
    monkeypatch.setattr(
        agent_pipeline_runs._PENDING_REVIEWS,
        "get",
        lambda key: approvable_entry if key == fresh_run_id else None,
    )
    monkeypatch.setattr(
        agent_pipeline_runs,
        "resume_pending_review",
        lambda store, entry, decisions, run_id, progress_callback=None: entry.pipeline.resume(
            entry.pending, decisions, progress_callback=progress_callback
        ),
    )
    monkeypatch.setattr(agent_pipeline_runs, "bind_review_recovery", lambda *a, **kw: None, raising=False)
    monkeypatch.setattr(
        "easyicu.webserver.research_job_recovery.bind_review_recovery",
        lambda *a, **kw: None,
    )
    monkeypatch.setattr(
        "easyicu.webserver.first_observed_run_guard.verify_first_observed_execution_inputs",
        lambda **kw: None,
    )
    monkeypatch.setattr(
        agent_pipeline_runs,
        "_finalize_pipeline_result",
        lambda *a, **kw: {"ok": True, "status": "completed", "run_id": fresh_run_id},
        raising=False,
    )
    # Call resume through resume_research_pipeline up to execution start.
    try:
        agent_pipeline_runs.resume_research_pipeline(
            run_id=fresh_run_id,
            study_context_id=updated_study["id"],
            decision="approved",
            reviewer="synthetic_reviewer",
            note="",
            job=SimpleNamespace(id="job-approve", emit=lambda *a, **kw: None),
            current_study_context=updated_study,
        )
    except Exception:
        # Post-resume artifact packaging is mocked minimally; execution start is asserted below.
        pass
    assert len(fake_runner_calls) == 1
    assert fake_runner_calls[0]["run_id"] == fresh_run_id
    assert fake_runner_calls[0]["decisions"][0]["decision"] == "approved"

    # 7. Report inputs carry the bound limitation sentence and survive provenance audit.
    evidence_root = tmp_path / "report_evidence"
    evidence_root.mkdir()
    rev_file = evidence_root / "scientific_plan_review.json"
    rev_file.write_text(approved_review.model_dump_json(indent=2), encoding="utf-8")
    store = EvidenceStore(evidence_root, enforcement_mode=EvidenceEnforcementMode.STRICT)
    store.register_file(
        kind="log",
        source_path=rev_file,
        description="Approved plan scientific review.",
        evidence_id=SCIENTIFIC_PLAN_REVIEW_EVIDENCE_ID,
        producer="plan_scientific_review",
        generation_mode="deterministic_skill",
    )
    limitations, failure = writer_plan_review_limitations(store)
    assert failure is None
    codes = [item.code for item in limitations]
    assert "ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE" in codes
    expected_sentence = PLAN_REVIEW_LIMITATION_SENTENCES[
        "ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE"
    ]
    placed, _ = place_manuscript_method_facts(
        "## Limitations\n\nThis analysis is observational.\n\n## Conclusion\n",
        limitations,
    )
    assert expected_sentence in placed
    bound = store.bind_manuscript(placed, per_step_records=[], reader_labels=None)
    assert (
        audit_bound_plan_review_limitations(
            bound, evidence=store, per_step_records=[]
        )
        is None
    )


def test_chat_path_tool_records_same_typed_decision_and_enforces_grants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Chat path: agent tool ``easyicu_confirm_plan_decision`` records the same typed decision."""
    plan = _synthetic_association_plan()
    stop_review = build_plan_scientific_review(
        context=_synthetic_empty_menu_context(), plan=plan
    )
    env = _setup_service_for_stop(
        tmp_path,
        monkeypatch,
        review_dict=stop_review.model_dump(mode="json"),
        plan=plan,
        study_id="study-u12-chat",
        run_id="run_u12_chat_001",
    )
    service = env["service"]
    record = env["record"]
    study = env["study"]
    run_row = env["run_row"]

    # Without Configure grant, chat tool blocks cleanly and records nothing.
    ungranted_ctx = ToolExecutionContext(
        session=record.model_copy(deep=True),
        user_message="Only the analysis results please.",
        allowed_actions=(),
        confirm_plan_decision=lambda **kw: service.confirm_plan_decision(
            record.session_id,
            project_id=record.project_id,
            expected_revision=int(record.binding.study_revision or 0),
            run_id=str(record.binding.run_id or ""),
            **kw,
        ),
    )
    blocked = tools.execute_tool(
        "easyicu_confirm_plan_decision",
        {
            "decision_code": "ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE",
            "option_id": "analysis_results_only",
        },
        ungranted_ctx,
    )
    assert blocked["status"] == "blocked"
    assert blocked["code"] == "pi_action_authorization_required"
    assert study_contexts.get_context(study["id"])["confirmations"].get(
        "plan_robustness_analysis_only"
    ) is None

    # With Configure grant, chat tool records the exact same decision through the same owner.
    granted_ctx = ToolExecutionContext(
        session=record.model_copy(deep=True),
        user_message="Only the analysis results please.",
        allowed_actions=("configure",),
        confirm_plan_decision=lambda **kw: service.confirm_plan_decision(
            record.session_id,
            project_id=record.project_id,
            expected_revision=int(record.binding.study_revision or 0),
            run_id=str(record.binding.run_id or ""),
            **kw,
        ),
    )
    result = tools.execute_tool(
        "easyicu_confirm_plan_decision",
        {
            "decision_code": "ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE",
            "option_id": "analysis_results_only",
        },
        granted_ctx,
    )
    assert result["status"] == "ok"
    assert result["code"] == "plan_decision_confirmed"
    assert result["details"]["decision_code"] == "ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE"
    assert result["details"]["option_id"] == "analysis_results_only"
    assert result["details"]["remaining_decision_codes"] == []
    assert result["details"]["rebind_required"] is True
    assert result["details"]["host_rebind_after_turn"] is True

    updated = study_contexts.get_context(study["id"])
    assert updated["confirmations"]["plan_robustness_analysis_only"] is True
    assert plan_decisions.decision_is_resolved(
        updated, "ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE"
    ) is True
    assert (
        plan_decisions.pending_authorization_questions(
            updated, [{"code": "ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE"}]
        )
        == []
    )
    assert plan_review_progress.matching_progress(updated, run_row) is not None
    # Turn authority is invalidated after mutation so no stale tool call can run.
    with pytest.raises(PiCopilotError) as stale_exc:
        granted_ctx.assert_authority_fresh()
    assert stale_exc.value.code == "pi_session_authority_stale"


@pytest.mark.parametrize(
    "bad_option",
    [
        "ambiguous_choice",
        "only_the_analysis_results",
        "add_variables_new_version",
        "approve_plan_now",
    ],
)
def test_ambiguous_or_prefill_option_records_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_option: str
) -> None:
    """Negative: ambiguous, free-text, or prefill-only options fail closed and mutate nothing."""
    plan = _synthetic_association_plan()
    stop_review = build_plan_scientific_review(
        context=_synthetic_empty_menu_context(), plan=plan
    )
    env = _setup_service_for_stop(
        tmp_path,
        monkeypatch,
        review_dict=stop_review.model_dump(mode="json"),
        plan=plan,
        study_id=f"study-u12-neg-{bad_option}",
        run_id=f"run_u12_neg_{bad_option}",
    )
    service = env["service"]
    record = env["record"]
    study = env["study"]
    before_revision = int(study["revision"])
    before_confirmations = dict(study.get("confirmations") or {})

    # Direct service call fails closed.
    with pytest.raises(PiCopilotError) as exc_info:
        service.confirm_plan_decision(
            record.session_id,
            project_id=record.project_id,
            decision_code="ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE",
            option_id=bad_option,
            expected_revision=before_revision,
            run_id=str(record.binding.run_id or ""),
        )
    assert exc_info.value.code == "plan_decision_option_unknown"

    # Chat tool call also fails closed and leaves the study untouched.
    ctx = ToolExecutionContext(
        session=record.model_copy(deep=True),
        user_message="Not sure, maybe either one.",
        allowed_actions=("configure",),
        confirm_plan_decision=lambda **kw: service.confirm_plan_decision(
            record.session_id,
            project_id=record.project_id,
            expected_revision=before_revision,
            run_id=str(record.binding.run_id or ""),
            **kw,
        ),
    )
    blocked = tools.execute_tool(
        "easyicu_confirm_plan_decision",
        {
            "decision_code": "ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE",
            "option_id": bad_option,
        },
        ctx,
    )
    assert blocked["status"] == "blocked"
    assert blocked["code"] == "plan_decision_option_unknown"

    after = study_contexts.get_context(study["id"])
    assert int(after["revision"]) == before_revision
    assert dict(after.get("confirmations") or {}) == before_confirmations


def test_robustness_axes_too_narrow_and_all_dead_end_findings_use_shared_mechanism() -> None:
    """Group A (resolvable with limitation) and Group B (forward prefill) use one shared registry."""
    plan = _synthetic_association_plan()
    plan_dict = plan.model_dump(mode="json")
    study_base = {
        "id": "study-u12-all",
        "revision": 1,
        "question": "Synthetic study question.",
        "confirmations": {},
    }

    # Group A: resolvable typed decisions + forward revise prefill option.
    group_a = [
        ("ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE", "analysis_results_only", "plan_robustness_analysis_only"),
        ("ROBUSTNESS_AXES_TOO_NARROW", "analysis_results_only", "plan_robustness_analysis_only"),
        ("UNADJUSTED_ASSOCIATION_NOT_ARTICLE_GRADE", "keep_descriptive_only", "plan_unadjusted_analysis_only"),
        ("ADJUSTMENT_RATIONALE_OR_TIMING_UNBOUND", "accept_adjustment_limitation", "plan_adjustment_limitation_accepted"),
        ("POPULATION_SCOPE_AMENDMENT_DECLARED", "accept_population_scope_amendment", "plan_population_scope_amendment_accepted"),
    ]
    for code, option_id, conf_key in group_a:
        ctx = plan_decisions.plan_decision_context(plan_dict, code, study_base)
        options = ctx.get("options") or []
        assert len(options) >= 2, f"{code} must provide at least two typed options"
        decision_opts = [opt for opt in options if opt.get("kind") == "decision"]
        prefill_opts = [opt for opt in options if opt.get("kind") == "prefill"]
        assert any(opt["option_id"] == option_id for opt in decision_opts), code
        assert prefill_opts, f"{code} must provide a forward revise prefill option"

        assert plan_decisions.decision_is_resolved(study_base, code) is False
        compiled = plan_decisions.compile_plan_decision(
            decision_code=code,
            option_id=option_id,
            study=study_base,
            agent_plan=plan_dict,
        )
        assert compiled.patch["confirmations"][conf_key] is True
        updated = {**study_base, **compiled.patch}
        assert plan_decisions.decision_is_resolved(updated, code) is True
        assert plan_decisions.pending_authorization_questions(updated, [{"code": code}]) == []

    # ROBUSTNESS_AXES_TOO_NARROW routes to study_authority_change once authorized and has a report sentence.
    assert "ROBUSTNESS_AXES_TOO_NARROW" in PLAN_REVIEW_LIMITATION_SENTENCES
    narrow_context = _synthetic_empty_menu_context(
        confirmations={"plan_robustness_analysis_only": True}
    )
    narrow_review = build_plan_scientific_review(
        context=narrow_context,
        plan=_synthetic_association_plan(
            robustness_specs=[
                RobustnessSpec(
                    spec_id="complete_case_only",
                    axis="missing",
                    description="Single-axis robustness check.",
                    missing_override={
                        "strategy": "complete_case",
                        "variables": list(SYNTHETIC_MODEL_VARS),
                    },
                )
            ]
        ),
    )
    narrow_matches = [f for f in narrow_review.findings if f.code == "ROBUSTNESS_AXES_TOO_NARROW"]
    assert narrow_matches and narrow_matches[0].remediation_route == "study_authority_change"

    # Group B: scientifically unexecutable blockers expose typed forward prefill options and never waive.
    group_b = [
        "QUESTION_UNCERTAINTY_UNRESOLVED",
        "REQUESTED_DOSE_RESPONSE_NOT_ESTIMABLE",
        "PRIMARY_EXPOSURE_TIME_ANCHOR_MISMATCH",
        "PRIMARY_EXPOSURE_TIME_ANCHOR_UNVERIFIED",
        "STUDY_TIME_ZERO_MISMATCH",
        "SURVIVAL_LANDMARK_OWNER_NOT_SEALED",
    ]
    for code in group_b:
        ctx = plan_decisions.plan_decision_context(plan_dict, code, study_base)
        options = ctx.get("options") or []
        assert options, f"Group B finding {code} must expose typed forward options"
        assert all(opt.get("kind") == "prefill" for opt in options), code
        assert all(opt.get("draft_en") and opt.get("draft_zh") for opt in options), code
        with pytest.raises(plan_decisions.PlanDecisionError):
            plan_decisions.compile_plan_decision(
                decision_code=code,
                option_id=options[0]["option_id"],
                study=study_base,
                agent_plan=plan_dict,
            )
