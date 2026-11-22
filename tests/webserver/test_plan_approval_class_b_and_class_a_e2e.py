"""End-to-end web approval & card rendering for Class-B (approvable) vs Class-A (blocked with forward action).

Synthetic plans and fixtures only.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
from typing import Any

import pytest

from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.authority.plan_review import (
    HumanReviewRequest,
    PlanReviewAuthority,
)
from easyicu.research_agent.bibliographic_metadata import (
    CitationRecord,
    LiteratureScreeningDecision,
)
from easyicu.research_agent.canonical_json import canonical_sha256
from easyicu.research_agent.contracts.endpoint import EndpointSpec
from easyicu.research_agent.contracts.model_terms import ModelTermSpec
from easyicu.research_agent.literature import LiteratureBundle
from easyicu.research_agent.orchestration.scientific_plan_review_gate import (
    SCIENTIFIC_PLAN_REVIEW_EVIDENCE_ID,
    prepare_scientific_plan_review_gate,
)
from easyicu.research_agent.planning.cohort_contract import CohortDefinition
from easyicu.research_agent.planning.design_selection import (
    ResearchDesignCandidate,
    ResearchDesignSelection,
)
from easyicu.research_agent.planning.literature_design_authority import (
    LiteratureDesignEvidence,
    LiteratureDesignEvidenceCard,
)
from easyicu.research_agent.planning.scientific_review import build_plan_scientific_review
from easyicu.research_agent.schema import (
    AnalysisPlan,
    AnalysisStep,
    CohortDescriptor,
    ConceptDescriptor,
    MissingnessProfile,
    PlannedModelRequirement,
    ResearchContext,
    UserPreferences,
    VariableRole,
)
from easyicu.webserver import agent_pipeline_runs, study_contexts
from easyicu.webserver.agent_review_recovery import PendingReviewEntry
from easyicu.webserver.pi_copilot import workflow as workflow_module
from easyicu.webserver.routes import agent as agent_routes
from easyicu.webserver.scientific_readiness_projection import (
    build_scientific_readiness_projection,
)
from tests.support.node import run_node

STATIC = Path(agent_routes.__file__).resolve().parents[1] / "static"


def _synthetic_context(
    *,
    confirmations: dict[str, bool] | None = None,
    unobserved_cov: bool = False,
) -> ResearchContext:
    variables = [
        ConceptDescriptor(
            name="synth_signal",
            role=VariableRole.INTERVENTION,
            dtype="int64",
            description="Synthetic binary signal.",
            observed_domain={"n_unique": 2, "is_binary": True, "levels": [0, 1]},
            missingness=MissingnessProfile(n_total=150, n_missing=0, fraction_missing=0.0),
        ),
        ConceptDescriptor(
            name="synth_outcome",
            role=VariableRole.OUTCOME,
            dtype="int64",
            description="Synthetic binary in-stay event during hospital stay.",
            analysis_window="whole_hospital_stay",
            observed_domain={"n_unique": 2, "is_binary": True, "levels": [0, 1]},
            missingness=MissingnessProfile(n_total=150, n_missing=0, fraction_missing=0.0),
        ),
        ConceptDescriptor(
            name="synth_adj_x",
            role=VariableRole.DEMOGRAPHIC,
            dtype="float64",
            description="Synthetic baseline covariate.",
            observed_domain={"n_unique": 30, "min": 18.0, "max": 85.0},
            missingness=MissingnessProfile(
                n_total=150,
                n_missing=150 if unobserved_cov else 0,
                fraction_missing=1.0 if unobserved_cov else 0.0,
            ),
        ),
    ]
    constraints = {
        "cohort": {"exclude_readmissions": True},
        "confirmations": dict(
            confirmations
            or {"extraction_completed": True, "plan_robustness_analysis_only": True}
        ),
    }
    return ResearchContext(
        research_question=(
            "Estimate the association between synth_signal and synth_outcome "
            "adjusted for synth_adj_x."
        ),
        cohort=CohortDescriptor(
            cohort_name="synthetic_web_u20",
            database="miiv",
            n_stays=150,
            n_patients=150,
            id_columns=["stay_id", "patient_id"],
            outcome_columns=["synth_outcome"],
        ),
        variables=variables,
        primary_exposure="synth_signal",
        target_outcome="synth_outcome",
        endpoint=EndpointSpec(
            name="synth_outcome",
            kind="binary",
            absence_semantics="no_absent_rows",
            levels=[0, 1],
        ),
        user_preferences=UserPreferences(
            inferred_analysis_family="association_study",
            covariate_selection="exact",
            covariates=["synth_adj_x"],
            covariate_rationales={"synth_adj_x": "Baseline confounder at admission."},
            covariate_temporal_roles={"synth_adj_x": "baseline_static"},
            data_constraints=json.dumps(constraints),
        ),
    )


def _synthetic_plan(*, citation_keys: list[str] | None = None) -> AnalysisPlan:
    return AnalysisPlan(
        research_question=(
            "Estimate the association between synth_signal and synth_outcome "
            "adjusted for synth_adj_x."
        ),
        analysis_type="association_study",
        cohort=CohortDefinition(name="primary", selection_mode="all_input_rows"),
        design_selection=ResearchDesignSelection(
            execution_tier="article",
            claim_ceiling="analysis_only",
            candidates=[
                ResearchDesignCandidate(
                    design_id="synth_primary",
                    analysis_type="association_study",
                    estimand="Adjusted synth_signal contrast for synth_outcome.",
                    time_zero="ICU admission",
                    observation_window="ICU stay",
                    primary_method="Adjusted logistic regression",
                    required_variables=["synth_signal", "synth_outcome"],
                    assumptions=["Baseline covariates precede exposure."],
                    novelty_positioning="Synthetic study.",
                    figure_role="Primary effect figure.",
                    supports="Adjusted association.",
                    cannot_prove="Causal effect.",
                    reviewable_plan=[
                        "One row per synthetic ICU stay.",
                        "Baseline synth_signal.",
                        "Binary synth_outcome.",
                        "Logistic regression adjusted for synth_adj_x.",
                        "Source-aware missingness handling.",
                        "Robustness disclosure.",
                    ],
                    disposition="selected",
                    decision_reason="Matches the stated association question.",
                ),
                ResearchDesignCandidate(
                    design_id="synth_rejected",
                    analysis_type="association_study",
                    estimand="Crude contrast.",
                    time_zero="ICU admission",
                    observation_window="ICU stay",
                    primary_method="Unadjusted comparison",
                    required_variables=["synth_signal", "synth_outcome"],
                    assumptions=["No confounding."],
                    novelty_positioning="Comparator.",
                    figure_role="Crude figure.",
                    supports="Crude difference.",
                    cannot_prove="Adjusted association.",
                    disposition="rejected",
                    decision_reason="Omits the stated baseline covariates.",
                ),
            ],
        ),
        steps=[
            AnalysisStep(
                step_id="05_primary",
                planned_analysis_role="primary",
                intent="Estimate the adjusted association.",
                inputs=["synth_signal", "synth_outcome", "synth_adj_x"],
                expected_outputs=["table:adjusted_association_estimates"],
                method="adjusted_association_models",
                literature_citation_keys=list(citation_keys or []),
                model_requirements=[
                    PlannedModelRequirement(
                        requirement_id="primary",
                        outcome="synth_outcome",
                        outcome_type="binary",
                        method_family="statsmodels_glm_binomial",
                        exposure_source="synth_signal",
                        analysis_role="primary",
                        analysis_set="source_aware",
                        covariates=["synth_adj_x"],
                        model_terms=[
                            ModelTermSpec(
                                name="synth_signal",
                                role="exposure",
                                coding="binary",
                                levels=["0", "1"],
                                reference_level="0",
                                transform="treatment_contrast",
                            ),
                            ModelTermSpec(
                                name="synth_adj_x",
                                role="covariate",
                                coding="continuous",
                                transform="identity",
                            ),
                        ],
                    )
                ],
            )
        ],
    )


def _class_b_literature_bundle() -> LiteratureBundle:
    excerpt = "Synthetic observational study excerpt."
    return LiteratureBundle(
        research_question="Synthetic question",
        citations=[
            CitationRecord(
                key="synth_old_ref",
                title="Older synthetic study",
                year="2017",
                relevance="Study-design excerpt: " + excerpt + " Modified.",
            )
        ],
        design_evidence_cards=[
            LiteratureDesignEvidenceCard(
                citation_key="synth_old_ref",
                evidence_role="direct_comparator",
                access_mode="abstract",
                abstract_locator="https://example.org/synth_old_ref",
                abstract_sha256=hashlib.sha256(excerpt.encode()).hexdigest(),
                supplement_status="unknown",
                reviewed_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
                evidence=[
                    LiteratureDesignEvidence(
                        dimension="study_population",
                        review_role="analysis_method",
                        source_backed_summary="Unsupported claim.",
                        locator="Abstract",
                    )
                ],
            )
        ],
        screening_decisions=[
            LiteratureScreeningDecision(
                citation_key="synth_old_ref",
                source="pubmed",
                disposition="include",
                evidence_role="direct_comparator",
                rationale="Synthetic comparator.",
                population_match=True,
                exposure_match=True,
                outcome_match=True,
                design_excerpt_available=True,
            )
        ],
    )


def _render_confirmation_card(workflow_payload: dict[str, Any]) -> dict[str, Any]:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is unavailable")
    script = f"""
      const path = require('node:path');
      const jsDir = {json.dumps(str(STATIC / "js"))};
      global.window = {{ EU_LANG: 'en' }};
      for (const name of [
        'screens-guided-pi-modules.js', 'html-escape.js', 'product-labels.js',
        'screens-guided-pi-plan-decisions.js', 'screens-guided-pi-confirmation-data.js',
        'screens-guided-pi-target-trial.js', 'screens-guided-pi-run-stop.js',
        'screens-guided-pi-events.js', 'screens-guided-pi-run-outcome.js',
        'screens-guided-pi-plan-actions.js', 'screens-guided-pi-error-text.js',
        'screens-guided-pi-provider-control.js', 'screens-guided-pi-confirmation.js',
      ]) {{
        require(path.join(jsDir, name));
      }}
      const workflow = {json.dumps(workflow_payload)};
      const owner = window.EasyICU.guidedPi.require('confirmation').create({{
        tr: (en, zh) => en,
        esc: value => String(value ?? '').replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;'),
        iconHtml: () => '',
        resourceButton: r => `<a data-resource="${{r.artifact}}"></a>`,
        runFailureText: code => code || '',
        sessionIsStale: () => false,
        busy: () => false,
        session: () => ({{ binding: {{ run_id: workflow.plan_review_summary?.run_id || 'run_1' }} }}),
        workflow: () => workflow,
      }});
      process.stdout.write(JSON.stringify({{
        confirmation: owner.workflowConfirmation(),
        html: owner.workflowConfirmationHtml(),
      }}));
    """
    return json.loads(run_node(node, script, check=True).stdout)


def test_class_b_only_plan_is_approvable_and_visible_in_readiness_and_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Done-when (1): synthetic plan with only Class-B findings is approvable, shows approve button, and stays visible in review/readiness."""
    monkeypatch.setenv("EASYICU_HOME", str(tmp_path))
    export_dir = tmp_path / "export"
    export_dir.mkdir()
    study = study_contexts.upsert_context(
        {
            "id": "study-u20-class-b",
            "question": "Estimate the association between synth_signal and synth_outcome adjusted for synth_adj_x.",
            "purpose": "Synthetic Class-B approval test.",
            "data_source": {"database": "miiv", "path": str(export_dir), "label": "Synthetic Export"},
            "outcome": "synth_outcome",
            "primary_exposure": "synth_signal",
            "analysis_design": {
                "analysis_family": "association_study",
                "analysis_unit": "icu_stay",
                "variance_estimator": "model_based",
            },
            "confirmations": {"extraction_completed": True, "plan_robustness_analysis_only": True},
        },
        lifecycle_write=False,
    )
    digest = study_contexts.scientific_configuration_sha256(study)
    run_id = "run_u20_class_b_001"
    run_dir = tmp_path / "runs" / run_id
    run_dir.mkdir(parents=True)

    context = _synthetic_context()
    plan = _synthetic_plan(citation_keys=["synth_old_ref"])
    gate = prepare_scientific_plan_review_gate(
        context=context,
        plan=plan,
        literature=_class_b_literature_bundle(),
        figure_strategy=None,
        run_dir=run_dir,
        evidence=EvidenceStore(run_dir),
        model_retention=None,
    )
    review_dict = gate.review.model_dump(mode="json")
    assert gate.review.approval_allowed is True
    assert gate.review.status == "analysis_only"
    assert gate.review.top_journal_candidate is False

    ctx_bytes = context.model_dump_json(indent=2).encode("utf-8")
    (run_dir / "research_context.json").write_bytes(ctx_bytes)
    (run_dir / "agent_plan.json").write_text(plan.model_dump_json(indent=2), encoding="utf-8")
    authority = PlanReviewAuthority.create(
        plan=plan,
        evidence_sha256={
            "research_context": hashlib.sha256(ctx_bytes).hexdigest(),
            SCIENTIFIC_PLAN_REVIEW_EVIDENCE_ID: hashlib.sha256(
                gate.artifact_path.read_bytes()
            ).hexdigest(),
        },
    )
    req = HumanReviewRequest.create(
        kind="scientific_stop",
        summary="Review and approve plan.",
        authority_sha256=canonical_sha256(authority.model_dump(mode="json")),
        payload={
            "reason": "operator_plan_approval_required",
            "approval_allowed": True,
            "plan_review_authority": authority.model_dump(mode="json"),
        },
    )
    pending_obj = SimpleNamespace(run_id=run_id, run_dir=str(run_dir), requests=[req], plan=plan)
    assert (
        agent_pipeline_runs._pending_plan_approval_allowed(
            run_dir=run_dir, pending=pending_obj, plan_recommendation_complete=True
        )
        is True
    )

    run_row = {
        "run_id": run_id,
        "run_type": "full",
        "engine": "easyicu.research_agent.pipeline",
        "gate_status": "blocked",
        "run_status": "human_review_pending",
        "project_dir": str(run_dir),
        "scientific_configuration_sha256": digest,
        "pending_review_reason_codes": ["operator_plan_approval_required"],
        "plan_approval_allowed": True,
        "artifact_names": ["agent_plan.json", "scientific_plan_review.json", "research_context.json"],
    }
    snapshot = workflow_module.build_research_workflow_snapshot(
        study=study,
        active_export_present=True,
        active_job=None,
        latest_run=run_row,
        plan_review_authority={
            **run_row,
            "resumable_here": True,
            "scientific_plan_review": review_dict,
        },
    )
    assert snapshot.next_action_code == "operator_plan_approval_required"
    assert snapshot.plan_execution_ready is True
    assert "LITERATURE_SOURCE_INTEGRITY_INVALID" in snapshot.plan_review_summary["finding_codes"]
    assert "NOVELTY_POSITIONING_REVIEW_REQUIRED" in snapshot.plan_review_summary["finding_codes"]

    rendered = _render_confirmation_card(snapshot.model_dump(mode="json"))
    assert "Approve and start analysis" in rendered["html"]
    assert "data-gpi-confirm-action" in rendered["html"]

    # Post-execution readiness keeps gating publication_ready / paper_authorized on Class-B findings.
    (run_dir / "scientific_maturity_audit.json").write_text(
        json.dumps(
            {
                "findings": [
                    {
                        "code": "NOVELTY_POSITIONING_NOT_ESTABLISHED",
                        "dimension": "novelty",
                        "severity": "blocker",
                        "message": "Novelty review remains open.",
                        "remediation": "Complete independent novelty review.",
                    },
                    {
                        "code": "RECENT_DIRECT_COMPARATOR_NOT_ESTABLISHED",
                        "dimension": "literature",
                        "severity": "major",
                        "message": "No recent comparator.",
                        "remediation": "Review current literature.",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    readiness = build_scientific_readiness_projection(
        run_id=run_id,
        run_dir=run_dir,
        study=study,
        literature_evidence={},
        axes={"analysis_validated": True, "display_suite_complete": True},
    )
    assert readiness.status == "analysis_only"
    assert readiness.publication_ready is False
    assert readiness.paper_authorized is False
    assert any(f.code == "NOVELTY_POSITIONING_NOT_ESTABLISHED" for f in readiness.findings)


def test_class_a_finding_stays_unapprovable_and_card_shows_typed_forward_action(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Done-when (2): synthetic plan with a Class-A finding is still NOT approvable and its card shows a forward action."""
    monkeypatch.setenv("EASYICU_HOME", str(tmp_path))
    export_dir = tmp_path / "export"
    export_dir.mkdir()
    study = study_contexts.upsert_context(
        {
            "id": "study-u20-class-a",
            "question": "Estimate the association between synth_signal and synth_outcome adjusted for synth_adj_x.",
            "purpose": "Synthetic Class-A stop test.",
            "data_source": {"database": "miiv", "path": str(export_dir), "label": "Synthetic Export"},
            "outcome": "synth_outcome",
            "primary_exposure": "synth_signal",
            "analysis_design": {
                "analysis_family": "association_study",
                "analysis_unit": "icu_stay",
                "variance_estimator": "model_based",
            },
            "confirmations": {"extraction_completed": True, "plan_robustness_analysis_only": True},
        },
        lifecycle_write=False,
    )
    digest = study_contexts.scientific_configuration_sha256(study)
    run_id = "run_u20_class_a_001"
    run_dir = tmp_path / "runs" / run_id
    run_dir.mkdir(parents=True)

    context = _synthetic_context(unobserved_cov=True)
    plan = _synthetic_plan()
    review = build_plan_scientific_review(context=context, plan=plan)
    assert review.approval_allowed is False
    assert review.status == "changes_required"
    assert any(
        f.code == "REQUESTED_CONCEPT_NO_DATA" and f.severity == "blocker"
        for f in review.findings
    )
    review_dict = review.model_dump(mode="json")

    ctx_bytes = context.model_dump_json(indent=2).encode("utf-8")
    rev_bytes = json.dumps(review_dict, indent=2, sort_keys=True).encode("utf-8")
    (run_dir / "research_context.json").write_bytes(ctx_bytes)
    (run_dir / "agent_plan.json").write_text(plan.model_dump_json(indent=2), encoding="utf-8")
    (run_dir / "scientific_plan_review.json").write_bytes(rev_bytes)

    authority = PlanReviewAuthority.create(
        plan=plan,
        evidence_sha256={
            "research_context": hashlib.sha256(ctx_bytes).hexdigest(),
            SCIENTIFIC_PLAN_REVIEW_EVIDENCE_ID: hashlib.sha256(rev_bytes).hexdigest(),
        },
    )
    req = HumanReviewRequest.create(
        kind="scientific_stop",
        summary="Plan requires changes.",
        authority_sha256=canonical_sha256(authority.model_dump(mode="json")),
        payload={
            "reason": "plan_scientific_changes_required",
            "approval_allowed": False,
            "plan_review_authority": authority.model_dump(mode="json"),
        },
    )
    pending_obj = SimpleNamespace(run_id=run_id, run_dir=str(run_dir), requests=[req], plan=plan)
    assert (
        agent_pipeline_runs._pending_plan_approval_allowed(
            run_dir=run_dir, pending=pending_obj, plan_recommendation_complete=True
        )
        is False
    )

    entry = PendingReviewEntry(
        pipeline=SimpleNamespace(_config=SimpleNamespace(runner_kind="fake")),
        pending=pending_obj,
        wrapper_dir=run_dir,
        study=dict(study),
        provider={},
        acquisition=None,
        created_at=1_700_000_000.0,
        budget_mode="full_reviewed",
        prepared_package_binding={"export_sha256": "e" * 64},
    )
    monkeypatch.setattr(
        agent_pipeline_runs._PENDING_REVIEWS,
        "get",
        lambda key: entry if key == run_id else None,
    )
    monkeypatch.setattr(agent_pipeline_runs.dataio, "validate_research_pipeline_source", lambda *a, **kw: None)
    monkeypatch.setattr(agent_pipeline_runs.run_patient_grouping, "require_patient_groups_for_approval", lambda *a, **kw: None)
    with pytest.raises(agent_pipeline_runs.ResearchPipelineRunError) as refused:
        agent_pipeline_runs.resume_research_pipeline(
            run_id=run_id,
            study_context_id=study["id"],
            decision="approved",
            reviewer="synthetic_reviewer",
            note="",
            job=SimpleNamespace(id="job-refuse", emit=lambda *a, **kw: None),
            current_study_context=study,
        )
    assert refused.value.code == "scientific_plan_review_changes_required"

    run_row = {
        "run_id": run_id,
        "run_type": "full",
        "engine": "easyicu.research_agent.pipeline",
        "gate_status": "blocked",
        "run_status": "human_review_pending",
        "project_dir": str(run_dir),
        "scientific_configuration_sha256": digest,
        "pending_review_reason_codes": ["plan_scientific_changes_required"],
        "plan_approval_allowed": False,
        "artifact_names": ["agent_plan.json", "scientific_plan_review.json", "research_context.json"],
    }
    snapshot = workflow_module.build_research_workflow_snapshot(
        study=study,
        active_export_present=True,
        active_job=None,
        latest_run=run_row,
        plan_review_authority={
            **run_row,
            "resumable_here": True,
            "scientific_plan_review": review_dict,
        },
    )
    review_payload = {
        "run_id": run_id,
        "project_dir": str(run_dir),
        "artifact_payloads": {
            "agent_plan.json": plan.model_dump(mode="json"),
            "scientific_plan_review.json": review_dict,
        },
    }
    enriched = workflow_module._enrich_plan_review(
        snapshot, study=study, review=review_payload, run=run_row
    )
    assert enriched.next_action_code == "plan_scientific_changes_required"
    assert enriched.plan_execution_ready is False
    questions = enriched.plan_review_summary["authorization_questions"]
    assert any(q.get("code") == "REQUESTED_CONCEPT_NO_DATA" for q in questions)
    item = next(q for q in questions if q.get("code") == "REQUESTED_CONCEPT_NO_DATA")
    options = item.get("decision_context", {}).get("options") or []
    assert len(options) >= 2
    assert all(opt["kind"] == "prefill" for opt in options)

    rendered = _render_confirmation_card(enriched.model_dump(mode="json"))
    assert "Approve and start analysis" not in rendered["html"]
    assert 'data-gpi-plan-decision-code="REQUESTED_CONCEPT_NO_DATA"' in rendered["html"]
    assert "data-gpi-composer-prefill=" in rendered["html"]
    assert "data-gpi-plan-decision-prefill=" in rendered["html"]
