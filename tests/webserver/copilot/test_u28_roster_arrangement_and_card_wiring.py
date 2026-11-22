"""Failing-first tests for U28 roster-arrangement end-to-end backend wiring.

Synthetic variable names only (no benchmark names or private data):
- (a) Unresolved arrangement choice projects into plan_review_summary.authorization_questions
      with executable typed options; recording a choice via PiCopilotService.confirm_plan_decision
      (typed button) or easyicu_confirm_plan_decision (chat tool) clears the projected card,
      carries the recorded ExposureArrangementDecision into the next plan launch, and shapes
      the materialization concept roster without inventing columns.
- (d) Ambiguous chat replies record nothing, keep the Configure grant intact, and leave
      the arrangement question pending on the projected plan card.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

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

_FIRST_COL = "syn_primary_marker"
_SECOND_COL = "syn_secondary_score"
_OUTCOME_COL = "syn_event_flag"
_COV_COL = "syn_baseline_age"


def _question_requirements_review() -> dict[str, Any]:
    return {
        "schema_version": "easyicu.question_requirements_review/1",
        "judged_on_plan_under_review": True,
        "judged": [
            {
                "id": "r1",
                "kind": "analysis",
                "quote": f"Assess {_FIRST_COL} and {_SECOND_COL} with {_OUTCOME_COL}.",
                "concepts": [_FIRST_COL, _SECOND_COL, _OUTCOME_COL],
                "disposition": "not_covered",
                "reason_code": "question_named_exposure_choice_required",
                "verified_by_host": True,
                "exposure_choice": {
                    "primary_exposure": _FIRST_COL,
                    "additional_exposures": [_SECOND_COL],
                    "options": ["analyse_both", "primary_and_secondary", "only_primary"],
                    "question": "Analyse both, keep primary and secondary, or use one column only?",
                },
            }
        ],
        "unstated": [],
    }


def _agent_plan_payload() -> dict[str, Any]:
    return {
        "research_question": f"Assess {_FIRST_COL} and {_SECOND_COL} with {_OUTCOME_COL}.",
        "analysis_type": "association_study",
        "design_selection": {
            "candidates": [
                {
                    "design_id": "syn_adjusted_association",
                    "disposition": "selected",
                }
            ]
        },
        "steps": [
            {
                "step_id": "primary_fit",
                "model_requirements": [
                    {
                        "analysis_role": "primary",
                        "exposure_source": _FIRST_COL,
                        "outcome": _OUTCOME_COL,
                        "covariates": [_COV_COL],
                    }
                ],
            }
        ],
    }


def _write_run_dir(
    project_root: Path,
    *,
    run_id: str,
    study: dict[str, Any],
    qr_review: dict[str, Any],
    agent_plan: dict[str, Any],
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    run_dir = project_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    digest = study_contexts.scientific_configuration_sha256(study)
    artifacts: dict[str, Any] = {
        "run_context.json": {
            "run_id": run_id,
            "study_id": study["id"],
            "scientific_configuration_sha256": digest,
            "mode": "research_agent_pipeline",
            "run_type": "full",
            "engine": "easyicu.research_agent.pipeline",
            "summary": {"execution_complete": False, "analysis_started": False},
            "local_first": {"uploads": 0},
        },
        "quality_gate.json": {
            "gate": {
                "status": "blocked",
                "reason": "human_plan_review_required",
                "reportable": False,
                "draft_unlocked": False,
            },
            "quality": [],
        },
        "scientific_plan_review.json": {
            "status": "changes_required",
            "findings": [],
        },
        "question_requirements_review.json": qr_review,
        "agent_plan.json": agent_plan,
        "source_run_manifest.json": {
            "schema_version": "easyicu.web-research-pipeline-projection/1",
            "engine": "easyicu.research_agent.pipeline",
            "run_id": run_id,
            "status": "human_review_pending",
        },
    }
    ledger_artifacts = []
    for name, payload in artifacts.items():
        path = run_dir / name
        raw = json.dumps(payload, indent=2).encode("utf-8")
        path.write_bytes(raw)
        ledger_artifacts.append({"name": name, "bytes": len(raw)})
    (run_dir / "evidence_ledger.json").write_text(
        json.dumps(
            {
                "schema_version": "easyicu.web-research-pipeline-ledger/1",
                "run_id": run_id,
                "run_type": "full",
                "engine": "easyicu.research_agent.pipeline",
                "status": "blocked",
                "artifacts": ledger_artifacts,
            }
        ),
        encoding="utf-8",
    )
    run_row = {
        "run_id": run_id,
        "study_id": study["id"],
        "project_dir": str(run_dir),
        "run_type": "full",
        "engine": "easyicu.research_agent.pipeline",
        "run_status": "human_review_pending",
        "gate_status": "blocked",
        "gate_reason": "human_plan_review_required",
        "scientific_configuration_sha256": digest,
        "artifact_names": list(artifacts.keys()),
    }
    return run_dir, artifacts, run_row


def _setup_fixture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    study_id: str = "study-u28-roster",
    run_id: str = "run_u28_roster_01",
) -> tuple[dict[str, Any], Path, Path, dict[str, Any], dict[str, Any], service_module.PiCopilotService, PiSessionRecord]:
    state_root = tmp_path / "state"
    state_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(study_contexts, "_CONFIG_PATH", state_root / "contexts.json")
    monkeypatch.setattr(plan_review_progress.state_paths, "state_root", lambda: state_root)
    projects_root = state_root / "runs"
    study_run_root = projects_root / study_id

    study = study_contexts.upsert_context(
        {
            "id": study_id,
            "question": f"Assess {_FIRST_COL} and {_SECOND_COL} with {_OUTCOME_COL}.",
            "primary_exposure": _FIRST_COL,
            "outcome": _OUTCOME_COL,
            "covariates": [_COV_COL],
            "covariate_selection": "exact",
            "covariate_authority": "user",
            "covariate_rationales": {_COV_COL: "Baseline demographic confounder."},
            "covariate_temporal_roles": {_COV_COL: "baseline_static"},
            "covariate_operationalizations": {_COV_COL: _COV_COL},
            "execution_concepts": {
                "primary_exposure": _FIRST_COL,
                "outcome": _OUTCOME_COL,
                "covariates": [_COV_COL],
            },
            "data_source": {"database": "miiv"},
        },
        active=True,
    )
    run_dir, payloads, run_row = _write_run_dir(
        study_run_root,
        run_id=run_id,
        study=study,
        qr_review=_question_requirements_review(),
        agent_plan=_agent_plan_payload(),
    )

    monkeypatch.setattr(service_module, "research_pipeline_project_root", lambda _sid=None: projects_root)
    monkeypatch.setattr(service_module, "list_bound_run_history", lambda **_kw: [run_row])
    monkeypatch.setattr(tools, "research_pipeline_project_root", lambda _sid=None: projects_root)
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
        session_id="sess-u28-roster",
        project_id=study_id,
        agent_mode="research",
        binding=AuthorityBinding(
            study_context_id=study_id,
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
    return study, projects_root, run_dir, payloads, run_row, service, record


def _project_review_card(
    study: dict[str, Any],
    run_row: dict[str, Any],
    payloads: dict[str, Any],
    *,
    reason_code: str = "question_requirement_not_covered",
) -> Any:
    review_authority = {
        "run_id": run_row["run_id"],
        "study_id": study["id"],
        "scientific_configuration_sha256": run_row["scientific_configuration_sha256"],
        "resumable_here": True,
        "plan_approval_allowed": False,
        "requests": [
            {
                "review_id": "rev_1",
                "kind": "plan_review",
                "reason_code": reason_code,
                "approval_allowed": False,
            }
        ],
        "scientific_plan_review": payloads["scientific_plan_review.json"],
        "question_requirements": {
            "question_requirements_review.json": payloads["question_requirements_review.json"],
        },
        "question_requirements_recorded": ["question_requirements_review.json"],
    }
    snapshot = build_research_workflow_snapshot(
        study=study,
        active_export_present=True,
        active_job=None,
        latest_run=run_row,
        plan_review_authority=review_authority,
    )
    return _enrich_plan_review(
        snapshot,
        study=study,
        review={"project_dir": run_row["project_dir"], "artifact_payloads": payloads},
        run=run_row,
    )


def test_roster_arrangement_button_clears_projected_card_and_shapes_roster_analyse_both(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    study, project_root, _run_dir, payloads, run_row, service, record = _setup_fixture(
        tmp_path, monkeypatch,
    )

    # 1. Before choice: projected plan card exposes ROSTER_ARRANGEMENT_CHOICE in authorization_questions.
    before = _project_review_card(study, run_row, payloads)
    summary_before = before.plan_review_summary or {}
    auth_before = summary_before.get("authorization_questions") or []
    arrangement_q = next(
        (q for q in auth_before if q.get("code") == plan_decisions.ROSTER_ARRANGEMENT_DECISION),
        None,
    )
    assert arrangement_q is not None
    assert arrangement_q.get("requires_user_authorization") is True
    ctx = arrangement_q["decision_context"]
    assert [opt["option_id"] for opt in ctx["options"]] == [
        "analyse_both",
        "primary_and_secondary",
        "use_first_only",
        "use_second_only",
    ]
    assert len(ctx["card_sha256"]) == 64

    # 2. Typed button click through PiCopilotService.confirm_plan_decision succeeds.
    receipt = service.confirm_plan_decision(
        record.session_id,
        project_id=record.project_id,
        decision_code=plan_decisions.ROSTER_ARRANGEMENT_DECISION,
        option_id="analyse_both",
        expected_revision=int(study["revision"]),
        run_id=run_row["run_id"],
        card_sha256=ctx["card_sha256"],
    )
    assert receipt["code"] == "plan_decision_confirmed"
    assert receipt["next_action"] == "replan"

    updated = study_contexts.get_context(study["id"])
    assert updated is not None
    assert updated["confirmations"]["plan_roster_arrangement_analyse_both"] is True

    # 3. Next projected card clears the arrangement question.
    after = _project_review_card(updated, run_row, payloads)
    summary_after = after.plan_review_summary or {}
    auth_after = summary_after.get("authorization_questions") or []
    assert not any(
        q.get("code") == plan_decisions.ROSTER_ARRANGEMENT_DECISION for q in auth_after
    )
    assert "exposure_arrangement" not in summary_after

    # 4. Next plan launch carries the recorded ExposureArrangementDecision even on a fresh plan (source_run_id="").
    carried = agent_pipeline_runs._carried_exposure_decisions(
        study=updated,
        project_root=str(project_root),
        change_request=None,
        source_run_id="",
    )
    assert len(carried) == 1
    assert carried[0]["option"] == "analyse_both"
    assert carried[0]["primary"] == _FIRST_COL
    assert carried[0]["additional"] == [_SECOND_COL]
    assert carried[0]["source_run_id"] == run_row["run_id"]

    # 5. Roster builder follows analyse_both and never invents absent columns.
    foundation_profile = {
        "available_concepts": (_COV_COL, _OUTCOME_COL, _FIRST_COL, _SECOND_COL),
        "static_concepts": (_COV_COL,),
        "outcome_concepts": (_OUTCOME_COL,),
        "required_feature_concepts": (_FIRST_COL,),
    }
    roster = agent_pipeline_runs._materialization_concept_roster(
        foundation_profile=foundation_profile,
        development_resume_acquisition=None,
        exposure_decisions=carried,
    )
    assert _FIRST_COL in roster["required_feature_concepts"]
    assert _SECOND_COL in roster["required_feature_concepts"]

    # Absent second column must never be invented into the roster.
    profile_without_second = {
        **foundation_profile,
        "available_concepts": (_COV_COL, _OUTCOME_COL, _FIRST_COL),
    }
    roster_missing = agent_pipeline_runs._materialization_concept_roster(
        foundation_profile=profile_without_second,
        development_resume_acquisition=None,
        exposure_decisions=carried,
    )
    assert _SECOND_COL not in roster_missing["required_feature_concepts"]


def test_roster_arrangement_use_first_only_and_use_second_only_shape_roster(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    study, project_root, _run_dir, payloads, run_row, service, record = _setup_fixture(
        tmp_path, monkeypatch, study_id="study-u28-first", run_id="run_u28_first_01",
    )
    before = _project_review_card(study, run_row, payloads)
    arrangement_q = next(
        q
        for q in (before.plan_review_summary or {}).get("authorization_questions") or ()
        if q.get("code") == plan_decisions.ROSTER_ARRANGEMENT_DECISION
    )

    # Use chat tool for use_first_only.
    tool_ctx = ToolExecutionContext(
        session=record,
        user_message=f"Use {_FIRST_COL} only",
        allowed_actions={"configure"},
        confirm_plan_decision=lambda **kw: service.confirm_plan_decision(
            record.session_id,
            project_id=record.project_id,
            expected_revision=int(study["revision"]),
            run_id=run_row["run_id"],
            **kw,
        ),
    )
    res = tools.execute_tool(
        "easyicu_confirm_plan_decision",
        {
            "decision_code": plan_decisions.ROSTER_ARRANGEMENT_DECISION,
            "option_id": "use_first_only",
            "card_sha256": arrangement_q["decision_context"]["card_sha256"],
        },
        tool_ctx,
    )
    assert res["status"] == "ok"
    updated_first = study_contexts.get_context(study["id"])
    assert updated_first is not None

    carried_first = agent_pipeline_runs._carried_exposure_decisions(
        study=updated_first,
        project_root=str(project_root),
        change_request=None,
        source_run_id="",
    )
    assert carried_first[0]["option"] == "only_primary"
    assert carried_first[0]["primary"] == _FIRST_COL
    assert carried_first[0]["additional"] == [_SECOND_COL]

    foundation_both = {
        "available_concepts": (_COV_COL, _OUTCOME_COL, _FIRST_COL, _SECOND_COL),
        "static_concepts": (_COV_COL,),
        "outcome_concepts": (_OUTCOME_COL,),
        "required_feature_concepts": (_FIRST_COL, _SECOND_COL),
    }
    roster_first = agent_pipeline_runs._materialization_concept_roster(
        foundation_profile=foundation_both,
        development_resume_acquisition=None,
        exposure_decisions=carried_first,
    )
    assert roster_first["required_feature_concepts"] == (_FIRST_COL,)

    # Separate study choosing use_second_only via button.
    study2, project_root2, _rd2, payloads2, run_row2, service2, record2 = _setup_fixture(
        tmp_path / "second", monkeypatch, study_id="study-u28-second", run_id="run_u28_second_01",
    )
    before2 = _project_review_card(study2, run_row2, payloads2)
    q2 = next(
        q
        for q in (before2.plan_review_summary or {}).get("authorization_questions") or ()
        if q.get("code") == plan_decisions.ROSTER_ARRANGEMENT_DECISION
    )
    receipt2 = service2.confirm_plan_decision(
        record2.session_id,
        project_id=record2.project_id,
        decision_code=plan_decisions.ROSTER_ARRANGEMENT_DECISION,
        option_id="use_second_only",
        expected_revision=int(study2["revision"]),
        run_id=run_row2["run_id"],
        card_sha256=q2["decision_context"]["card_sha256"],
    )
    assert receipt2["code"] == "plan_decision_confirmed"
    updated_second = study_contexts.get_context(study2["id"])
    assert updated_second is not None
    assert updated_second["execution_concepts"]["primary_exposure"] == _SECOND_COL

    carried_second = agent_pipeline_runs._carried_exposure_decisions(
        study=updated_second,
        project_root=str(project_root2),
        change_request=None,
        source_run_id="",
    )
    assert carried_second[0]["option"] == "only_primary"
    assert carried_second[0]["primary"] == _SECOND_COL
    assert carried_second[0]["additional"] == [_FIRST_COL]

    roster_second = agent_pipeline_runs._materialization_concept_roster(
        foundation_profile=foundation_both,
        development_resume_acquisition=None,
        exposure_decisions=carried_second,
    )
    assert roster_second["required_feature_concepts"] == (_SECOND_COL,)


@pytest.mark.parametrize(
    "ambiguous_reply",
    ["either one is fine", "sounds good", "都可以，你决定吧"],
)
def test_ambiguous_chat_answer_records_nothing_and_leaves_projected_card_pending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ambiguous_reply: str,
) -> None:
    study, _project_root, _run_dir, payloads, run_row, service, record = _setup_fixture(
        tmp_path, monkeypatch,
    )
    before = _project_review_card(study, run_row, payloads)
    arrangement_q = next(
        q
        for q in (before.plan_review_summary or {}).get("authorization_questions") or ()
        if q.get("code") == plan_decisions.ROSTER_ARRANGEMENT_DECISION
    )

    tool_ctx = ToolExecutionContext(
        session=record,
        user_message=ambiguous_reply,
        allowed_actions={"configure"},
        confirm_plan_decision=lambda **kw: service.confirm_plan_decision(
            record.session_id,
            project_id=record.project_id,
            expected_revision=int(study["revision"]),
            run_id=run_row["run_id"],
            **kw,
        ),
    )
    res = tools.execute_tool(
        "easyicu_confirm_plan_decision",
        {
            "decision_code": plan_decisions.ROSTER_ARRANGEMENT_DECISION,
            "option_id": "analyse_both",
            "card_sha256": arrangement_q["decision_context"]["card_sha256"],
        },
        tool_ctx,
    )
    assert res["status"] == "blocked"
    assert res["code"] == "plan_decision_reply_ambiguous"
    assert tool_ctx.grant.consume_once("configure") == "granted"

    after_study = study_contexts.get_context(study["id"])
    assert after_study is not None
    assert after_study["revision"] == study["revision"]
    assert after_study["confirmations"] == study["confirmations"]

    after_card = _project_review_card(after_study, run_row, payloads)
    assert any(
        q.get("code") == plan_decisions.ROSTER_ARRANGEMENT_DECISION
        for q in (after_card.plan_review_summary or {}).get("authorization_questions") or ()
    )
