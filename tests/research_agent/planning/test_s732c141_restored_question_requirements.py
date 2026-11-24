"""Repair preserves the question's stated requirements and judges the revised plan."""

import json
from types import SimpleNamespace

import pytest

from easyicu.databases import profiles
from easyicu.research_agent.contracts.exposure_outcome_distribution import ExposureOutcomeDistributionSpec
from easyicu.research_agent.contracts.model_terms import PlannedModelRequirement
from easyicu.research_agent.orchestration.progressive_planning import question_requirement_outcome
from easyicu.research_agent.orchestration.workflow import (
    human_review_requests_for_plan,
    planning_repair_prompt,
    run_plan_with_repairs,
)
from easyicu.research_agent.planning.question_requirements import (
    QUESTION_REQUIREMENTS_REVIEW_FILENAME,
    QuestionRequirement,
    judge_question_requirements,
    question_requirement_host_facts,
)
from easyicu.research_agent.schema import (
    COHORT_DEFINITION_COHORT_OUTPUT,
    COHORT_DEFINITION_FLOW_OUTPUT,
    AnalysisPlan,
    AnalysisStep,
    CohortDefinition,
    CohortDefinitionSpec,
    CohortDescriptor,
    ConceptDescriptor,
    ResearchContext,
    RuntimeOutcomeContract,
    VariableRole,
)

SCIENCE = "marker_q; with event_y"
STOP = "question_requirement_not_covered"


def _deferral(tmp_path, *, register_role):
    req = QuestionRequirement(
        id="r1", kind="analysis", aim_role="primary", quote=SCIENCE, coverage="plan",
        analysis_exposures=["marker_q"], clauses=["marker_q", "with event_y"],
        concepts=["marker_q", "event_y"],
    )
    other = QuestionRequirement(
        id="r2", kind="design_rationale", quote="Explain the design", coverage="plan",
    )
    question = f"{SCIENCE}. {other.quote}."
    context = ResearchContext(
        research_question=question, primary_exposure="marker_q", target_outcome="event_y",
        cohort=CohortDescriptor(cohort_name="synthetic", database="synthetic", n_stays=0),
        variables=[
            ConceptDescriptor(name="marker_q", role=VariableRole.LAB, dtype="float64"),
            ConceptDescriptor(name="event_y", role=VariableRole.OUTCOME, dtype="int64"),
        ],
    )
    model = PlannedModelRequirement(
        requirement_id="primary_effect", outcome="event_y", outcome_type="binary",
        method_family="logistic_regression", exposure_source="marker_q",
        analysis_role="primary", analysis_set="source_aware",
    )
    step = AnalysisStep(
        step_id="effect", inputs=["marker_q"], intent="Estimate the registered association.",
        expected_outputs=["table:adjusted_association_estimates"], planned_analysis_role="primary",
        method="adjusted_association_models",
    )
    revised = step.model_copy(update={
        "inputs": ["marker_q", "event_y"],
        "model_requirements": [model] if register_role else [],
    })
    restated = req.model_copy(update={"clauses": [], "analysis_exposures": []})
    drafts = iter([(step, [req, other]), (revised, [restated, other]), (revised, [restated, other])])

    def draft():
        planning_repair_prompt()
        step, requirements = next(drafts)
        plan = AnalysisPlan(research_question=question, steps=[step])
        findings = question_requirement_outcome(
            context=context, plan=plan, run_dir=tmp_path,
            facts=SimpleNamespace(family_template=True, question_requirements=requirements),
        )
        return human_review_requests_for_plan(
            findings=findings, plan=plan, question=question, require_plan_review=True,
            evidence=SimpleNamespace(root=tmp_path, records=lambda: ()),
        )

    requests, _ = run_plan_with_repairs(draft, check_failure=lambda _: {}, notify=lambda _: None)
    review = json.loads((tmp_path / QUESTION_REQUIREMENTS_REVIEW_FILENAME).read_text())
    (row,) = (row for row in review["judged"] if row["quote"] == SCIENCE)
    return row, requests


def test_restored_clauses_are_covered_by_revised_roles(tmp_path):
    row, requests = _deferral(tmp_path, register_role=True)

    assert row["disposition"] == "covered"
    assert row["restored_by_host"] is True
    assert row["aim_role"] == "primary" and row["analysis_exposures"] == ["marker_q"]
    assert row["concepts"] == ["marker_q", "event_y"] and row["owner_step_ids"] == ["effect"]
    assert [clause["disposition"] for clause in row["clauses"]] == ["covered", "covered"]
    assert all(request.payload.get("approval_allowed") is not False for request in requests)


def test_restored_clauses_still_require_the_registered_role(tmp_path):
    row, requests = _deferral(tmp_path, register_role=False)

    assert row["disposition"] == "not_covered"
    assert row["restored_by_host"] is True
    assert row.get("concepts") == ["marker_q", "event_y"]
    assert [clause["quote"] for clause in row["clauses"]] == ["marker_q", "with event_y"]
    assert all(clause["disposition"] == "not_covered" for clause in row["clauses"])
    assert any(request.payload.get("reason") == STOP for request in requests)


@pytest.mark.parametrize("family_template", [True, False])
def test_compound_report_clauses_use_typed_delivery_surfaces(family_template):
    quote = "marker_q; write it as a paper; give a PDF and references"
    row = QuestionRequirement(
        id="r1", kind="analysis", quote=quote, coverage="plan", concepts=["marker_q"],
        clauses=["marker_q", "write it as a paper", "give a PDF and references"],
    )
    owner = "scientific_runtime_contract:" + "a" * 64
    model = AnalysisStep(
        step_id="model", inputs=["marker_q", "event_y"], intent="Estimate the primary contrast.",
        planned_analysis_role="primary", method="signed_landmark_survival_suite",
        icu_rule_refs=[owner], runtime_outcome_contract=RuntimeOutcomeContract(owner_ref=owner, outcomes=["event_y"]),
        expected_outputs=["table:landmark_cox_summary"],
    )
    kinds = ("manuscript_pdf", "references")
    documents = [
        AnalysisStep(
            step_id=kind, intent="Publish the selected document.",
            host_delivery_kind=kind,
        ) for kind in kinds
    ]
    plan = AnalysisPlan(
        research_question=quote, steps=[model, *documents],
        deliverables={"confirmed": True, "requested": list(kinds), "source": "user_edit"},
    )

    def judge(candidate):
        return judge_question_requirements(
            [row], plan=candidate, question=quote, sealed=("marker_q", "event_y"),
            family_template=family_template, relatives=lambda c: frozenset({c}),
            check_gap=lambda _: pytest.fail("Unexpected gap"),
        )[0]

    assert judge(plan).disposition == "covered"
    absent = plan.model_copy(update={"steps": [model, documents[0]]})
    assert judge(absent).disposition == "not_covered"


def test_restored_named_diagnostic_uses_the_same_measured_input_guard():
    quote = "test the proportional hazards assumption"
    question = f"Model survival against marker_q, then {quote}; provide a PDF."
    req = QuestionRequirement(
        id="r1", kind="analysis", quote=quote, concepts=["marker_q"], coverage="plan",
    )
    report = QuestionRequirement(
        id="r2", kind="analysis", quote=f"{quote}; provide a PDF", concepts=["marker_q"],
        coverage="plan", clauses=[quote, "provide a PDF"],
    )
    owner = "scientific_runtime_contract:" + "a" * 64
    step = AnalysisStep(
        step_id="model", intent="Check the fitted model.", method="signed_landmark_survival_suite",
        planned_analysis_role="primary", inputs=["event_y"],
        icu_rule_refs=[owner], runtime_outcome_contract=RuntimeOutcomeContract(owner_ref=owner, outcomes=["event_y"]),
        expected_outputs=[
            "table:landmark_cox_summary", "table:landmark_ph_diagnostics",
            "table:landmark_rmst_summary", "table:landmark_time_varying_cox_summary",
        ],
    )
    doc = AnalysisStep(
        step_id="pdf", intent="Publish the selected document.", host_delivery_kind="manuscript_pdf",
    )
    def judge(inputs):
        plan = AnalysisPlan(
            analysis_type="survival_analysis", research_question=question,
            deliverables={"confirmed": True, "requested": ["manuscript_pdf"], "source": "user_edit"},
            steps=[step.model_copy(update={"inputs": inputs}), doc],
        )
        return judge_question_requirements(
            [req, report], plan=plan, question=question, family_template=True,
            relatives=lambda c: frozenset({c}), check_gap=lambda _: pytest.fail("Unexpected gap"),
        )

    assert judge(["event_y"])[0].disposition == "not_covered"
    assert judge(["event_y", "marker_q"])[1].disposition == "covered"


def test_whole_question_binds_its_typed_distribution_and_demo_source(monkeypatch):
    digest = "a" * 64
    profile = profiles.DatabaseProfile(
        key="ridge", display_name="Ridge", aliases=("Ridge archive",),
        display_order=1, stay_table="episodes", stay_id_col="episode_token",
    )
    monkeypatch.setattr(profiles, "iter_database_profiles", lambda **_: (profile,))
    monkeypatch.setattr(
        "easyicu.research_agent.planning.question_requirements.SOURCE_BY_ID",
        {"ridge_demo": SimpleNamespace(database="ridge", version="release", archive_sha256=digest)},
        raising=False,
    )
    occurrence = "在官方 Ridge archive 演示数据中估计 signal grade 脉冲标记在 ICU 人群中的发生比例"
    comparison = "并比较脉冲标记与非脉冲标记患者的复诊情况"
    question = f"{occurrence}，{comparison}"
    req = QuestionRequirement(
        id="r1", kind="analysis", aim_role="primary", quote=question, coverage="plan",
        clauses=[occurrence, comparison], concepts=["signal_grade", "return_event"],
        analysis_exposures=["signal_grade"],
    )
    cohort = "cohort:synthetic"
    plan = AnalysisPlan(
        research_question=question, cohort=CohortDefinition(name="synthetic", selection_mode="all_input_rows"),
        display_labels={"return_event": "复诊"},
        steps=[
            AnalysisStep(
                step_id="scope", intent="Publish the locked ICU-stay source.",
                method="cohort_definition", inputs=["episode_token"],
                expected_outputs=[cohort, COHORT_DEFINITION_COHORT_OUTPUT, COHORT_DEFINITION_FLOW_OUTPUT],
                cohort_definition_spec=CohortDefinitionSpec(identity_column="episode_token"),
            ),
            AnalysisStep(
                step_id="distribution", intent="Report exposure occurrence and outcome proportions.",
                inputs=[cohort, "signal_grade", "return_event"],
                method="descriptive", planned_analysis_role="primary",
                expected_outputs=["table:exposure_outcome_distribution"],
                descriptive_claim={"claim_ceiling": "descriptive_only", "unresolved_limitations": ["descriptive_study_design"]},
                exposure_outcome_distribution_spec=ExposureOutcomeDistributionSpec(
                    exposure="signal_grade", exposure_levels=[0, 1], outcome="return_event",
                    outcome_levels=[0, 1], outcome_positive_value=1, level_match_policy="exact_typed",
                    denominator_policy="all_declared_rows", missing_outcome_policy="fail_closed", confidence_level=0.95,
                ),
            ),
        ],
    )
    context = ResearchContext(
        research_question=question, variables=[],
        cohort=CohortDescriptor(cohort_name="synthetic", database="ridge", n_stays=0, id_columns=["episode_token"]),
        user_preferences={"data_constraints": json.dumps({"source_identity": {
            "database": "ridge", "registration_id": "ridge_registered", "source_id": "ridge_demo",
            "archive_sha256": digest, "version": "release",
        }})},
    )

    def judge(candidate, candidate_context):
        return judge_question_requirements(
            [req], plan=candidate, question=question, family_template=True,
            relatives=lambda c: frozenset({c}), check_gap=lambda _: pytest.fail("Unexpected gap"),
            host_facts=question_requirement_host_facts(
                context=candidate_context, plan=candidate, requirements=(req,),
            ),
        )[0]

    result = judge(plan, context)
    assert result.disposition == "covered"
    assert set(result.owner_step_ids) == {"scope", "distribution"}
    assert judge(plan, context.model_copy(update={"user_preferences": None})).disposition == "not_covered"
