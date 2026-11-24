"""Coverage of source scope, registered analysis roles, and standard report products."""

from types import SimpleNamespace

import pytest

from easyicu.databases import profiles
from easyicu.research_agent.authority.current_case_scientific_runtime import (
    build_current_case_scientific_runtime_authority,
)
from easyicu.research_agent.contracts.model_terms import PlannedModelRequirement
from easyicu.research_agent.orchestration.progressive_planning import question_requirement_outcome
from easyicu.research_agent.planning.cohort_contract import CohortDefinition
from easyicu.research_agent.planning.question_requirements import (
    QuestionRequirement,
    judge_question_requirements,
    question_requirements_on_plan_under_review,
)
from easyicu.research_agent.schema import (
    COHORT_DEFINITION_COHORT_OUTPUT,
    COHORT_DEFINITION_FLOW_OUTPUT,
    AnalysisPlan,
    AnalysisStep,
    CohortDefinitionSpec,
    CohortDescriptor,
    ResearchContext,
)
from easyicu.webserver.pi_copilot.plan_decisions import unlisted_question_population
from tests.support.continuous_survival import continuous_authority_body


@pytest.fixture
def source(monkeypatch):
    profile = profiles.DatabaseProfile(
        key="northstar", display_name="Northstar", aliases=("Northstar registry",),
        display_order=1, stay_table="icu_episodes", stay_id_col="source_episode",
    )
    monkeypatch.setattr(profiles, "iter_database_profiles", lambda **kwargs: (profile,))
    return profile


def _requirement(*clauses, concepts=()):
    return QuestionRequirement(
        id="r1", kind="analysis", aim_role="primary", quote="；".join(clauses),
        clauses=list(clauses), concepts=list(concepts), coverage="plan",
    )


def _association_plan(question):
    cohort_product = "cohort:synthetic"
    return AnalysisPlan(
        research_question=question, cohort=CohortDefinition(name="synthetic", selection_mode="all_input_rows"),
        display_labels={"signal_grade": "信号等级", "recovery_hours": "恢复时长", "return_event": "再次就诊"},
        steps=[
            AnalysisStep(
                step_id="scope", intent="Publish the source-bound cohort.",
                method="cohort_definition",
                expected_outputs=[cohort_product, COHORT_DEFINITION_COHORT_OUTPUT, COHORT_DEFINITION_FLOW_OUTPUT],
                inputs=["export_episode"],
                cohort_definition_spec=CohortDefinitionSpec(identity_column="export_episode"),
            ),
            *[
                AnalysisStep(
                    step_id=outcome, intent="Fit the declared endpoint model.",
                    method="adjusted_association_models", expected_outputs=["table:adjusted_association_estimates"],
                    planned_analysis_role=role, inputs=[cohort_product, "signal_grade", outcome],
                    model_requirements=[PlannedModelRequirement(
                        requirement_id=outcome, outcome=outcome, outcome_type=kind,
                        method_family=method, exposure_source="signal_grade",
                        analysis_role=role, analysis_set="source_aware",
                    )],
                )
                for outcome, role, kind, method in (
                    ("recovery_hours", "primary", "continuous", "statsmodels_ols"),
                    ("return_event", "secondary", "binary", "logistic_regression"),
                )
            ],
        ],
    )


def _context(plan, source):
    return ResearchContext(
        research_question=plan.research_question, variables=[],
        cohort=CohortDescriptor(
            cohort_name="synthetic", database=source.key, n_stays=0, id_columns=["export_episode"],
            provenance={"analysis_unit": "icu_stay", "stay_id_columns": ["export_episode"]},
        ),
    )


def test_compound_primary_aim_binds_source_exposure_and_both_outcomes(source, tmp_path):
    req = _requirement(
        "在 Northstar registry ICU 患者中", "信号等级", "与恢复时长", "和再次就诊有什么关系",
        concepts=("signal_grade", "recovery_hours", "return_event"),
    )
    plan = _association_plan(req.quote)
    findings = question_requirement_outcome(
        context=_context(plan, source), plan=plan, run_dir=tmp_path,
        facts=SimpleNamespace(family_template=True, question_requirements=(req,)),
    )
    assert not findings
    assert not question_requirements_on_plan_under_review(findings, plan=plan, run_dir=tmp_path)


def _judge(plan, req, *, family_template=True):
    return judge_question_requirements(
        (req,), plan=plan, family_template=family_template,
        relatives=lambda concept: frozenset({concept}), check_gap=lambda gap: pytest.fail("Unexpected gap"),
        question=plan.research_question,
    )[0]


@pytest.mark.parametrize("family_template", [True, False])
def test_standard_survival_report_clauses_use_the_same_sections_on_both_routes(family_template):
    req = _requirement(
        "Include Table 1", "Kaplan–Meier curves", "Cox summary figure",
        concepts=("sensor_x", "event_y", "unrelated_parent_metadata"),
    )
    policy = QuestionRequirement(
        id="r2", kind="claim_boundary_statement",
        quote="Do not report a single HR when PH fails", coverage="plan",
    )
    authority = build_current_case_scientific_runtime_authority(continuous_authority_body(
        development_execution_only_allowed=True, exposure_column="sensor_x", event_column="event_y",
    ))
    plan = authority.development_execution_only_plan(research_question=f"{req.quote}；{policy.quote}")
    result = _judge(plan, req, family_template=family_template)
    assert result.disposition == "covered"
    assert all(row["disposition"] == "covered_by_default_section" for row in result.clauses)
    assert _judge(plan, policy, family_template=family_template).owner_step_ids

    stripped = plan.model_copy(update={"steps": [step for step in plan.steps if not step.figure_panels]})
    assert [row["disposition"] for row in _judge(stripped, req, family_template=family_template).clauses] == [
        "covered_by_default_section", "not_covered", "not_covered",
    ]


def test_registered_column_still_needs_a_matching_role_and_whole_clause():
    req = _requirement(
        "与恢复时长", "和再次就诊的分层交互分析",
        concepts=("signal_grade", "recovery_hours", "return_event"),
    )
    plan = _association_plan(req.quote)
    result = _judge(plan, req)
    assert result.disposition == "not_covered"
    assert [row["disposition"] for row in result.clauses] == ["covered", "not_covered"]


def test_plan_card_uses_the_selected_dataset_for_an_icu_population(source):
    study = {
        "question": "在 Northstar registry ICU 患者中，信号等级如何分布？",
        "data_source": {"database": source.key},
        "analysis_design": {"analysis_unit": "icu_stay"},
    }
    assert unlisted_question_population(study, None) == []
    assert unlisted_question_population({**study, "data_source": {"database": "different"}}, None)
