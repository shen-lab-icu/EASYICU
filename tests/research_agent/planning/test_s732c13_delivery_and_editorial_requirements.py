"""Synthetic coverage regressions for delivery, claim boundaries and robustness."""

import pytest

from easyicu.research_agent.contracts.product_files import (
    HOST_DELIVERY_CLARIFICATION,
    HOST_DELIVERY_REASON,
    HOST_DELIVERY_KINDS,
    PlanDeliverables,
    RUN_DELIVERABLES,
    neutral_delivery_kinds,
)
from easyicu.research_agent.planning.question_requirements import (
    DEFAULT_SECTION_REASON,
    QuestionRequirement,
    judge_question_requirements,
    judge_recorded_requirements,
    question_requirement_coverage,
    question_requirement_findings,
    question_requirements_record,
    question_requirements_schema,
)
from easyicu.research_agent.planning.requirement_coverage import (
    bind_confirmed_host_delivery,
    bind_requested_host_delivery,
)
from easyicu.research_agent.planning.robustness_contract import RobustnessSpec
from easyicu.research_agent.schema import (
    AnalysisPlan,
    AnalysisStep,
    CohortDescriptor,
    MeasurementAuditProduct,
    MeasurementAuditSpec,
    ResearchContext,
    RobustnessReplayProduct,
    RobustnessReplaySpec,
)
from easyicu.webserver.pi_copilot.question_requirement_notes import question_requirement_forward_decision


DELIVERABLES = "结果表、清晰且可读的图表、正文、引用、Web 预览和可下载 PDF"
CLAIM_BOUNDARY = "明确保留证据无法支持的结论"
CHECKS = "必要的诊断和敏感性分析"
CONCEPTS = ["signal_x", "endpoint_y"]
QUESTION = (
    f"在模拟队列中评估 signal_x 与 endpoint_y 的关联，包括{CHECKS}、"
    f"{DELIVERABLES}；{CLAIM_BOUNDARY}。"
)


def _plan(question=QUESTION, *, audit=True, replay=True):
    steps = [
        AnalysisStep(
            step_id="association",
            intent="Estimate the association in the synthetic cohort.",
            planned_analysis_role="primary",
            inputs=CONCEPTS,
            expected_outputs=["table:association", "figure:association"],
        ),
        AnalysisStep(
            step_id="audit",
            intent="Run measurement diagnostics.",
            inputs=["signal_x"],
            expected_outputs=["table:measurement"],
            measurement_audit_spec=MeasurementAuditSpec(products=[
                MeasurementAuditProduct(product_id="measurement", audit="measurement_missingness"),
            ]) if audit else None,
        ),
        AnalysisStep(
            step_id="replay",
            intent="Run a sensitivity analysis.",
            planned_analysis_role="sensitivity",
            inputs=CONCEPTS,
            expected_outputs=["table:robustness_summary"],
            robustness_replay_spec=RobustnessReplaySpec(products=[
                RobustnessReplayProduct(product_id="robustness_summary", output="robustness_summary"),
            ]) if replay else None,
        ),
    ]
    return bind_requested_host_delivery(AnalysisPlan(
        research_question=question,
        analysis_type="association_study",
        steps=steps,
        robustness_specs=[RobustnessSpec(
            spec_id="complete_case",
            axis="missing",
            description="Use complete cases in the synthetic cohort.",
            missing_override={"strategy": "complete_case", "variables": CONCEPTS},
        )] if replay else [],
    ))


def _judge(plan, *requirements):
    return judge_question_requirements(
        requirements,
        plan=plan,
        family_template=True,
        relatives=lambda concept: frozenset({concept}),
        check_gap=lambda gap: pytest.fail("No capability gap is declared in this fixture."),
        question=plan.research_question,
    )


@pytest.mark.parametrize("explicit_clauses", [False, True])
def test_delivery_and_claim_boundary_are_independent_in_a_saved_requirement(explicit_clauses):
    plan = _plan()
    quote = f"{DELIVERABLES}；{CLAIM_BOUNDARY}"
    requirement = QuestionRequirement(
        id="r1",
        kind="analysis" if explicit_clauses else "delivery",
        quote=quote,
        coverage="plan",
        clauses=[DELIVERABLES, CLAIM_BOUNDARY] if explicit_clauses else [],
        deliverable_kinds=[] if explicit_clauses else list(RUN_DELIVERABLES),
    )
    assert neutral_delivery_kinds(quote) == ()
    assert neutral_delivery_kinds(DELIVERABLES) == tuple(RUN_DELIVERABLES)
    (judged,) = _judge(plan, requirement)
    assert judged.disposition == "covered"
    delivery, policy = judged.clauses
    assert delivery["quote"] == DELIVERABLES
    assert delivery["reason_code"] == HOST_DELIVERY_REASON
    assert set(delivery["evidence"]["owner_step_ids_by_kind"]) == set(RUN_DELIVERABLES)
    assert policy["quote"] == CLAIM_BOUNDARY
    assert policy["disposition"] == "covered_by_default_section"
    assert policy["reason_code"] == DEFAULT_SECTION_REASON
    assert policy["default_section"] == "Limitations"
    assert question_requirement_findings([judged]) == []
    assert question_requirement_forward_decision([judged.row()], judged_on_plan_under_review=True) is None

    record = question_requirements_record(
        route="family_template", plan=plan, requirements=[requirement],
        named=[], denoted={}, sealed=[], judged=[judged], unstated=[],
        coverage=_coverage(plan, judged),
    )
    reviewed = judge_recorded_requirements(record, plan=plan)
    assert reviewed.judged[0].row() == judged.row()
    assert {
        row["delivery_kind"] for row in reviewed.record["coverage"]["records"]
        if row["reason_code"] == HOST_DELIVERY_REASON
    } == set(RUN_DELIVERABLES)


def _coverage(plan, judged):
    context = ResearchContext(
        research_question=plan.research_question, variables=[],
        cohort=CohortDescriptor(cohort_name="synthetic", database="synthetic", n_stays=100),
    )
    return question_requirement_coverage([judged], context=context, plan=plan)


@pytest.mark.parametrize("quote", [CLAIM_BOUNDARY, "Explicitly withhold conclusions unsupported by the evidence."])
def test_standalone_claim_boundary_is_a_manuscript_default(quote):
    plan = _plan(f"Estimate the association. {quote}")
    req = QuestionRequirement(id="r1", kind="analysis", quote=quote, coverage="plan")
    (judged,) = _judge(plan, req)
    assert (judged.disposition, judged.default_section) == ("covered_by_default_section", "Limitations")
    kind = "claim_boundary_statement"
    assert kind in question_requirements_schema([])["items"]["properties"]["kind"]["enum"]
    declared = QuestionRequirement(id="r1", kind=kind, quote=quote, coverage="plan")
    assert _judge(plan, declared)[0].default_section == "Limitations"
    mislabeled = QuestionRequirement(id="r1", kind=kind, quote="Compare subgroups.", coverage="plan")
    assert _judge(plan, mislabeled)[0].disposition == "not_covered"


@pytest.mark.parametrize("clause", [CLAIM_BOUNDARY, "明确保留证据无法支持的结论并比较分组结果"])
def test_real_uncovered_requirements_keep_their_own_approval_stop(clause):
    uncovered = "Compare subgroups defined by a held-out signal."
    quote = f"{DELIVERABLES}；{clause}；{uncovered}"
    plan = _plan(f"Estimate the association. {quote}")
    req = QuestionRequirement(
        id="r1", kind="analysis", quote=quote, coverage="plan",
        clauses=[DELIVERABLES, clause, uncovered],
    )
    (judged,) = _judge(plan, req)
    (finding,) = question_requirement_findings([judged])
    assert finding.detail["approval_allowed"] is False
    assert [row["quote"] for row in finding.detail["requirements"]] == (
        [uncovered] if clause == CLAIM_BOUNDARY else [clause, uncovered]
    )
    forward = question_requirement_forward_decision([judged.row()], judged_on_plan_under_review=True)
    assert forward["code"] == "QUESTION_REQUIREMENT_NOT_COVERED"


@pytest.mark.parametrize("change", ["exclude_pdf", "ask_about_pdf", "no_figure"])
def test_mixed_delivery_preserves_selection_and_typed_output_gates(change):
    plan = _plan()
    quote = f"{DELIVERABLES}；{CLAIM_BOUNDARY}"
    req = QuestionRequirement(id="r1", kind="delivery", quote=quote, coverage="plan")
    document_kinds = tuple(kind for kind in HOST_DELIVERY_KINDS if kind != "manuscript_pdf")
    if change == "exclude_pdf":
        plan = bind_confirmed_host_delivery(plan, PlanDeliverables(
            requested=document_kinds, excluded=("manuscript_pdf",), confirmed=True, source="user_edit",
        ))
    elif change == "ask_about_pdf":
        plan = bind_confirmed_host_delivery(plan, PlanDeliverables(
            requested=document_kinds, check=("manuscript_pdf",), confirmed=False, source="detector_prefill",
        ))
    else:
        plan = plan.model_copy(update={"steps": [
            step.model_copy(update={"expected_outputs": [
                output for output in step.expected_outputs if not output.startswith("figure:")
            ]})
            for step in plan.steps
        ]})

    (judged,) = _judge(plan, req)
    delivery, policy = judged.clauses
    assert policy["disposition"] == "covered_by_default_section"
    findings = question_requirement_findings([judged])
    if change == "exclude_pdf":
        assert judged.disposition == "covered"
        assert set(delivery["evidence"]["owner_step_ids_by_kind"]) == set(RUN_DELIVERABLES) - {"manuscript_pdf"}
        assert not findings
    elif change == "ask_about_pdf":
        assert judged.disposition == "needs_clarification"
        assert findings[0].detail["reason"] == HOST_DELIVERY_CLARIFICATION
    else:
        assert judged.disposition == "not_covered"
        assert [row["quote"] for row in findings[0].detail["requirements"]] == [DELIVERABLES]


@pytest.mark.parametrize("quote", [CHECKS, "Provide the necessary diagnostics and sensitivity analyses"])
@pytest.mark.parametrize("extra_exposure_metadata", [False, True])
@pytest.mark.parametrize("audit,replay", [
    (True, True),
    (False, True),
    (True, False),
])
def test_combined_checks_require_both_typed_owners(quote, audit, replay, extra_exposure_metadata):
    plan = _plan(
        f"Estimate the association. {quote}.", audit=audit, replay=replay,
    )
    req = QuestionRequirement(
        id="r2", kind="analysis", quote=quote, concepts=CONCEPTS, coverage="plan",
        analysis_exposures=CONCEPTS if extra_exposure_metadata else [],
    )
    (judged,) = _judge(plan, req)
    if audit and replay:
        assert judged.disposition == "covered"
        assert judged.verified_by_host
        assert judged.delivery["owner_step_ids_by_kind"] == {
            "diagnostics": ["audit"], "sensitivity_analyses": ["replay"],
        }
    else:
        assert judged.disposition == "not_covered"
        assert question_requirement_findings([judged])[0].detail["approval_allowed"] is False
