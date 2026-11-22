"""Host review of synthetic landmark-survival and source-population clauses."""

import json
from types import SimpleNamespace

import pytest

from easyicu.databases.profiles import get_database_profile
from easyicu.outcome_availability import FixedHorizonMortalityEndpoint
from easyicu.research_agent.authority.current_case_scientific_runtime import (
    build_current_case_scientific_runtime_authority,
)
from easyicu.research_agent.orchestration.progressive_planning import question_requirement_outcome
from easyicu.research_agent.planning.cohort_contract import CohortDefinition
from easyicu.research_agent.planning.question_requirements import (
    QUESTION_REQUIREMENTS_FILENAME,
    QuestionRequirement,
    analysis_plan_sha256,
    judge_question_requirements,
    judge_recorded_requirements,
    question_requirement_findings,
    question_requirements_on_plan_under_review,
    recorded_requirement_omissions,
)
from easyicu.research_agent.schema import CohortDescriptor, ResearchContext
from easyicu.webserver.pi_copilot.question_requirement_notes import question_requirement_forward_decision
from tests.support.continuous_survival import continuous_authority_body


EXPOSURE = "marker_x"
ONSET = "marker_first_present"
EVENT = "event_y"
FOLLOWUP = "observed_duration"
ALIGN = "预先统一时间零点、暴露界定与随访开始时间"
NO_BACKFILL = "不要用后续事件回填基线分组"
PREVALENCE = "区分并排除现患暴露"
RISK_SET = "Exclude events and censoring at or before the landmark"
ENDPOINT = "State how death, discharge and censoring are handled"
UNSUPPORTED = "Fit a competing risks model for discharge"


def _authority(*, continuous=False, onset=True, **overrides):
    body = continuous_authority_body(
        development_execution_only_allowed=True,
        exposure_column=EXPOSURE,
        event_column=EVENT,
        followup_time_column=FOLLOWUP,
        endpoint_censoring_rule="Death is an event, with administrative censoring at the horizon. "
        "Discharge does not end follow-up.",
    )
    if not continuous:
        binary = {
            "schema_version": "easyicu.landmark_survival_runtime_authority/1",
            "authority_kind": "landmark_survival_suite",
            "plan_method": "signed_landmark_survival_suite",
            "exposure_status_column": body.pop("exposure_column"),
            "exposure_onset_column": ONSET,
            "prevalent_exposure_cutoff_hours": 0.0,
            "prevalent_exposure_action": "exclude",
            "exposed_group_label": "Marker present",
            "comparator_group_label": "Marker absent",
            "derived_exposure_column": "exposure_at_landmark",
            "effect_measure": "hazard_ratio",
            "uncertainty_method": "wald_95_ci",
            "non_ph_alternative": None,
            "rmst_product": None,
        }
        if onset:
            binary["exposure_onset_representation"] = "first_truthy_event_time"
        for key in (
            "exposure_label", "exposure_unit", "exposure_window_summary", "exposure_increment_rule",
            "spline_knot_quantiles", "spline_reference", "curve_quantile_range", "curve_points",
            "functional_form_alpha", "functional_form_policy", "descriptive_grouping", "spline_product",
        ):
            body.pop(key, None)
        body.update(binary)
        body["plan_outputs"] = [
            product for product in body["plan_outputs"] if "spline" not in product
        ]
    return build_current_case_scientific_runtime_authority({**body, **overrides})


def _host_fact(plan, facet, statement):
    return {
        "facet": facet,
        "concepts": [],
        "source": "host_verified",
        "source_ref": "synthetic_host_authority",
        "statement": statement,
        "plan_sha256": analysis_plan_sha256(plan),
    }


def _judge(plan, req, *facts):
    return judge_question_requirements(
        [req], plan=plan, family_template=True,
        relatives=lambda concept: frozenset({concept}), check_gap=lambda gap: pytest.fail("No gap declared"),
        question=plan.research_question, host_facts=facts,
    )[0]


def _requirement(clauses, *, concepts=(EXPOSURE, EVENT)):
    quote = "；".join(clauses)
    return QuestionRequirement(
        id="r1", kind="analysis", quote=quote, clauses=list(clauses) if len(clauses) > 1 else [],
        concepts=list(concepts), coverage="plan",
    )


def _record(tmp_path, plan, req, *, authority=None, profile=None):
    context = ResearchContext(
        research_question=req.quote,
        variables=[],
        cohort=CohortDescriptor(
            cohort_name="synthetic", database=profile.key if profile else "synthetic", n_stays=0,
            id_columns=[profile.stay_id_col] if profile else [],
        ),
    )
    findings = question_requirement_outcome(
        context=context, plan=plan, facts=SimpleNamespace(family_template=True, question_requirements=(req,)),
        run_dir=tmp_path, runtime_authority=authority,
    )
    return json.loads((tmp_path / QUESTION_REQUIREMENTS_FILENAME).read_text()), findings


def test_landmark_design_clauses_need_their_signed_facts_and_preserve_uncovered_cards(tmp_path, monkeypatch):
    clauses = (ALIGN, NO_BACKFILL, PREVALENCE, RISK_SET, ENDPOINT, UNSUPPORTED)
    req = _requirement(clauses)
    authority = _authority()
    plan = authority.development_execution_only_plan(research_question=req.quote)
    judgment = _judge(plan, req, _host_fact(plan, "landmark_survival_runtime", authority.model_dump(mode="json")))
    assert [row["disposition"] for row in judgment.clauses] == ["covered"] * len(clauses[:-1]) + ["not_covered"]
    primary = authority.governed_step(plan)
    assert all(row["evidence"]["owner_step_ids"] == [primary.step_id] for row in judgment.clauses[:-1])
    statement = judgment.clauses[2]["evidence"]["statement"]
    assert statement["prevalent_exposure_cutoff_hours"] == authority.prevalent_exposure_cutoff_hours
    assert statement["landmark_hours"] == authority.landmark_hours
    assert statement["exposure_onset_column"] == ONSET
    (finding,) = question_requirement_findings([judgment])
    assert [row["quote"] for row in finding.detail["requirements"]] == [UNSUPPORTED]
    assert question_requirement_forward_decision([judgment.row()], judged_on_plan_under_review=True)

    unsupported_prevalence = _requirement(("Exclude prevalent exposure before follow-up starts",))
    wrong_cutoff_plan = plan.model_copy(update={"research_question": unsupported_prevalence.quote})
    assert _judge(wrong_cutoff_plan, unsupported_prevalence, _host_fact(
        wrong_cutoff_plan, "landmark_survival_runtime", authority.model_dump(mode="json"),
    )).disposition == "not_covered"

    # A draft names the owner, but the final plan is the first to bind it.
    draft = plan.model_copy(update={"steps": [primary.model_copy(update={"runtime_outcome_contract": None})]})
    record, findings = _record(tmp_path, draft, req, authority=authority)
    assert findings[0].detail["approval_allowed"] is False
    reviewed = judge_recorded_requirements(record, plan=plan)
    assert reviewed.judged[0].clauses == judgment.clauses
    assert [row["quote"] for row in reviewed.findings()[0].detail["requirements"]] == [UNSUPPORTED]
    assert all(row["owner_step_ids"] == [primary.step_id] for row in reviewed.record["coverage"]["records"][:-1])
    assert judge_recorded_requirements(record, plan=draft).judged[0].clauses[0]["disposition"] == "not_covered"
    assert [row["quote"] for row in recorded_requirement_omissions(tmp_path, plan)] == [UNSUPPORTED]
    (review_finding,) = question_requirements_on_plan_under_review(findings, plan=plan, run_dir=tmp_path)
    assert [row["quote"] for row in review_finding.detail["requirements"]] == [UNSUPPORTED]

    fixed = FixedHorizonMortalityEndpoint(
        event_concept=EVENT, followup_concept=FOLLOWUP, horizon_days=authority.endpoint_horizon_days,
    )
    monkeypatch.setattr("easyicu.outcome_availability.fixed_horizon_mortality_endpoint", lambda column: fixed if column == EVENT else None)
    fixed_authority = _authority(endpoint_censoring_rule=fixed.censoring_rule)
    endpoint_req = _requirement((ENDPOINT,))
    fixed_plan = fixed_authority.development_execution_only_plan(research_question=endpoint_req.quote)
    fixed_judgment = _judge(fixed_plan, endpoint_req, _host_fact(
        fixed_plan, "landmark_survival_runtime", fixed_authority.model_dump(mode="json"),
    ))
    assert fixed_judgment.disposition == "covered"
    assert fixed_judgment.clauses[0]["evidence"]["statement"]["discharge_policy"]


@pytest.mark.parametrize("continuous", [False, True])
def test_atomic_clauses_distinguish_missing_onset_landmark_and_endpoint(continuous):
    authority = _authority(continuous=continuous, onset=False)
    req = _requirement((ALIGN,))
    plan = authority.development_execution_only_plan(research_question=req.quote)
    facts = _host_fact(plan, "landmark_survival_runtime", authority.model_dump(mode="json"))
    judgment = _judge(plan, req, facts)
    assert judgment.disposition == "covered"
    assert judgment.owner_step_ids == (authority.governed_step(plan).step_id,)
    assert judgment.fact
    assert _judge(plan, req).disposition == "not_covered"
    no_landmark = {key: value for key, value in facts["statement"].items() if key != "landmark_hours"}
    assert _judge(plan, req, {**facts, "statement": no_landmark}).disposition == "not_covered"
    assert _judge(plan, req, {**facts, "plan_sha256": "f" * 64}).disposition == "not_covered"

    for clause in (NO_BACKFILL, PREVALENCE):
        onset_request = _requirement((clause,))
        onset_plan = plan.model_copy(update={"research_question": onset_request.quote})
        assert _judge(onset_plan, onset_request, _host_fact(
            onset_plan, "landmark_survival_runtime", authority.model_dump(mode="json"),
        )).disposition == "not_covered"

    endpoint_req = _requirement((ENDPOINT,))
    incomplete = plan.model_copy(update={"research_question": endpoint_req.quote, "endpoint": None})
    assert _judge(incomplete, endpoint_req, _host_fact(
        incomplete, "landmark_survival_runtime", authority.model_dump(mode="json"),
    )).disposition == "not_covered"


def test_source_population_requires_the_matching_typed_cohort_owner(tmp_path):
    profile = get_database_profile("eicu")
    quote = f"ICU stays from {profile.display_name}"
    authority = _authority()
    plan = authority.development_execution_only_plan(research_question=quote).model_copy(update={
        "cohort": CohortDefinition(name="synthetic", selection_mode="all_input_rows"),
    })
    req = QuestionRequirement(
        id="r1", kind="definition", quote=quote, concepts=[profile.stay_id_col],
        note="Defines the input population.", coverage="definition_only",
    )
    fact = _host_fact(plan, "source_icu_population", {
        "database": profile.key, "stay_id_column": profile.stay_id_col,
    })
    judgment = _judge(plan, req, fact)
    assert judgment.disposition == "covered"
    assert judgment.owner_step_ids == (plan.steps[0].step_id,)

    for changed in (
        plan.model_copy(update={"steps": plan.steps[1:]}),
        plan.model_copy(update={"cohort": None}),
        plan.model_copy(update={"research_question": f"{quote} with condition_z"}),
    ):
        requirement = req.model_copy(update={"quote": changed.research_question})
        assert _judge(changed, requirement, {**fact, "plan_sha256": analysis_plan_sha256(changed)}).disposition == "not_covered"

    wrong_database = {**fact, "statement": {**fact["statement"], "database": "hirid"}}
    assert _judge(plan, req, wrong_database).disposition == "not_covered"

    record, findings = _record(tmp_path, plan, req, profile=profile)
    assert findings == []
    assert judge_recorded_requirements(record, plan=plan).judged[0].row() == judgment.row()
