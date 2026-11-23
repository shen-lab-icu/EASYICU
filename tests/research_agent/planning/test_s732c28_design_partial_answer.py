"""Synthetic design-gap review and manuscript scope tests."""
import json
from types import SimpleNamespace

import pytest

from easyicu.research_agent.authority.current_case_scientific_runtime import build_current_case_scientific_runtime_authority
from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.contracts.analysis_design import PlanScientificReview
from easyicu.research_agent.orchestration.progressive_planning import question_requirement_outcome
from easyicu.research_agent.planning.question_requirements import (
    QUESTION_REQUIREMENTS_FILENAME, QuestionRequirement, analysis_plan_sha256, judge_question_requirements,
    judge_recorded_requirements,
    question_requirement_findings,
    recorded_requirement_omissions,
)
from easyicu.research_agent.reporting.plan_review_limitations import (
    audit_bound_plan_review_limitations, audit_plan_review_scope, writer_plan_review_limitations,
)
from easyicu.research_agent.reporting.manuscript_method_facts import place_manuscript_method_facts
from easyicu.research_agent.reporting.manuscript_post import bind_numeric_values
from easyicu.research_agent.schema import CohortDescriptor, ResearchContext
from easyicu.webserver.pi_copilot.question_requirement_notes import question_requirement_forward_decision
from tests.support.continuous_survival import continuous_authority_body

CLAUSE = "Exclude prevalent exposure before follow-up start"


def authority(cutoff=0.0):
    body = continuous_authority_body(development_execution_only_allowed=True,
        exposure_column="signal_a", event_column="event_b", followup_time_column="duration_c")
    binary = {"schema_version": "easyicu.landmark_survival_runtime_authority/1",
        "authority_kind": "landmark_survival_suite", "plan_method": "signed_landmark_survival_suite",
        "exposure_status_column": body.pop("exposure_column"), "exposure_onset_column": "onset_a",
        "exposure_onset_representation": "first_truthy_event_time",
        "prevalent_exposure_cutoff_hours": cutoff, "prevalent_exposure_action": "exclude",
        "exposed_group_label": "Present", "comparator_group_label": "Absent",
        "derived_exposure_column": "at_landmark", "effect_measure": "hazard_ratio",
        "uncertainty_method": "wald_95_ci", "non_ph_alternative": None, "rmst_product": None}
    for key in ("exposure_label", "exposure_unit", "exposure_window_summary", "exposure_increment_rule",
                "spline_knot_quantiles", "spline_reference", "curve_quantile_range", "curve_points",
                "functional_form_alpha", "functional_form_policy", "descriptive_grouping", "spline_product"):
        body.pop(key, None)
    body["plan_outputs"] = [p for p in body["plan_outputs"] if "spline" not in p]
    return build_current_case_scientific_runtime_authority({**body, **binary})


def judgment(auth, clause=CLAUSE, *, question=None):
    question = clause if question is None else question
    req = QuestionRequirement(id="r1", kind="analysis", quote=clause,
                              concepts=["signal_a", "event_b"], coverage="plan", aim_role="secondary")
    plan = auth.development_execution_only_plan(research_question=question)
    facts = ({"facet": "landmark_survival_runtime", "concepts": [], "source": "host_verified",
              "source_ref": "synthetic", "statement": auth.model_dump(mode="json"),
              "plan_sha256": analysis_plan_sha256(plan)},)
    result = judge_question_requirements([req], plan=plan, family_template=True,
        relatives=lambda value: frozenset({value}), check_gap=lambda gap: None,
        question=question, host_facts=facts)[0]
    return req, plan, result


def test_gap_and_forward_offer_are_typed_and_plan_bound():
    req, plan, result = judgment(authority())
    clause = result.clauses[0]
    assert clause["reason_code"] == "design_clause_unsatisfiable_under_design"
    assert "retains" in clause["design_gap"]["explanation"]
    finding, = question_requirement_findings([result])
    offer = question_requirement_forward_decision(finding.detail["requirements"], judged_on_plan_under_review=True)
    alternatives = offer["requirements"][0]["design_gap"]["alternatives"]
    assert any(x["design"] == "time_varying_exposure" and x["executable"] for x in alternatives)
    assert any(x["design"] == "sequential_trial" and not x["executable"] for x in alternatives)
    assert [(x["option_id"], x["kind"]) for x in offer["decision_context"]["options"]] == [
        ("regenerate_plan", "prefill"),
        ("revise_to_time_varying_exposure", "prefill"),
        ("revise_to_clone_censor_weight", "prefill"),
    ]
    assert any(x.get("design") == "time_varying_exposure" and x["kind"] == "prefill" for x in offer["decision_context"]["options"])
    assert question_requirement_forward_decision([result.row()], judged_on_plan_under_review=False) is None
    _, _, paraphrase = judgment(authority(), "Exclude exposure occurring before follow-up entry (prevalent exposure)")
    assert paraphrase.clauses[0]["reason_code"] == "design_clause_unsatisfiable_under_design"
    unsigned = judge_question_requirements([req], plan=plan, family_template=True,
        relatives=lambda value: frozenset({value}), check_gap=lambda gap: None, question=CLAUSE)[0]
    assert unsigned.disposition == "not_covered"
    assert "design_gap" not in unsigned.clauses[0]


@pytest.mark.parametrize("explicit", [False, True], ids=["supporting_unquoted", "supporting_quoted"])
def test_confirmed_omission_is_bound_and_abstract_cannot_claim_it(tmp_path, explicit):
    auth = authority()
    question = CLAUSE if explicit else "Estimate the association between signal_a and event_b."
    req, plan, _ = judgment(auth, question=question)
    context = ResearchContext(research_question=question, variables=[], cohort=CohortDescriptor(
        cohort_name="synthetic", database="synthetic", n_stays=0, id_columns=[]))
    question_requirement_outcome(context=context, plan=plan,
        facts=SimpleNamespace(family_template=True, question_requirements=(req,)),
        run_dir=tmp_path, runtime_authority=auth)
    record = json.loads((tmp_path / QUESTION_REQUIREMENTS_FILENAME).read_text())
    confirmed = judge_recorded_requirements(record, plan=plan, adopt_default_limitation=True)
    assert confirmed.judged[0].disposition == ("not_covered" if explicit else "adopted_default_with_limitation")
    assert confirmed.judged[0].clauses[0]["design_gap"]["reason_code"] == "design_clause_unsatisfiable_under_design"
    if explicit:
        assert any(f.detail.get("approval_allowed") is False for f in confirmed.findings())
        record.pop("question")
        assert judge_recorded_requirements(record, plan=plan, adopt_default_limitation=True).judged[0].disposition == "not_covered"
        return
    assert not any(f.severity == "error" for f in confirmed.findings())
    omissions = recorded_requirement_omissions(tmp_path, plan)
    assert omissions[0]["design_gap"]["reason_code"] == "design_clause_unsatisfiable_under_design"
    review = PlanScientificReview(status="analysis_only", approval_allowed=True, top_journal_candidate=False,
        score=70, dimension_scores={}, facts={"unanswered_question_requirements": omissions},
        context_sha256="a" * 64, plan_sha256=analysis_plan_sha256(plan), literature_sha256="b" * 64,
        figure_strategy_sha256="c" * 64, generated_at="2026-10-09T00:00:00Z")
    source = tmp_path / "scientific_plan_review.json"
    source.write_text(review.model_dump_json(), encoding="utf-8")
    store = EvidenceStore(tmp_path, enforcement_mode="strict")
    store.register_file(kind="log", source_path=source, description="Approved plan review",
        evidence_id="scientific_plan_review", producer="plan_scientific_review", generation_mode="deterministic_skill")
    limitations, failure = writer_plan_review_limitations(store)
    assert failure is None
    assert "not met" in limitations[0].text and "retains" in limitations[0].text
    assert "time-varying" in limitations[0].text
    scaffold, _ = place_manuscript_method_facts("## Abstract\n\n## Limitations\n", limitations)
    safe, removed = store.enforce_evidence_bound_scaffold(scaffold, per_step_records=[])
    assert not removed
    bound = store.bind_manuscript(safe, per_step_records=[])
    _, _, untraced = bind_numeric_values(bound, evidence=store, per_step_records=[])
    assert not untraced
    assert audit_bound_plan_review_limitations(bound, evidence=store, per_step_records=[]) is None
    manuscript = "## Abstract\nWe excluded prevalent exposure before follow-up start.\n\n## Limitations\n" + limitations[0].scaffold
    assert audit_plan_review_scope(manuscript, limitations, lambda value: value) is not None
    passive = manuscript.replace("We excluded prevalent exposure", "Prevalent exposure was excluded")
    assert audit_plan_review_scope(passive, limitations, lambda value: value) is not None
    implicit = manuscript.replace("We excluded prevalent exposure before follow-up start.",
                                  "Exposures before the landmark were excluded.")
    assert audit_plan_review_scope(implicit, limitations, lambda value: value) is not None
    qualified = manuscript.replace("We excluded prevalent exposure", "We did not exclude prevalent exposure")
    assert audit_plan_review_scope(qualified, limitations, lambda value: value) is None
    clean = manuscript.replace("We excluded prevalent exposure before follow-up start.", "We performed a landmark analysis.")
    assert audit_plan_review_scope(clean, limitations, lambda value: value) is None


def test_satisfiable_clause_remains_covered():
    _, _, result = judgment(authority(), "Exclude prevalent exposure")
    assert result.disposition == "covered"
    assert result.clauses[0]["reason_code"] == "typed_survival_design_present"
    _, _, incompatible = judgment(authority())
    assert incompatible.clauses[0]["reason_code"] == "design_clause_unsatisfiable_under_design"
