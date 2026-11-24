"""Typed scientific decisions expose an affirmative choice or a way to revise."""

import re
from pathlib import Path

from easyicu.webserver.pi_copilot import plan_decisions as owner
from easyicu.webserver.pi_copilot import survival_plan_decision
from easyicu.webserver.pi_copilot.population_spec_review import population_missing_policy_question


def _assert_action(context):
    options = {row["option_id"]: row for row in context["options"]}
    if recommended := context.get("recommended_option_id"):
        assert options[recommended]["kind"] == "decision"
        assert context["confirm_action"] == recommended
        assert all(context["recommendation_reason"][language] for language in ("en", "zh"))
    else:
        assert context.get("forward_action")
        action = options[context["forward_action"]]
        assert action["kind"] == "prefill" or action["action"] == "revise_study"
        assert action["draft_en"] and action["draft_zh"]


def test_all_registered_and_legacy_codes_have_an_action(monkeypatch):
    monkeypatch.setattr(owner, "proposed_adjustment_set", lambda _: ["example_adjustment"])
    monkeypatch.setattr(owner, "endpoint_decision_options", lambda _: [
        {"concept": "example_endpoint", "label_en": "Example endpoint", "label_zh": "示例结局"},
    ])
    monkeypatch.setattr(owner, "_timing_coordinates", lambda _: {
        "exposure_materialized": "example_exposure", "outcome": "death",
    })
    monkeypatch.setattr(owner, "_fixed_24h_landmark_candidate", lambda *_: True)
    monkeypatch.setattr(owner, "_selected_design", lambda _: {})
    monkeypatch.setattr(owner, "_primary_exposure_kind", lambda _: "grouped")
    js = Path(__file__).resolve().parents[3] / "src/easyicu/webserver/static/js/screens-guided-pi-confirmation.js"
    legacy = js.read_text().split("function localizedAuthorizationDecisionCopy", 1)[1].split("function planChangeDraft", 1)[0]
    codes = set(owner._AUTHORIZATION_DECISION_SPECS) | set(re.findall(r"code === '([A-Z_]+)'", legacy))
    for code in sorted(codes):
        context = owner.plan_decision_context({}, code, {})
        assert context.get("options"), code
        _assert_action(context)

    covariate = owner.build_covariate_operationalization_decision_card(
        missing_covariates=["example_variable"], declared_covariates=["example_variable"],
        candidate_columns={"example_variable": ["example_input"]},
        default_columns={"example_variable": "example_input"},
    )
    _assert_action(covariate)

    population = population_missing_policy_question(
        {"plan_sha256": "a" * 64, "criteria": [{"criterion": {
            "id": "c1", "kind": "condition_present", "role": "include",
            "concepts_all_of": ["example_condition"], "quote": "example condition",
            "source": "question", "window": {"start_hours": 0, "end_hours": 1},
        }}]}, study={},
    )
    _assert_action(population["decision_context"])

    study = {"question": "Does example exposure predict mortality?", "unconfirmed_outcome": "Mortality status",
             "data_source": {"database": "miiv"}}
    mortality = owner.primary_outcome_confirmation(study)
    assert mortality.recommended_concept in {row.concept for row in mortality.scope_options}
    assert mortality.forward_action == owner.CONFIRM_RECOMMENDED_OUTCOME
    assert all(mortality.recommendation_reason.values())

    landmark = survival_plan_decision.SurvivalLandmarkDecision(
        scientific_configuration_sha256="a" * 64, card_sha256="b" * 64,
        exposure="example_exposure", endpoint="example_endpoint", landmark_hours=24, horizon_days=28,
        followup_column="example_followup", covariates=("example_baseline",),
    )
    monkeypatch.setattr(survival_plan_decision, "propose_survival_landmark", lambda _: landmark)
    _assert_action(owner.plan_decision_context({}, survival_plan_decision.DECISION_CODE, {}))

    gap = owner.capability_gap_stop_decision(
        study, code="research_pipeline_progressive_compile_failed",
        typed_failure={"reason_code": "progressive_capability_gap_confirmation_required",
                       "question_required": True, "cause_code": "estimand_unsupported"},
    )
    _assert_action(gap)
    metadata = {"recommended_option_id", "recommendation_reason", "confirm_action"}
    legacy = {key: value for key, value in gap.items() if key not in metadata | {"card_sha256"}}
    legacy["card_sha256"] = owner._capability_gap_card_digest(legacy)
    restored = owner.pending_capability_gap_decision(study, {"source_run_manifest.json": {
        "status": "plan_decision_pending", "plan_decision": legacy,
    }})
    _assert_action(restored.model_dump(mode="json"))


def test_two_named_exposures_recommend_primary_with_conditional_sensitivity(monkeypatch):
    monkeypatch.setattr(owner, "_roster_source_concepts", lambda _: frozenset({"example_first"}), raising=False)
    study = {"question": "Assess example_first and example_second for example_outcome."}
    archive = {"question_requirements.json": {"judged": [{
        "disposition": "not_covered",
        "exposure_choice": {
            "primary_exposure": "example_first",
            "additional_exposures": ["example_second"],
        },
    }]}}
    card = owner.pending_roster_arrangement_question(study, archive)["decision_context"]
    _assert_action(card)
    assert card["confirm_action"] == "primary_and_secondary"
    assert "sensitivity" in card["recommendation_reason"]["en"].lower()
    assert "verified" in card["recommendation_reason"]["en"]
    compiled = owner.compile_plan_decision(
        decision_code=owner.ROSTER_ARRANGEMENT_DECISION, option_id=card["confirm_action"],
        study=study, agent_plan={}, decision_card=card, card_sha256=card["card_sha256"],
    )
    assert compiled.patch["confirmations"]["plan_roster_arrangement_primary_and_secondary"]
