"""A trial question on a selected package can move forward before compilation."""

from types import SimpleNamespace

import pytest

from easyicu.webserver import target_trial_card
from easyicu.webserver import target_trial_proposal as owner


@pytest.fixture
def study(tmp_path, monkeypatch):
    classes = {"sample_therapy": "sample_agent", "other_therapy": "other_agent"}
    entries = [
        SimpleNamespace(database="miiv", concept=concept, agents=(agent,),
                        absent_in_capture="absent_row_is_no_event")
        for concept, agent in (("sample_event", "sample_agent"), ("other_event", "other_agent"))
    ]
    registry = SimpleNamespace(treatment_classes=classes, entries=entries,
                               class_agents=lambda name: frozenset({classes[name]}))
    monkeypatch.setattr(owner, "packaged_treatment_capture_registry",
                        lambda: SimpleNamespace(registry=registry))
    monkeypatch.setattr(owner, "supported_treatment_classes", lambda: [
        {"id": "sample_therapy", "label_en": "sample therapy", "label_zh": "示例治疗"},
        {"id": "other_therapy", "label_en": "other therapy", "label_zh": "其他治疗"},
    ])
    monkeypatch.setattr("easyicu.webserver.catalog._registered_source_concepts", lambda _: frozenset({
        "sample_event", "baseline_example", "mort_28d", "followup_days_28d",
    }))
    monkeypatch.setattr("easyicu.research_agent.planning.confounder_menu.load_confounder_dictionary",
                        lambda: {"baseline_example": SimpleNamespace(category="demographics", target="id_tbl")})
    return {
        "id": "synthetic", "revision": 3,
        "data_source": {"database": "miiv", "path": str(tmp_path / "export")},
        "analysis_design": {"analysis_family": "causal_inference"},
    }


@pytest.mark.parametrize("question", [
    "采用目标试验模拟比较早期抗生素策略与延迟给药对28天死亡率的影响。",
    "Use target trial emulation to compare early antibiotics with delayed initiation for 28-day mortality.",
], ids=["zh", "en"])
def test_unresolved_treatment_offers_package_choices_and_defaults(study, question):
    study["question"] = question
    card = target_trial_card.target_trial_card(study, None)
    proposal = card["proposal"]
    assert proposal["continue_in_conversation"] is True, "An unresolved treatment still has a forward action"
    assert proposal["treatment_choices"] == [{
        "id": "sample_therapy", "label_en": "sample therapy", "label_zh": "示例治疗",
        "concepts": ["sample_event"], "basis": "prepared_export",
    }]
    items = {item["key"]: item for item in proposal["elements"]}
    assert items["time_zero"]["basis"] == items["grace_period"]["basis"] == "trial_timing"
    assert items["outcome"]["typed_value"]["horizon_days"] == 28
    assert items["adjustment"]["basis"] == "prepared_export"
    assert items["adjustment"]["typed_value"] == ["baseline_example"]
    assert {"treatment", "strategies", "unread_words"} <= set(proposal["missing"])
    assert proposal["digest"] is None
    assert card["approval"] is None


def test_registered_chinese_class_is_read_inside_a_sentence(study):
    study["question"] = "通过目标试验模拟比较早期示例治疗策略对死亡率的影响。"
    proposal = target_trial_card.target_trial_card(study, None)["proposal"]
    items = {item["key"]: item for item in proposal["elements"]}
    assert items.get("treatment", {}).get("typed_value") == "sample_therapy"
    assert items["treatment_capture"]["typed_value"] == ("sample_event",)
    assert items["outcome"]["basis"] == "prepared_export"
    assert proposal["continue_in_conversation"] is True


def test_checked_intake_exposure_resolves_registered_capture(study):
    study.update(
        question="Utiliser une émulation d’essai. 比较早期给药甲方案对28天死亡率的影响，采用目标试验模拟。",
        primary_exposure="给药甲方案",
        primary_exposure_concept="sample_event",
    )
    proposal = target_trial_card.target_trial_card(study, None)["proposal"]
    items = {item["key"]: item for item in proposal["elements"]}
    assert items.get("treatment", {}).get("typed_value") == "sample_therapy"
    assert items["treatment"]["value"] == study["primary_exposure"]
    assert proposal["digest"] is None


def test_stored_intake_reading_offers_a_draft_without_a_raw_method_match(study):
    method = "Émulation d’un essai cible"
    study.update(
        question=f"{method} pour un traitement précoce.",
        causal_trial_reading={
            "source": "question_causal_method",
            "elements": [{"element": "causal_method", "evidence": method}],
        },
    )
    assert owner.causal_trial_reading(study["question"]) is None
    card = target_trial_card.target_trial_card(study, None)
    assert card is not None, "A stored question reading must support the draft without a raw method match"
    proposal = card["proposal"]
    assert proposal["continue_in_conversation"] is True
    assert proposal["digest"] is None
    assert "unread_words" in proposal["missing"]
    study["question"] = "Un autre sujet."
    assert target_trial_card.target_trial_card(study, None) is None


def test_unverified_package_still_offers_a_conversation_action(study, monkeypatch):
    study["question"] = "采用目标试验模拟研究某种治疗。"
    monkeypatch.setattr("easyicu.webserver.catalog._registered_source_concepts", lambda _: None)
    proposal = target_trial_card.target_trial_card(study, None)["proposal"]
    assert proposal["continue_in_conversation"] is True, "An unverifiable package needs a recovery action"
    assert proposal["treatment_choices"] == []
    assert proposal["digest"] is None
