"""The signed grace-period estimator only replaces a named method on confirmation."""

from types import SimpleNamespace

import pytest

from easyicu.webserver import study_contexts, target_trial_card, target_trial_setup
from easyicu.webserver import target_trial_proposal as proposal_owner


@pytest.fixture
def trial(monkeypatch, tmp_path):
    registry = SimpleNamespace(
        treatment_classes=("example_class",),
        class_agents=lambda _: frozenset({"example_agent"}),
        entries=[SimpleNamespace(
            database="miiv", concept="example_event", agents=("example_agent",),
            absent_in_capture="absent_row_is_no_event",
        )],
    )
    monkeypatch.setattr(proposal_owner, "packaged_treatment_capture_registry", lambda: SimpleNamespace(registry=registry))
    monkeypatch.setattr(proposal_owner, "supported_treatment_classes", lambda: [
        {"id": "example_class", "label_en": "example therapy", "label_zh": "示例治疗"},
    ])
    monkeypatch.setattr("easyicu.webserver.catalog._registered_source_concepts", lambda _: frozenset({
        "example_event", "example_condition", "example_baseline", "mort_28d", "followup_days_28d",
    }))
    monkeypatch.setattr(
        "easyicu.research_agent.planning.confounder_menu.load_confounder_dictionary",
        lambda: {"example_baseline": SimpleNamespace(category="demographics", target="id_tbl")},
    )
    monkeypatch.setattr(proposal_owner, "_indication_concept", lambda _: "example_condition")
    return {
        "id": "synthetic", "revision": 1,
        "data_source": {"database": "miiv", "path": str(tmp_path / "export")},
        "analysis_design": {"analysis_family": "causal_inference", "cluster_unit": "patient"},
        "question": (
            "In patients with example condition, start example therapy versus deferring it "
            "for 28-day mortality. Use target trial emulation."
        ),
    }


def test_named_iptw_requires_explicit_bound_switch(trial, monkeypatch):
    original = proposal_owner.target_trial_proposal(trial)
    trial["question"] += " Use IPTW."
    draft = target_trial_card.target_trial_card(trial, None)["proposal"]
    choice = draft["method_choice"]
    assert next(row for row in draft["elements"] if row["key"] == "method")["typed_value"] == "iptw"
    assert choice["recommended_option_id"] == choice["confirm_action"] == "clone_censor_weight"
    assert "grace period" in choice["recommendation_reason"]["en"]
    assert any(option["option_id"] == "iptw" for option in choice["options"])
    assert draft["digest"] != original.public(trial["revision"])["digest"]

    monkeypatch.setattr(study_contexts, "get_context", lambda _: trial)
    monkeypatch.setattr(study_contexts, "handoff_context", lambda *args, **kwargs: trial)
    monkeypatch.setattr(target_trial_card, "latest_target_trial_compile", lambda _: None)
    monkeypatch.setattr(target_trial_setup, "_startable", lambda _: ("unused", "miiv"))
    monkeypatch.setattr(target_trial_setup, "_COMPILE_GATE", SimpleNamespace(acquire=lambda **_: True))
    monkeypatch.setattr(target_trial_setup.jobs, "MANAGER", SimpleNamespace(
        submit=lambda *args: SimpleNamespace(id="synthetic"),
    ))
    records = []
    monkeypatch.setattr(target_trial_setup, "_write_job_record", lambda _, record: records.append(record))
    with pytest.raises(target_trial_setup.TargetTrialSetupError):
        target_trial_card.compile_target_trial_proposal(
            trial["id"], expected_revision=trial["revision"],
            proposal_sha256=original.public(trial["revision"])["digest"],
        )
    assert not records
    target_trial_card.compile_target_trial_proposal(
        trial["id"], expected_revision=trial["revision"], proposal_sha256=draft["digest"],
    )
    confirmed = records[0]["proposal_confirmation"]["method_switch"]
    assert confirmed["actor"] == "user"
    assert confirmed["requested_methods"] == ["iptw"]
    assert confirmed["selected_method"] == choice["confirm_action"]
    assert confirmed["basis"] == choice["recommendation_reason"]["en"]


def test_unmatched_secondary_treatment_leaves_verified_primary_plannable(trial):
    trial["question"] += " Also assess example adjunct as an ancillary treatment."
    proposal = proposal_owner.target_trial_proposal(trial)
    assert proposal.statement is not None
    assert "example adjunct" in proposal.limitations[0]["text"]
    trial["question"] = trial["question"].replace("start example therapy", "start example adjunct")
    primary_gap = proposal_owner.target_trial_proposal(trial)
    assert primary_gap.statement is None
    assert {"treatment", "treatment_capture"}.intersection(primary_gap.missing)
