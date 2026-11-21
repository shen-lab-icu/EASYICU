"""A question whose words read no family is planned on the family its approved plan used (0.1.5 E).

The planner's keyword routing can place the same question in another family on
the next run.  The host remembers the family of an approved plan
(``study_family_pin``, outside the scientific digest) and, at the next launch of
the same question with no stated design, records it as the study's design before
the plan is made.  Synthetic studies only.
"""

from __future__ import annotations

from typing import Any

import pytest

from easyicu.webserver import source_identity_authority
from easyicu.webserver import study_contexts as store
from easyicu.webserver.study_family_design import record_unset_family_design
from easyicu.webserver.study_family_pin import (
    STUDY_FAMILY_PIN_FIELD,
    family_pin_record,
    normalize_study_family_pin,
    pinned_family,
    record_approved_plan_family,
)

QUESTION = "Show the cohort."  # its words read no analysis family


@pytest.fixture(autouse=True)
def _no_patient_grouping(monkeypatch):
    monkeypatch.setattr(source_identity_authority, "resolve_study_patient_grouping", lambda **_kw: None)


def _writes(monkeypatch) -> list[dict[str, Any]]:
    writes: list[dict[str, Any]] = []
    monkeypatch.setattr(
        store, "upsert_context",
        lambda raw, **kwargs: writes.append({**raw, **kwargs}) or {**raw, "revision": 6},
    )
    return writes


def _study(tmp_path, **fields):
    return {"id": "study-pin", "revision": 5, "question": QUESTION, "analysis_design": {},
            "data_source": {"path": str(tmp_path / "export"), "database": "miiv"}, **fields}


def test_a_pin_is_a_closed_record_that_clears_when_empty():
    pin = family_pin_record(family="descriptive_epidemiology", question=QUESTION, run_id="run_1")

    assert normalize_study_family_pin(pin) == pin
    assert normalize_study_family_pin(None) is None and normalize_study_family_pin({}) is None
    for bad in ({**pin, "family": "causal_inference"}, {**pin, "source": "user"},
                {**pin, "question_sha256": "x"}, {**pin, "extra": 1}, {**pin, "run_id": ""}):
        with pytest.raises(ValueError):
            normalize_study_family_pin(bad)


def test_only_a_pinned_family_with_a_stated_question_is_recorded():
    assert family_pin_record(family="survival_analysis", question=QUESTION, run_id="r") is None
    assert family_pin_record(family="association_study", question="  ", run_id="r") is None
    assert family_pin_record(family="association_study", question=QUESTION, run_id="") is None


def test_the_pin_is_server_owned():
    pin = family_pin_record(family="association_study", question=QUESTION, run_id="run_1")

    with pytest.raises(store.StudyContextError, match="study_family_pin_server_owned"):
        store.validate_context_update({"id": "s", STUDY_FAMILY_PIN_FIELD: pin}, current_context=None)
    stored = store.validate_context_update(
        {"id": "s", STUDY_FAMILY_PIN_FIELD: pin}, current_context=None,
        _server_study_family_reading_write=True,
    )
    assert stored[STUDY_FAMILY_PIN_FIELD] == pin


def test_the_next_launch_plans_on_the_family_the_approved_plan_used(tmp_path, monkeypatch):
    writes = _writes(monkeypatch)
    pin = family_pin_record(family="descriptive_epidemiology", question=QUESTION, run_id="run_1")
    study = _study(tmp_path, **{STUDY_FAMILY_PIN_FIELD: pin})

    launched = record_unset_family_design(study, question=QUESTION)

    (write,) = writes
    assert write["analysis_design"]["analysis_family"] == "descriptive_epidemiology"
    assert write["expected_revision"] == 5
    assert launched["analysis_design"] == write["analysis_design"]


def test_a_changed_question_a_stated_design_or_no_pin_leaves_the_study_alone(tmp_path, monkeypatch):
    writes = _writes(monkeypatch)
    pin = family_pin_record(family="descriptive_epidemiology", question=QUESTION, run_id="run_1")
    pinned = _study(tmp_path, **{STUDY_FAMILY_PIN_FIELD: pin})

    assert record_unset_family_design(pinned, question="Show the cohort by sex.") is pinned
    stated = {**pinned, "analysis_design": {"analysis_family": "association_study"}}
    assert record_unset_family_design(stated, question=QUESTION) is stated
    unpinned = _study(tmp_path)
    assert record_unset_family_design(unpinned, question=QUESTION) is unpinned
    assert pinned_family(pinned, "Show the cohort by sex.") is None
    assert writes == []


def test_the_pin_stands_over_a_fresh_reading_and_a_disagreeing_reading_is_shown(tmp_path, monkeypatch):
    writes = _writes(monkeypatch)
    question = "Is lactate associated with mortality?"
    pin = family_pin_record(family="descriptive_epidemiology", question=question, run_id="r")
    study = _study(tmp_path, question=question, **{STUDY_FAMILY_PIN_FIELD: pin})

    launched = record_unset_family_design(study, question=question)

    (write,) = writes
    assert write["analysis_design"]["analysis_family"] == "descriptive_epidemiology"
    # The words read an association study: the difference is recorded beside the design.
    conflict = write["study_family_reading"]["conflict"]
    assert conflict["design_family"] == "descriptive_epidemiology"
    assert launched["analysis_design"]["analysis_family"] == "descriptive_epidemiology"


def test_a_family_the_researcher_settled_in_the_conversation_comes_before_the_pin(tmp_path, monkeypatch):
    from easyicu.webserver import study_family_design as owner

    writes = _writes(monkeypatch)
    pin = family_pin_record(family="descriptive_epidemiology", question=QUESTION, run_id="r")
    study = _study(tmp_path, **{STUDY_FAMILY_PIN_FIELD: pin})
    monkeypatch.setattr(
        owner, "checked_family_design",
        lambda *_a, **_k: owner.CheckedFamily(disagreement=False, family="association_study", design=None),
    )

    assert record_unset_family_design(study, question=QUESTION) is study
    assert writes == []


def test_approving_a_plan_pins_its_family_once(monkeypatch):
    writes = _writes(monkeypatch)
    current = {"id": "study-pin", "revision": 7, "question": QUESTION, "analysis_design": {}}
    monkeypatch.setattr(store, "get_context", lambda _id: dict(current))

    assert record_approved_plan_family(current, plan={"analysis_type": "descriptive_epidemiology"}, run_id="run_1")

    (write,) = writes
    assert write["expected_revision"] == 7 and write["_server_study_family_reading_write"]
    assert write[STUDY_FAMILY_PIN_FIELD]["family"] == "descriptive_epidemiology"
    current[STUDY_FAMILY_PIN_FIELD] = write[STUDY_FAMILY_PIN_FIELD]
    assert not record_approved_plan_family(current, plan={"analysis_type": "descriptive_epidemiology"}, run_id="run_1")
    assert len(writes) == 1


@pytest.mark.parametrize("plan", [{"analysis_type": "survival_analysis"}, {"analysis_type": ""}, {}])
def test_a_family_that_is_not_pinned_is_not_recorded(monkeypatch, plan):
    writes = _writes(monkeypatch)
    current = {"id": "study-pin", "revision": 7, "question": QUESTION, "analysis_design": {}}
    monkeypatch.setattr(store, "get_context", lambda _id: dict(current))

    assert not record_approved_plan_family(current, plan=plan, run_id="run_1")
    assert writes == []


def test_a_study_that_states_its_design_is_never_pinned(monkeypatch):
    writes = _writes(monkeypatch)
    current = {"id": "study-pin", "revision": 7, "question": QUESTION,
               "analysis_design": {"analysis_family": "association_study"}}
    monkeypatch.setattr(store, "get_context", lambda _id: dict(current))

    assert not record_approved_plan_family(current, plan={"analysis_type": "descriptive_epidemiology"}, run_id="r")
    assert writes == []


def test_a_pin_that_cannot_be_written_never_stops_the_approval(monkeypatch):
    current = {"id": "study-pin", "revision": 7, "question": QUESTION, "analysis_design": {}}
    monkeypatch.setattr(store, "get_context", lambda _id: dict(current))

    def conflict(*_args, **_kwargs):
        raise store.StudyContextError({"error": "study_context_revision_conflict"})

    monkeypatch.setattr(store, "upsert_context", conflict)

    assert not record_approved_plan_family(current, plan={"analysis_type": "association_study"}, run_id="r")
