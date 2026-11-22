"""The registered method adjudicator resolves aliases for each adjustment member."""

import pytest

from easyicu.research_agent.authority.evidence_store import EvidenceEnforcementError, EvidenceStore
from easyicu.research_agent.authority.plan_lifecycle import ApprovedExecutablePlan, persist_approved_executable_plan
from easyicu.research_agent.canonical_json import canonical_sha256
from easyicu.research_agent.reporting.manuscript_audit_repair import adjudicate_registered_sentences
from easyicu.research_agent.reporting.manuscript_finding_classes import (
    METHOD_RECORD_CONTRADICTION,
    METHOD_SENTENCE_REWRITTEN,
    classify_finding_code,
)
from easyicu.research_agent.schema import AnalysisPlan, ResearchContext

READER_ROSTER = "patient age, patient sex, and patient admission type"


@pytest.fixture
def adjudicate(tmp_path):
    evidence = EvidenceStore(tmp_path, enforcement_mode="strict")
    plan = AnalysisPlan(
        research_question="How does the synthetic signal vary across records?",
        revision=2, analysis_type="association_study", steps=[],
        display_labels={"age": "Age", "sex": "Sex", "adm": "Admission Type"},
        adjustment_proposal={
            "source_step_id": "probe", "source_requirement_id": "adjusted",
            "covariates": ["age", "sex", "adm"],
        },
    )
    context = ResearchContext(
        research_question=plan.research_question,
        cohort={"cohort_name": "Synthetic observations", "database": "synthetic", "n_stays": 100},
        variables=[
            {"name": name, "dtype": "float", "description": description}
            for name, description in {
                "age": "patient age", "sex": "patient sex", "adm": "patient admission type",
                "sensor": "sensor offset", "axis": "classification band",
            }.items()
        ],
    )
    working = plan.model_copy(update={
        "display_labels": {"age": "Entry Age", "sex": "Recorded Sex", "adm": "Classification Band"},
    })
    for name, source, producer, mode in (
        ("analysis_plan_revision_2", working, "planner", "llm"),
        ("research_context", context, "pipeline", "system"),
    ):
        evidence.register_json(
            kind="log", description="Synthetic authority", payload=source.model_dump(mode="json"),
            filename=f"{name}.json", evidence_id=name, producer=producer, generation_mode=mode,
        )
    payload = plan.model_dump(mode="json")
    approval = {
        "schema_version": "easyicu.approved_executable_plan/1",
        "plan_payload": payload, "plan_sha256": canonical_sha256(payload),
        "normalized_plan_authority_sha256": "a" * 64, "plan_review_authority_sha256": "b" * 64,
        "decision_set_sha256": "c" * 64,
    }
    persist_approved_executable_plan(
        run_dir=tmp_path, evidence=evidence,
        approved=ApprovedExecutablePlan(**approval, authority_sha256=canonical_sha256(approval)),
    )

    def audit(roster, *, audit_only=True):
        citation = " {evidence:statistic_step_summary_probe}" if audit_only else ""
        text = f"## Methods\n\nThe adjustment set was {roster}{citation}.\n"
        return adjudicate_registered_sentences(
            text, evidence=evidence, per_step_records=[], run_dir=tmp_path, audit_only=audit_only,
        )

    return audit


@pytest.mark.parametrize("roster", [
    READER_ROSTER,
    "adm, Recorded Sex, and patient age",
    "Admission Type, patient sex, and Entry Age",
], ids=["reader", "mixed-id", "mixed-approved"])
def test_equivalent_covariate_names_are_adjudicated_and_rewritten(adjudicate, roster):
    _, feedback = adjudicate(roster)
    assert feedback == ()
    rewritten, feedback = adjudicate(roster, audit_only=False)
    assert "The registered primary model adjusted for Age, Sex, Admission Type " in rewritten
    assert [item.code for item in feedback] == [METHOD_SENTENCE_REWRITTEN]


@pytest.mark.parametrize("roster", [
    "patient age, patient sex, and sensor offset",
    "patient age and patient sex",
    f"{READER_ROSTER}, and sensor offset",
    "patient age, patient sex, and patient admission type group",
    "patient age, patient sex, and classification band",
], ids=["wrong", "missing", "extra", "unregistered", "ambiguous"])
def test_non_equivalent_covariate_names_stop_for_integrity(adjudicate, roster):
    adjudicate(READER_ROSTER)
    with pytest.raises(EvidenceEnforcementError) as stop:
        adjudicate(roster)
    assert stop.value.detail["reason_codes"] == [METHOD_RECORD_CONTRADICTION]
    assert classify_finding_code(METHOD_RECORD_CONTRADICTION) == "integrity"
