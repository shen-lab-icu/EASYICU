"""Typed adjustments from a stopped run, using schema-only synthetic data."""

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from easyicu.webserver import agent_pipeline_runs, study_contexts
from easyicu.webserver.pi_copilot import plan_decisions, service, tools, workflow
from easyicu.webserver.pi_copilot.contracts import (
    AuthorityBinding,
    PiCopilotError,
    PiSessionRecord,
    ToolExecutionContext,
)
from easyicu.webserver.scientific_runtime_projection import (
    WebScientificRuntimeProjectionError,
    resolve_operational_covariates,
)

REMOVE = "remove_unoperationalizable_covariates"
REVISE = "regenerate_plan_revise_covariates"
OMISSIONS = "covariate_operationalization_omissions"
REASON = "web_covariate_operationalization_required"
ROSTER = ["syn_retained", "syn_missing", "syn_panel"]


@pytest.fixture
def stopped_run(tmp_path, monkeypatch):
    monkeypatch.setenv("EASYICU_HOME", str(tmp_path))
    source = tmp_path / "schema.parquet"
    pq.write_table(pa.table({name: pa.array([], type=pa.int64()) for name in (
        "syn_exposure", "syn_outcome", "syn_retained", "syn_panel_first",
    )}), source)
    study = study_contexts.upsert_context({
        "id": "synthetic-covariate-decision",
        "question": "Compare syn_outcome by syn_exposure, adjusting for syn_missing.",
        "primary_exposure": "syn_exposure",
        "outcome": "syn_outcome",
        "covariates": ROSTER,
        "covariate_selection": "exact",
        "covariate_authority": "researcher_stated",
        "covariate_operationalizations": {"syn_missing": "syn_invalid_binding"},
        "execution_concepts": {
            "primary_exposure": "syn_exposure",
            "outcome": "syn_outcome",
            "covariates": ROSTER,
        },
        "stated_adjustments": [{
            "variable": "syn_missing", "words": "adjusting for syn_missing",
            "concept": None, "source_status": "unresolved",
        }],
    }, lifecycle_write=False, _server_question_wording_write=True)
    with pytest.raises(WebScientificRuntimeProjectionError) as stopped:
        resolve_operational_covariates(
            source, declared_covariates=ROSTER,
            operationalizations=study["covariate_operationalizations"],
            concept_dictionary={}, concept_aliases={},
        )
    assert stopped.value.code == REASON
    wrapper = tmp_path / "run_synthetic_covariates"
    wrapper.mkdir()
    agent_pipeline_runs._record_pipeline_failure(
        wrapper_dir=wrapper, study=study, provider={}, exc=stopped.value,
        code=REASON, execution_retry_id=None,
    )
    review = service.agent_runs.read_run_review(str(wrapper))
    return study, wrapper, review


def test_stopped_workflow_offers_exact_omission_and_typed_revision(stopped_run):
    study, _wrapper, review = stopped_run
    snapshot = workflow.build_research_workflow_snapshot(
        study=study, active_export_present=False, active_job=None, latest_run=None,
    ).model_copy(update={"next_action_code": "plan_scientific_changes_required",
                         "plan_review_summary": None})
    enriched = workflow._enrich_plan_review(snapshot, study=study, review=review)
    assert enriched.plan_review_summary is not None
    item, = enriched.plan_review_summary["authorization_questions"]
    options = {option["option_id"]: option for option in item["decision_context"]["options"]}
    assert options[REMOVE]["kind"] == "decision"
    assert options[REMOVE]["omitted_covariates"] == ["syn_missing", "syn_panel"]
    assert options[REVISE]["kind"] == "decision"
    assert not enriched.plan_execution_ready
    assert study_contexts.get_context(study["id"])["covariates"] == ROSTER

    # The prior card format omitted the failed binding. Its source digest
    # still binds that failure to the active roster on an unchanged study.
    legacy = review["artifact_payloads"]
    gate = legacy["quality_gate.json"]["gate"]
    gate["detail"]["decision_card"].pop("previous_operationalizations")
    reloaded = plan_decisions.pending_covariate_operationalization_card(study, legacy)
    legacy_options = reloaded["decision_context"]["options"]
    removal = next(option for option in legacy_options if option["option_id"] == REMOVE)
    assert removal["omitted_covariates"] == ["syn_missing", "syn_panel"]


@pytest.mark.parametrize("role", ["primary_exposure", "outcome"])
def test_primary_variable_stop_only_offers_typed_revision(stopped_run, role):
    study, _wrapper, _review = stopped_run
    name = study[role]
    item = plan_decisions.pending_covariate_operationalization_card(study, {
        "quality_gate.json": {"gate": {"status": "blocked",
            "reason": "plan_scientific_changes_required",
            "detail": {
                "reason_code": REASON,
                "missing_operationalizations": [name, "syn_panel"],
            },
        }},
    })
    assert item is not None
    card = item["decision_context"]
    assert [(option["option_id"], option["kind"]) for option in card["options"]] == [
        (REVISE, "decision")
    ]
    revision = plan_decisions.compile_plan_decision(
        decision_code=item["code"], option_id=REVISE, study=study, agent_plan={},
        decision_card=card, card_sha256=card["card_sha256"],
    )
    assert revision.next_action == "revise_study"
    assert revision.patch == {}
    with pytest.raises(plan_decisions.PlanDecisionError) as refused:
        plan_decisions.compile_plan_decision(
            decision_code=item["code"], option_id=REMOVE, study=study, agent_plan={},
            decision_card=card, card_sha256=card["card_sha256"],
        )
    assert refused.value.code == "plan_decision_option_unknown"


def test_click_updates_exact_authority_and_invalidates_old_digest(stopped_run, monkeypatch):
    study, wrapper, review = stopped_run
    owner = service.PiCopilotService.__new__(service.PiCopilotService)
    record = PiSessionRecord(
        session_id="synthetic-session", project_id=study["id"],
        binding=AuthorityBinding(
            study_context_id=study["id"], study_revision=study["revision"],
            run_id=wrapper.name,
        ),
    )
    old_digest = study_contexts.scientific_configuration_sha256(study)
    row = {"project_dir": str(wrapper), "run_id": wrapper.name,
           "scientific_configuration_sha256": old_digest}
    monkeypatch.setattr(service, "list_bound_run_history", lambda **kw: [row])
    monkeypatch.setattr(owner, "_scoped_record", lambda *a, **kw: record)
    monkeypatch.setattr(owner, "_stale_details", lambda *a: {})
    monkeypatch.setattr(owner, "_save_record", lambda *a: None)
    monkeypatch.setattr(owner, "_binding_for_context", lambda updated, *, run_id:
        record.binding.model_copy(update={"study_revision": updated["revision"]}))
    card = plan_decisions.pending_covariate_operationalization_card(
        study, review["artifact_payloads"],
    )["decision_context"]

    def click(option_id, digest):
        return owner.confirm_plan_decision(
            record.session_id, project_id=record.project_id,
            decision_code=card["decision_code"], option_id=option_id,
            expected_revision=study["revision"], run_id=wrapper.name, card_sha256=digest,
        )

    for digest in (None, "a" * 64):
        with pytest.raises(PiCopilotError) as rejected:
            click(REMOVE, digest)
        assert rejected.value.code == "plan_decision_card_mismatch"

    draft = click(REVISE, card["card_sha256"])
    assert draft["next_action"] == "revise_study"
    assert draft["revision_draft"]["en"]
    assert study_contexts.get_context(study["id"]) == study
    with pytest.raises(study_contexts.StudyContextError):
        study_contexts.upsert_context({
            "id": study["id"], OMISSIONS: {"syn_missing": "absent"},
        })
    context = ToolExecutionContext(
        session=record, user_message="Continue.", allowed_actions=("configure",),
        confirm_plan_decision=lambda **choice: click(choice["option_id"], choice["card_sha256"]),
    )
    provider_choice = tools.execute_tool("easyicu_confirm_plan_decision", {
        "decision_code": card["decision_code"], "option_id": REMOVE,
        "card_sha256": card["card_sha256"],
    }, context)
    assert provider_choice["code"] == "plan_decision_card_click_required"
    assert study_contexts.get_context(study["id"]) == study

    assert click(REMOVE, card["card_sha256"])["next_action"] == "replan"
    updated = study_contexts.get_context(study["id"])
    assert updated["covariates"] == updated["execution_concepts"]["covariates"] == ["syn_retained"]
    assert updated["covariate_selection"] == "exact"
    assert updated["covariate_authority"] == "researcher_stated"
    assert updated["question"] == study["question"]
    assert updated["stated_adjustments"] == study["stated_adjustments"]
    assert updated["covariate_operationalizations"] == {}
    assert updated[OMISSIONS] == {"syn_missing": "absent", "syn_panel": "repeated_summary_unreviewed"}
    new_digest = study_contexts.scientific_configuration_sha256(updated)
    assert old_digest != new_digest
    assert new_digest != study_contexts.scientific_configuration_sha256({**updated, OMISSIONS: {}})
    assert plan_decisions.pending_covariate_operationalization_card(
        updated, review["artifact_payloads"],
    ) is None
    with pytest.raises(PiCopilotError) as stale:
        click(REMOVE, card["card_sha256"])
    assert stale.value.code == "plan_decision_source_superseded"
