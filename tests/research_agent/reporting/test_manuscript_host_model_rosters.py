"""The manuscript host owns the approved primary model's variable roster."""

from types import SimpleNamespace

import pytest

from easyicu.research_agent.agents.roles import CriticAgent
from easyicu.research_agent.authority.evidence_store import (
    EvidenceEnforcementError, EvidenceEnforcementMode, EvidenceStore,
)
from easyicu.research_agent.authority.plan_lifecycle import ApprovedExecutablePlan, persist_approved_executable_plan
from easyicu.research_agent.authority.result_envelope_sidecar import publish_terminal_step_result_envelope_sidecar
from easyicu.research_agent.canonical_json import canonical_sha256
from easyicu.research_agent.contracts.result_envelope import normalize_step_result_shadow
from easyicu.research_agent.literature import CitationRecord, LiteratureBundle, LiteratureScreeningDecision
from easyicu.research_agent.reporting import write_phase
from easyicu.research_agent.reporting.manuscript_audit_repair import adjudicate_registered_sentences
from easyicu.research_agent.reporting.manuscript_finding_classes import (
    METHOD_RECORD_CONTRADICTION, METHOD_SENTENCE_REWRITTEN,
)
from easyicu.research_agent.reporting.manuscript_post import bind_numeric_values
from easyicu.research_agent.schema import AnalysisPlan, ResearchContext


@pytest.fixture
def study(tmp_path):
    def make(*, prediction=False, unresolved=False):
        store = EvidenceStore(tmp_path, enforcement_mode="strict")
        names = ["probe_rhythm", "probe_force"]
        labels = {"probe_rhythm": "Signal rhythm", "probe_force": "Contact force"}
        if unresolved:
            names[1] = "internal_zx"
        step = {"step_id": "fit", "planned_analysis_role": "primary", "intent": "Fit the primary model."}
        if prediction:
            step.update(method="prediction", expected_outputs=["table:model_performance"])
        else:
            step.update(method="adjusted_association_models", expected_outputs=["table:adjusted_association_estimates"],
                        model_requirements=[{
                "requirement_id": "primary_model", "outcome": "Observed event", "outcome_type": "binary",
                "method_family": "statsmodels_logit_mle", "exposure_source": "probe_signal",
                "analysis_role": "primary", "analysis_set": "complete_case", "covariates": names,
                "covariate_rationales": dict.fromkeys(names, "Recorded before exposure."),
                "covariate_temporal_roles": dict.fromkeys(names, "baseline_static"),
            }])
        plan = AnalysisPlan(
            research_question="How does probe monitoring relate to the recorded event?",
            analysis_type="prediction" if prediction else "association_study", revision=2,
            steps=[step], display_labels=labels,
        )
        context = ResearchContext(
            research_question=plan.research_question,
            cohort={"cohort_name": "Synthetic observations", "database": "synthetic", "n_stays": 100},
            variables=[
                {"name": "probe_rhythm", "dtype": "float", "description": "Recorded signal rhythm"},
                {"name": "probe_force", "dtype": "float", "description": "Measured contact force"},
                {"name": "probe_drift", "dtype": "float", "description": "Device drift"},
            ],
        )
        store.register_json(kind="log", description="Synthetic context", payload=context.model_dump(mode="json"),
                            filename="context.json", evidence_id="research_context", producer="pipeline",
                            generation_mode="system")
        payload = plan.model_dump(mode="json")
        approval = {
            "schema_version": "easyicu.approved_executable_plan/1",
            "plan_payload": payload, "plan_sha256": canonical_sha256(payload),
            "normalized_plan_authority_sha256": "a" * 64, "plan_review_authority_sha256": "b" * 64,
            "decision_set_sha256": "c" * 64,
        }
        approved = ApprovedExecutablePlan(**approval, authority_sha256=canonical_sha256(approval))
        persist_approved_executable_plan(run_dir=tmp_path, evidence=store, approved=approved)
        records = []
        if prediction:
            summary = {
                "deterministic_standard_analysis": "static_prediction_model", "predictor_roster": names,
                "output_files": {"table:model_performance": "performance.csv"},
            }
            table = tmp_path / "performance.csv"
            table.write_text("auroc\n0.81\n")
            store.register_file(kind="table", description="Synthetic aggregate performance", source_path=table,
                                evidence_id="performance", produced_by_step="fit",
                                script_evidence_id="synthetic_script", generation_mode="deterministic_standard")
            store.register_json(kind="statistic", description="Synthetic predictor roster", payload=summary,
                                filename="summary.json", evidence_id="fit_summary", produced_by_step="fit",
                                generation_mode="deterministic_standard")
            envelope = normalize_step_result_shadow(step_id="fit", step_summary=summary, output_dir=tmp_path, status="ok")
            sidecar = publish_terminal_step_result_envelope_sidecar(
                snapshot_envelope=envelope, step_id="fit", attempt_id="synthetic_attempt",
                checkpoint_id="synthetic_checkpoint", script_evidence_id="synthetic_script",
                terminal_status="ok", evidence_store=store,
            )
            store.publish_success_aliases(sidecar.evidence_id, aliases=[sidecar.alias])
            records.append({"step_id": "fit", "status": "ok", "step_summary": summary,
                            "evidence_ids": ["fit_summary", "performance", sidecar.evidence_id],
                            "step_summary_evidence_id": "fit_summary", "attempt_id": "synthetic_attempt",
                            "checkpoint_id": "synthetic_checkpoint", "script_evidence_id": "synthetic_script"})
        return store, plan, context, records

    return make


PLAN = "approved_executable_plan_revision_2"
METHODS = ("## Methods\n\n### Study design and cohort\n\n"
           "The analysis used the registered protocol [@probe_methods].\n\n### Variables\n\n")


def _bind(study, scaffold):
    store, plan, context, records = study
    literature = LiteratureBundle(
        research_question=plan.research_question,
        citations=[CitationRecord(key="probe_methods", title="Synthetic methods", authors=["Example, A."],
                                  year="2025", venue="Synthetic Methods", doi="10.1000/synthetic")],
        screening_decisions=[LiteratureScreeningDecision(
            citation_key="probe_methods", source="synthetic_search", disposition="include",
            evidence_role="related_context", rationale="Synthetic context citation.",
        )],
    )
    scaffold = "# Probe measurements\n\n## Introduction\n\nPrior work described monitoring [@probe_methods].\n\n" + scaffold
    if records:
        scaffold += "\n\n## Results\n\n### Model performance\n"
    scaffold += "\n\n## Discussion\n\nPrior work described comparable settings [@probe_methods].\n"
    write_phase._audit_registered_sentences(scaffold, store, records, None)
    return write_phase._bind_and_review_manuscript(
        SimpleNamespace(_evidence_enforcement_mode=EvidenceEnforcementMode.STRICT),
        critic=CriticAgent(), evidence=store, findings=[], literature=literature, per_step_records=records,
        current_evidence_names=tuple(record.evidence_id for record in store.records()),
        scaffold=scaffold, writer_error_message=None, writer_probe_mode=False, writer_probe_failed_steps=(),
        run_dir=store.root, reader_display_labels=plan.display_labels, manuscript_language="en",
        plan=plan, context=context, host_refill_sections=("results",) if records else (),
    )


@pytest.mark.parametrize(("prediction", "wrong", "expected", "owner"), [
    (False, "The adjustment set comprised Signal rhythm and Device drift.",
     "The registered primary model adjusted for Signal rhythm, Contact force", PLAN),
    (True, "The primary predictors included Signal rhythm and Device drift.",
     "The executed primary model used these predictors: Signal rhythm, Contact force", "fit_summary"),
    (True, "The adjustment set comprised Signal rhythm and Contact force.",
     "The executed primary model used these predictors: Signal rhythm, Contact force", "fit_summary"),
], ids=["regression", "prediction", "prediction-role"])
def test_writer_roster_conflict_is_replaced_and_bound(study, prediction, wrong, expected, owner):
    run = study(prediction=prediction)
    with pytest.raises(EvidenceEnforcementError, match=METHOD_RECORD_CONTRADICTION):
        adjudicate_registered_sentences(METHODS + wrong, evidence=run[0], per_step_records=run[3],
                                        run_dir=None, audit_only=True)
    result = _bind(run, METHODS + wrong)
    assert f"{expected} [{owner}](" in result.bound
    assert wrong not in result.bound
    assert not result.integrity_codes
    assert any(item.code == METHOD_SENTENCE_REWRITTEN for item in result.editorial_feedback)


@pytest.mark.parametrize(("prediction", "sentence", "owner"), [
    (False, "The adjustment set was restricted to Measured contact force and Signal rhythm, "
            "as specified by the registered protocol", PLAN),
    (True, "Predictors were Measured contact force and Signal rhythm", "fit_summary"),
], ids=["regression", "prediction"])
def test_agreeing_writer_roster_keeps_registered_aliases_and_order(study, prediction, sentence, owner):
    run = study(prediction=prediction)
    result = _bind(run, METHODS + f"{sentence} {{evidence:{owner}}}.")
    assert f"{sentence} [{owner}](" in result.bound
    assert not result.integrity_codes


@pytest.mark.parametrize(("prediction", "sentence"), [
    (False, "Covariates were not included for device drift, leaving potential residual confounding"),
    (True, "Predictors were summarized from recorded measurements, making the representation window-dependent"),
], ids=["unadjusted", "representation"])
def test_limitations_are_not_read_as_positive_roster_claims(study, prediction, sentence):
    store, _, _, records = study(prediction=prediction)
    text = f"## Limitations\n\n{sentence} {{evidence:research_context}}."
    unchanged, feedback = adjudicate_registered_sentences(
        text, evidence=store, per_step_records=records, run_dir=None, audit_only=True,
    )
    assert unchanged == text and feedback == ()


def test_unresolved_roster_uses_generic_registered_methods_sentence(study):
    run = study(unresolved=True)
    result = _bind(run, METHODS + "Record-specific definitions were available {evidence:research_context}.")
    assert f"The primary model used the registered adjustment set [{PLAN}](" in result.bound
    assert "internal_zx" not in result.bound and "internal zx" not in result.bound


def test_roster_repair_keeps_independent_numeric_claim_for_strict_binding(study):
    store, _, _, records = study(prediction=True)
    scaffold = (METHODS + "Predictors were Signal rhythm and Device drift from the first 37 hours after admission, "
                "with the observed event as the target outcome and 61% missingness {evidence:research_context}.")
    seen = []

    def enforce(candidate):
        seen.append(candidate)
        return candidate, []

    assert write_phase._registered_edits_or_rejections(scaffold, store, records, (), enforce)
    assert "37 hours after admission" in seen[0]
    assert "the observed event as the target outcome and 61% missingness {evidence:research_context}." in seen[0]
    assert "Device drift" not in seen[0]
    bound = store.bind_manuscript(seen[0], per_step_records=records)
    with pytest.raises(EvidenceEnforcementError, match="STRICT mode"):
        bind_numeric_values(bound, evidence=store, per_step_records=records)
