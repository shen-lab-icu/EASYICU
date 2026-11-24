"""The registered adjusted result can be unavailable without losing verified work."""

from dataclasses import dataclass
import json
from pathlib import Path
from threading import RLock
from types import SimpleNamespace

import numpy as np
import pandas as pd

from easyicu.research_agent.audits.cross_step import (
    CrossStepCohortLockValidator,
    CrossStepReconciliationTraceValidator,
    CrossStepRegisteredOutputValidator,
    PrimaryModelContractValidator,
    StepSummaryFractionValidator,
)
from easyicu.research_agent.audits.cross_step_source_status import CrossStepSourceStatusValidator
from easyicu.research_agent.audits.step_summary_integrity import StepSummaryIntegrityValidator
from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.contracts.runtime import RunExecutionState, RunTransition
from easyicu.research_agent.execution.phase import record_session_step_outcomes
from easyicu.research_agent.execution.phase_support import _step_failed_dependency_record
from easyicu.research_agent.execution.run_coordination import RunCoordinator
from easyicu.research_agent.execution.runners import adjusted_association_executor
from easyicu.research_agent.execution.runners.adjusted_association_executor import (
    adjusted_association_executor_code,
    run_adjusted_association_from_env,
)
from easyicu.research_agent.gates.contract import _step_deterministic_contract_findings
from easyicu.research_agent.gates.step_result_evidence import primary_effect_from_summary
from easyicu.research_agent.reporting import manuscript_draft_delivery
from easyicu.research_agent.reporting.completion import completion_outcomes
from easyicu.research_agent.reporting.manuscript_post import bind_numeric_values
from easyicu.research_agent.reporting.readiness import execution_gate_status
from easyicu.research_agent.schema import AnalysisPlan, AnalysisStep, ResearchContext


def _model(tmp_path, outcome, *, role="secondary", optional=(), guarded=True, groups=None, scaffold_env=None):
    rng = np.random.default_rng(498)
    n = 200
    frame = pd.DataFrame({
        "predictor": rng.normal(size=n),
        "baseline": rng.normal(size=n),
        "optional_marker": rng.normal(size=n),
    })
    frame["endpoint"] = outcome(frame)
    columns = ["predictor", "baseline", "optional_marker"]
    requirement = {
        "requirement_id": "registered_model",
        "outcome": "endpoint",
        "outcome_type": "binary",
        "method_family": "binary_logistic_regression",
        "exposure_source": "predictor",
        "analysis_role": role,
        "analysis_set": "complete_case",
        "covariates": columns[1:],
        "model_terms": [
            {"name": name, "role": "exposure" if name == "predictor" else "covariate",
             "coding": "continuous", "transform": "identity"}
            for name in columns
        ],
    }
    if optional:
        requirement["optional_covariates"] = list(optional)
    if groups is not None:
        frame["person"] = groups
        requirement["dependence"] = {
            "cluster_unit": "patient", "group_source": "person",
            "group_derivation": "identity", "variance_estimator": "cluster_robust",
        }
    step = AnalysisStep(
        step_id="adjusted", intent="Fit the registered adjusted model.", method="adjusted_association_models",
        expected_outputs=["table:adjusted_association_estimates"], model_requirements=[requirement],
        planned_analysis_role=role,
    )
    declared = step.model_requirements[0]
    if scaffold_env is not None:
        cohort = tmp_path / "synthetic_cohort.parquet"
        frame.to_parquet(cohort)
        scaffold_env.setenv("COHORT_PARQUET", str(cohort))
        scaffold_env.setenv("STEP_OUT_DIR", str(tmp_path))
        exec(compile(adjusted_association_executor_code(step), "<host-scaffold>", "exec"), {})
        summary = json.loads((tmp_path / "step_summary.json").read_text())
    else:
        summary = run_adjusted_association_from_env(
            frame=frame, output_dir=tmp_path, emit_step_summary=False, requirement_id=declared.requirement_id,
            exposure=declared.exposure_source, outcome=declared.outcome, covariates=declared.covariates,
            model_terms=declared.model_terms, estimator_kind="logistic", analysis_set=declared.analysis_set,
            analysis_role=declared.analysis_role, method_family=declared.method_family, dependence=declared.dependence,
            **({"complete_non_estimable": True, "optional_covariates": optional} if guarded else {}),
        )
    record = {
        "step_id": step.step_id, "status": "ok", "step_summary": summary,
        "generation_mode": "deterministic_standard", "result_evidence_sealed": True,
        "deterministic_standard_analysis": "adjusted_association_estimates",
    }
    return step, record


def _contract_findings(tmp_path, plan, step, record, owner):
    cohort = tmp_path / "synthetic_cohort.parquet"
    context = ResearchContext(
        research_question=plan.research_question, variables=[],
        cohort={"cohort_name": "synthetic", "database": "synthetic", "n_stays": 200},
    )
    return _step_deterministic_contract_findings(
        step=step, plan=plan, context=context, step_summary=record["step_summary"],
        completed_step_records=[], resolved_input_bindings={}, effect_output_is_authorized=True,
        deterministic_standard_analysis=owner, out_dir=tmp_path, run_dir=tmp_path,
        universe_path=cohort, cohort_path=cohort, execution_cohort_path=cohort,
        cross_step_cohort_lock_validator=CrossStepCohortLockValidator(),
        cross_step_registered_output_validator=CrossStepRegisteredOutputValidator(),
        cross_step_reconciliation_trace_validator=CrossStepReconciliationTraceValidator(),
        step_summary_integrity_validator=StepSummaryIntegrityValidator(),
        step_summary_fraction_validator=StepSummaryFractionValidator(),
        cross_step_source_status_validator=CrossStepSourceStatusValidator(),
        primary_model_contract_validator=PrimaryModelContractValidator(),
    )


def test_separated_secondary_completes_and_defers_its_consumer(tmp_path, monkeypatch):
    step, record = _model(tmp_path, lambda frame: frame["predictor"].gt(0).astype(int), scaffold_env=monkeypatch)
    assert record["step_summary"]["reason_code"] == "adjusted_model_not_estimable_separation"
    assert record["step_summary"]["estimable"] is False
    assert not (tmp_path / "adjusted_association_estimates.csv").exists()
    child = AnalysisStep(step_id="render", intent="Render the adjusted estimate.", inputs=step.expected_outputs)
    match = _step_failed_dependency_record(
        child, per_step_records=[record], shared_lock=RLock(),
        step_outputs_supplier=lambda: {step.step_id: step.expected_outputs},
    )
    assert match["dependency_status"] == "skipped_adjusted_model_not_estimable"
    skipped = {"step_id": child.step_id, "status": match["dependency_status"],
               "dependency_step_id": step.step_id, "generation_mode": "system"}
    plan = AnalysisPlan(research_question="Synthetic question", steps=[step, child])
    owner = record["deterministic_standard_analysis"]
    assert not [finding for finding in _contract_findings(tmp_path, plan, step, record, owner)
                if finding.severity == "error"]
    assert any(finding.severity == "error" for finding in _contract_findings(tmp_path, plan, step, record, None))
    gate = execution_gate_status(plan=plan, per_step_records=[record, skipped])
    assert gate["execution_complete"]
    assert completion_outcomes({**gate, "analysis_validated": True})["analysis_outcome"]["status"] == "completed"
    assert gate["adjusted_model_non_estimable"][0]["analysis_role"] == "secondary"
    mismatched = {**skipped, "dependency_step_id": "unrelated"}
    assert not execution_gate_status(plan=plan, per_step_records=[record, mismatched])["execution_complete"]

    tail = AnalysisStep(step_id="independent", intent="Summarize other verified observations.")
    state = RunExecutionState(remaining_steps=[child, tail], executed_step_ids=set(), stop_on_failure=True,
                              stop_failure_roles={"secondary"})
    visited = []

    def execute(step):
        visited.append(step.step_id)
        return {**skipped, "planned_analysis_role": "secondary"} if step is child else {"status": "ok"}

    RunCoordinator().run_sequential(
        state=state, execute_step=execute, resolve_transition=lambda *args: RunTransition(kind="continue"),
        apply_revised_plan=lambda *args: (),
    )
    assert visited == [child.step_id, tail.step_id]
    assert not state.failed_step_ids

    session_outcomes = []
    session_log = SimpleNamespace(
        log_failure_reason=lambda *args, **kwargs: session_outcomes.append("failed"),
        complete_session=lambda *args: session_outcomes.append("completed"),
    )
    record_session_step_outcomes(
        session_event_log=session_log, session_key=("synthetic", "study", "session"),
        per_step_records=[record, skipped],
    )
    assert session_outcomes == ["completed"]


def test_sparse_primary_delivers_typed_open_item_without_crude_substitution(tmp_path):
    step, record = _model(tmp_path, lambda frame: np.arange(len(frame)) < 3, role="primary")
    assert record["step_summary"]["reason_code"] == "adjusted_model_not_estimable_insufficient_events"
    plan = AnalysisPlan(research_question="Synthetic question", steps=[step])
    gate = execution_gate_status(plan=plan, per_step_records=[record])
    assert gate["execution_complete"]
    assert gate["adjusted_model_non_estimable"][0]["analysis_role"] == "primary"

    # The crude contrast is available elsewhere in the record. The host
    # disclosure is built from the verified no-estimate receipt alone.
    crude = {"step_id": "descriptive", "status": "ok", "step_summary": {"unadjusted_or": 2.75}}
    evidence = EvidenceStore(tmp_path, enforcement_mode="STRICT")
    summary_source = evidence.register_json(
        kind="statistic", description="Registered adjusted model disposition.",
        payload=record["step_summary"], filename="step_summary.json", evidence_id="registered_adjusted_result",
        produced_by_step=step.step_id, producer="pipeline",
    )
    record["step_summary_evidence_id"] = summary_source.evidence_id
    record["evidence_ids"] = [summary_source.evidence_id]
    scaffold, removed = evidence.enforce_evidence_bound_scaffold("## Results\n\n## Discussion\n")
    assert not removed
    scaffold = manuscript_draft_delivery.project_adjusted_model_disclosures(
        scaffold,
        plan=plan, records=[record, crude], evidence=evidence,
    )
    feedback = manuscript_draft_delivery.adjusted_model_open_feedback(plan, [record, crude])
    assert "registered primary adjusted model could not be estimated" in scaffold
    assert "too few outcome events" in scaffold
    assert "2.75" not in scaffold
    assert [item.code for item in feedback] == ["primary_adjusted_model_not_estimable"]
    bound = evidence.bind_manuscript(scaffold, per_step_records=[record, crude])
    bound, _, untraced = bind_numeric_values(bound, evidence=evidence, per_step_records=[record, crude])
    assert not untraced
    bound_path = tmp_path / "manuscript_scaffold_bound.md"
    bound_path.write_text(bound)
    delivered, binding = manuscript_draft_delivery.maybe_deliver_editorial_draft(
        current=SimpleNamespace(), binding=_BoundDraft(bound, bound_path, feedback),
        prior_feedback=(), last_rejection=(), findings=[], start=0, run_dir=tmp_path,
        evidence=evidence, receipt={},
    )
    assert delivered
    verdict = manuscript_draft_delivery.readiness_editorial_draft_state(
        run_dir=tmp_path, manuscript_text=binding.bound, active_findings=[], execution_complete=True,
        analysis_validated=True, plan_truncated=False, manuscript_generated=True, numeric_verified=True,
        missing_evidence_count=0, manuscript_ready=False, stop_after_analysis=False,
        writer_probe_mode=False, force_diagnostic_only=False, evidence_complete=True,
    )
    outcome = completion_outcomes({**gate, "analysis_validated": True, "numeric_verified": True, **verdict})
    assert outcome["manuscript_outcome"]["status"] == "draft_with_open_items"
    assert "primary_adjusted_model_not_estimable" in outcome["manuscript_outcome"]["reason_codes"]
    assert "2.75" not in (tmp_path / "manuscript_reader.md").read_text()


@dataclass(frozen=True)
class _BoundDraft:
    bound: str
    bound_path: Path
    editorial_feedback: tuple


def test_plan_allowed_reduced_fit_remains_a_separate_result(tmp_path):
    _, record = _model(tmp_path, lambda frame: frame["optional_marker"].gt(0).astype(int),
                       optional=("optional_marker",))
    summary = record["step_summary"]
    assert summary["estimable"] is False
    assert "primary_estimate" not in summary
    repair = summary["non_estimability"]["bounded_repair"]
    assert repair is not None
    assert repair["dropped_covariates"] == ["optional_marker"]
    assert repair["status"] == "estimated"
    assert repair["point"] > 0
    assert primary_effect_from_summary(summary) is None


def test_well_conditioned_keeps_the_registered_estimate(tmp_path):
    def outcome(frame):
        rng = np.random.default_rng(277)
        logits = frame["predictor"] * 0.45 + frame["baseline"] * 0.3
        return rng.random(len(frame)) < 1 / (1 + np.exp(-logits))

    guarded, legacy = tmp_path / "guarded", tmp_path / "legacy"
    _, record = _model(guarded, outcome)
    _, baseline = _model(legacy, outcome, guarded=False)
    assert "primary_estimate" in record["step_summary"]
    assert record["step_summary"]["primary_estimate"] == baseline["step_summary"]["primary_estimate"]
    assert (guarded / "adjusted_association_estimates.csv").read_bytes() == (
        legacy / "adjusted_association_estimates.csv"
    ).read_bytes()


def test_nonconvergence_keeps_a_typed_disposition(tmp_path, monkeypatch):
    from easyicu.research_agent.robustness.estimators import EstimatorResult

    monkeypatch.setattr(
        adjusted_association_executor, "fit_estimator",
        lambda **kwargs: EstimatorResult(None, None, None, None, len(kwargs["y"]), False, "logistic fit did not converge"),
    )
    _, row = _model(tmp_path, lambda frame: np.arange(len(frame)) % 2)
    assert row["step_summary"]["reason_code"] == "adjusted_model_not_estimable_nonconvergence"


def test_quasi_separation_overrides_a_finite_converged_fit(tmp_path, monkeypatch):
    from easyicu.research_agent.robustness.estimators import EstimatorResult, EstimatorTerm

    def outcome(frame):
        always_event = np.arange(len(frame)) % 8 == 0
        frame["optional_marker"] = always_event.astype(int)
        return np.where(always_event, 1, np.arange(len(frame)) % 2)

    def misleading_fit(*, X, y, **kwargs):
        terms = tuple(EstimatorTerm(name, name, 1.25, 0.8, 1.7, 0.2) for name in X)
        return EstimatorResult(
            1.25, 0.8, 1.7, 0.2, len(y), True, terms=terms,
            n_events=int(y.sum()), separation_detected=False,
        )

    monkeypatch.setattr(adjusted_association_executor, "fit_estimator", misleading_fit)
    _, row = _model(tmp_path, outcome)
    assert row["step_summary"]["estimable"] is False
    assert row["step_summary"]["reason_code"] == "adjusted_model_not_estimable_separation"


def test_singular_cluster_covariance_never_exports_an_effect(tmp_path):
    _, row = _model(tmp_path, lambda frame: np.arange(len(frame)) % 2,
                   groups=np.zeros(200, dtype=int))
    assert row["step_summary"]["reason_code"] == "adjusted_model_not_estimable_singular_cluster_covariance"
    assert not (tmp_path / "adjusted_association_estimates.csv").exists()
