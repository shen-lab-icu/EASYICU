"""Host-owned bootstrap for one execute-phase step attempt.

This owner prepares only control-plane state that must exist before generated
code, deterministic repair, or scientific auditing can run:

* monotonic attempt identity and prior-record selection;
* the initial execution-cohort role and its content digest;
* the budget epoch the attempt spends from (:mod:`.budget_epoch`); and
* crash-safe provider/logical-repair budget restoration.

It deliberately does not choose a scientific method or mutate a plan.  The
returned ``step_record`` and budget objects are the same mutable instances the
execute coordinator continues to own.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import (
    Any,
    Dict,
    List,
    Mapping,
    MutableSequence,
    Optional,
    Sequence,
    TypedDict,
)

from ..authority.evidence_store import sha256_of_file
from ..authority.runtime_artifacts import current_step_records
from ..contracts.primary_cohort import primary_analysis_cohort_producer_uses_universe
from ..planning.cohort_contract import (
    _step_owns_primary_cohort_contract,
    cohort_definition_contract_issue,
)
from ..repairs.semantic_boundary import SemanticRepairRecorder
from ..schema import AnalysisPlan, AnalysisStep, ValidationFinding
from .budget_epoch import (
    EPOCH_REPAIRS_FIELD,
    AttemptIdentity,
    runtime_attempt_identity,
    select_budget_epoch,
)
from .cohort_routing import step_execution_cohort_path
from .development_sample import DEVELOPMENT_PRIMARY_COHORT_CONFIRMATION_ROLE
from .provider_budget_runtime import (
    StepProviderBudgetRuntime,
    prepare_step_provider_budget,
)


RAW_UNIVERSE_EXECUTION_ROLE = "raw_universe_for_primary_analysis_cohort_producer"


@dataclass(frozen=True)
class StepAttemptBootstrap:
    """Prepared identity, route, and durable budgets for one attempt."""

    prior_attempt_records: List[Mapping[str, Any]]
    prior_step_record: Mapping[str, Any] | None
    attempt_sequence: int
    attempt_id: str
    review_checkpoint_id: str
    step_record: Dict[str, Any]
    execution_cohort_path: Path
    budget_runtime: StepProviderBudgetRuntime


class ExplicitRerunTerms(TypedDict):
    """The arguments of :func:`prepare_step_attempt_bootstrap` a resume window sets."""

    allow_terminal_initial_generation_restart: bool
    explicit_rerun: bool
    current_identity: Optional[AttemptIdentity]


def explicit_rerun_terms(
    explicit_rerun: bool, runtime_bundle: Any
) -> ExplicitRerunTerms:
    """How the user's resume window binds one step attempt.

    Only a step the window explicitly reruns may restart a terminal initial
    generation, and only there is the run's runtime identity read: a retry
    under changed code or a rebuilt image earns one fresh budget epoch (see
    :mod:`.budget_epoch`), an implicit resume never does.
    """

    return ExplicitRerunTerms(
        allow_terminal_initial_generation_restart=explicit_rerun,
        explicit_rerun=explicit_rerun,
        current_identity=(
            runtime_attempt_identity(runtime_bundle) if explicit_rerun else None
        ),
    )


def prepare_step_attempt_bootstrap(
    *,
    resume_state: Mapping[str, Any] | None,
    per_step_records: Sequence[Mapping[str, Any]],
    shared_lock: Any,
    step: AnalysisStep,
    plan: AnalysisPlan,
    run_id: str,
    run_dir: Path,
    universe_path: Path,
    cohort_path: Path,
    plan_scientific_signature: Any,
    findings: MutableSequence[ValidationFinding],
    max_provider_calls: int,
    max_llm_repairs: int,
    reserve_concept_audit: bool,
    allow_terminal_initial_generation_restart: bool,
    explicit_rerun: bool = False,
    current_identity: Optional[AttemptIdentity] = None,
) -> StepAttemptBootstrap:
    """Restore one attempt's host control plane without buying new authority.

    The one exception is the user's retry policy: an explicit rerun of a
    failed step whose ``current_identity`` changed since every earlier grant
    opens one fresh budget epoch (see :mod:`.budget_epoch`).
    """

    with shared_lock:
        resume_history = (
            list(
                resume_state.get("step_attempt_history")
                or resume_state.get("per_step_records")
                or []
            )
            if isinstance(resume_state, Mapping)
            else []
        )
        candidate_history = resume_history + list(per_step_records)
        prior_attempt_records = [
            record
            for record in candidate_history
            if isinstance(record, Mapping)
            and str(record.get("step_id") or "") == step.step_id
        ]
        prior_step_record = next(
            (
                record
                for record in current_step_records(prior_attempt_records)
                if str(record.get("step_id") or "") == step.step_id
            ),
            None,
        )

    prior_attempt_sequences = [
        int(record.get("attempt_sequence"))
        for record in prior_attempt_records
        if isinstance(record.get("attempt_sequence"), int)
        and int(record.get("attempt_sequence")) >= 1
    ]
    attempt_sequence = (
        max(
            prior_attempt_sequences,
            default=len(prior_attempt_records),
        )
        + 1
    )
    attempt_id = f"{run_id}:{step.step_id}:{attempt_sequence}"
    review_checkpoint_id = f"{attempt_id}:deterministic_review"
    step_record: Dict[str, Any] = {
        "step_id": step.step_id,
        "intent": step.intent,
        "planned_analysis_role": step.planned_analysis_role,
        "attempt_id": attempt_id,
        "attempt_sequence": attempt_sequence,
        "review_checkpoint_id": review_checkpoint_id,
        "plan_scientific_signature": plan_scientific_signature,
    }

    execution_cohort_path = step_execution_cohort_path(
        step=step,
        plan=plan,
        run_dir=run_dir,
        universe_path=universe_path,
        cohort_path=cohort_path,
    )
    if execution_cohort_path == universe_path:
        step_record.update(
            {
                "execution_cohort_role": RAW_UNIVERSE_EXECUTION_ROLE,
                "execution_cohort_sha256": sha256_of_file(universe_path),
                "authoritative_analysis_cohort_sha256": sha256_of_file(cohort_path),
            }
        )
    elif primary_analysis_cohort_producer_uses_universe(step=step, plan=plan):
        step_record.update(
            {
                "execution_cohort_role": DEVELOPMENT_PRIMARY_COHORT_CONFIRMATION_ROLE,
                "execution_cohort_sha256": sha256_of_file(cohort_path),
                "authoritative_analysis_cohort_sha256": sha256_of_file(cohort_path),
                "paper_authority": False,
            }
        )

    budget_epoch = select_budget_epoch(
        run_dir=run_dir,
        step_id=step.step_id,
        records=prior_attempt_records,
        latest_record=prior_step_record,
        current_identity=current_identity,
        explicit_rerun=explicit_rerun,
        attempt_id=attempt_id,
        reserved_final_category="concept_audit" if reserve_concept_audit else None,
        commit=True,
        checkpoint=resume_state if isinstance(resume_state, Mapping) else None,
    )
    budget_epoch.tag(step_record, current_identity)
    if budget_epoch.opened is not None:
        grant = budget_epoch.opened
        step_record["step_budget_epoch_opened"] = grant.payload()
        with shared_lock:
            findings.append(
                ValidationFinding(
                    validator="step_budget_epoch",
                    severity="warning",
                    message=(
                        f"Step {step.step_id} was retried after "
                        f"{', '.join(grant.changed_components)} changed since its "
                        f"failure; it starts budget epoch {grant.epoch} with a fresh "
                        f"allowance of {max_llm_repairs} LLM repairs and "
                        f"{max_provider_calls} provider calls."
                    ),
                    detail=grant.payload(),
                )
            )

    # The budget is restored from this epoch's records and receipt only; the
    # unfiltered history still selects the step's capsule downstream.
    budget_runtime = prepare_step_provider_budget(
        prior_attempt_records=list(budget_epoch.records),
        prior_step_record=budget_epoch.prior_record,
        run_dir=run_dir,
        step_id=step.step_id,
        step_record=step_record,
        max_provider_calls=max_provider_calls,
        max_llm_repairs=max_llm_repairs,
        reserve_concept_audit=reserve_concept_audit,
        allow_terminal_initial_generation_restart=(
            allow_terminal_initial_generation_restart
        ),
        receipt_path=budget_epoch.receipt_path,
        repair_counter_field=budget_epoch.counter_field,
        epoch_repair_counter_field=EPOCH_REPAIRS_FIELD if budget_epoch.epoch else None,
        repair_count_offset=budget_epoch.repair_count_offset,
        epoch_error=budget_epoch.error,
    )
    budget_runtime.repair_budget.bind_semantic_escalation_recorder(
        SemanticRepairRecorder(
            step_record=step_record,
            findings=findings,
            lock=shared_lock,
            step_id=step.step_id,
            attempt_id=attempt_id,
        )
    )
    budget_runtime.repair_budget.sync_provider()

    return StepAttemptBootstrap(
        prior_attempt_records=prior_attempt_records,
        prior_step_record=prior_step_record,
        attempt_sequence=attempt_sequence,
        attempt_id=attempt_id,
        review_checkpoint_id=review_checkpoint_id,
        step_record=step_record,
        execution_cohort_path=execution_cohort_path,
        budget_runtime=budget_runtime,
    )


def resumed_cohort_translation_budget(resume_state: Mapping[str, Any] | None) -> tuple[str | None, dict[str, Any] | None]:
    """Recover the existing step owner and provider budget without resetting it."""
    if isinstance(resume_state, Mapping):
        budget = resume_state.get("cohort_translation_provider_budget")
        if isinstance(budget, Mapping):
            owner = str(budget.get("budget_owner_step_id") or "").strip()
            if owner:
                return owner, dict(budget)
    return None, None


def snapshot_step_numeric_claims(batch_claims, *, evidence, records, lock, step_id):
    """Freeze prior authoritative claims and exclude the current step's old attempts."""
    import copy
    if batch_claims is None:
        with lock:
            snapshot = copy.deepcopy(records)
        claims = evidence.authoritative_numeric_claims(snapshot)
    else:
        claims = batch_claims
    return [copy.deepcopy(claim) for claim in claims if claim.step_id != step_id]


def record_invalid_provider_receipt(*, step, step_record, error, receipt_path, shared_lock,
                                    findings, per_step_records, append_record, flush_manifest,
                                    emit_progress, run_id, step_order, total_steps):
    """Persist and report a corrupt provider receipt before aborting the step."""
    step_record.update({"status": "contract_failed", "generation_mode": "system",
                        "provider_call_budget_receipt_invalid": True,
                        "provider_call_budget_receipt_error": error})
    finding = ValidationFinding(
        validator="provider_call_budget_receipt", severity="error",
        message=(f"Step {step.step_id} cannot resume because its durable "
                 "provider-call receipt is missing, corrupt, or inconsistent."),
        detail={"step_id": step.step_id, "receipt_path": receipt_path, "reason": error},
    )
    with shared_lock:
        findings.append(finding)
        append_record(per_step_records, step_record)
        flush_manifest()
    emit_progress("step", f"Step {step.step_id} failed closed: provider-call receipt invalid.",
                  status="failed", run_id=run_id, step_id=step.step_id,
                  current_step=step_order.get(step.step_id, 0) + 1, total_steps=total_steps)


def step_contract_preflight(
    *,
    step: AnalysisStep,
    plan: AnalysisPlan,
    analysis_path: Path,
    measurement_findings: Sequence[ValidationFinding],
    measurement_issues: list[str],
) -> tuple[dict[str, Any], Sequence[ValidationFinding], str] | None:
    """Classify contract failures the Coder has no authority to repair."""

    fields: dict[str, Any] = {
        "status": "contract_failed",
        "diagnostic_only": True,
        "generation_mode": "system",
    }
    if (
        _step_owns_primary_cohort_contract(step)
        and not analysis_path.exists()
        and (issue := cohort_definition_contract_issue(plan)) is not None
    ):
        finding = ValidationFinding.model_validate(issue)
        fields["contract_findings"] = [finding.model_dump()]
        # The plan gate already reports the issue at run level.
        return fields, (), finding.message
    if not measurement_issues:
        return None
    fields.update(
        measurement_provenance_preflight=True,
        measurement_provenance_repair_suppressed=True,
        measurement_provenance_terminal_reason="locked_cohort_data_quality_failed",
        measurement_provenance_terminal_issues=measurement_issues,
        contract_findings=[finding.model_dump() for finding in measurement_findings],
        step_summary={},
        llm_repair_used=False,
        code_repair_attempts=0,
        contract_repair_attempts=0,
    )
    message = (
        "Locked-cohort measurement provenance failed before code "
        f"generation for {step.step_id}; retained diagnostics "
        "without attempting a repair."
    )
    return fields, measurement_findings, message


def _step_register_current_step_numeric_claims(
    *,
    step: AnalysisStep,
    step_summary: Dict[str, Any],
    step_summary_record_id: Optional[str],
    standard_executor_terminal_block: bool,
    evidence: Any,
    findings: List[ValidationFinding],
    pipeline: Any,
    prior_numeric_claims: Any,
) -> None:
    """Stage numeric authority before exposing current result aliases."""

    if (
        not step_summary
        or step_summary_record_id is None
        or standard_executor_terminal_block
    ):
        return
    cap = pipeline._max_numeric_claims_per_step
    evidence.register_step_summary_numerics(
        step_id=step.step_id,
        evidence_id=step_summary_record_id,
        summary=step_summary,
        max_leaves=cap if cap > 0 else None,
    )
    _, derived_errors = evidence.register_step_derived_claims(
        step_id=step.step_id,
        evidence_id=step_summary_record_id,
        summary=step_summary,
        source_claims=prior_numeric_claims,
    )
    for err in derived_errors:
        findings.append(
            ValidationFinding(
                validator="derived_claim",
                severity="warning",
                message=(
                    f"derived_claims entry {err['name']!r} for step "
                    f"{step.step_id} was rejected: {err['message']}"
                ),
                detail={
                    "step_id": step.step_id,
                    "claim_name": err["name"],
                    "reason": err["message"],
                },
            )
        )
