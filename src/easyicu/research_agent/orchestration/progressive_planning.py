"""Orchestrate one Progressive Planner call and optional Dev checkpoint replay."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

from ..agents.progressive_planner import (
    ProgressivePlannerAgent,
    ProgressivePlannerRunFacts,
    progressive_planner_failure_facts,
)
from ..authority.evidence_store import sha256_of_file
from ..canonical_json import canonical_sha256
from ..planning.progressive_artifacts import (
    ProgressiveEvidenceRegistrar,
    ProgressivePlannerCheckpointRecorder,
    ProgressiveResumePersistenceReceipt,
    load_progressive_planner_checkpoint_chain,
    persist_progressive_compile_failure_replay,
    persist_progressive_design_canary_receipt,
    persist_progressive_planning_artifacts,
)
from ..planning.progressive_contract import (
    ProgressivePlanCompileError,
    ProgressivePlanOutline,
    ProgressivePlannerCheckpoint,
)
from ..planning.population_compile import (
    POPULATION_APPROVAL_STOPS,
    CompiledCriterion,
    CompiledPopulation,
)
from ..planning.population_shadow import (
    population_cohort_audit,
    superseded_predicates_finding,
    write_population_audit,
)
from ..planning.population_spec import ConditionPresent, EventAbsent, Measurement
from ..planning.approval_stops import PLAN_APPROVAL_STOPS
from ..planning.capability_gap import check_capability_gap
from ..planning.family_spec.request import sealed_trajectory_suite_coordinates
from ..planning.question_requirements import (
    JudgedRequirement,
    QuestionRequirementsError,
    bind_named_question_concepts,
    concept_relatives,
    exposure_arrangement_decisions,
    judge_question_requirements,
    judge_stated_effect_measures,
    named_question_concepts,
    outline_route_unstated,
    question_requirement_coverage,
    question_effect_measures,
    question_requirement_findings,
    question_requirement_host_facts,
    question_requirements_record,
    write_question_requirements,
)
from ..planning.preplan_know_how import PlannerKnowHowBinding
from ..planning.prompt_projection import planner_repair_feedback_scope
from ..planning.requirement_typing import shadow as requirement_shadow
from ..planning.exposure_group_reader_names import exposure_group_label_findings
from ..planning.question_interpretation import (
    QUESTION_SUBSTANCE_FORMS_KEY,
    SUBSTITUTED_REASON,
    QuestionSubstanceFormError,
    question_substance_forms,
    substance_form_substitutions,
)
from ..planning.progressive_compiler import stated_population
from ..planning import literature_design_authority as _literature_design
from ..schema import AnalysisPlan, ResearchContext, ValidationFinding
from .workflow import PlannerDesignCanaryComplete, planning_repair_prompt


@dataclass(frozen=True)
class ProgressivePlannerRunResult:
    """Plan and every provenance fact captured from the same attempt."""

    plan: AnalysisPlan
    generation_mode: str
    prompt_metrics: Mapping[str, Any]
    facts: ProgressivePlannerRunFacts


@dataclass(frozen=True)
class ProgressiveDesignCanaryDraft:
    """Validated design outline before any executable-plan materialization."""

    outline: ProgressivePlanOutline
    checkpoint: ProgressivePlannerCheckpoint
    generation_mode: str
    prompt_metrics: Mapping[str, Any]


def finalize_progressive_design_canary(
    draft: ProgressiveDesignCanaryDraft,
    run_id: str,
    run_dir: Path,
    evidence: ProgressiveEvidenceRegistrar,
    cost_meter: Any,
    provider_hard_stop: Any,
    prompt_pack_version: str,
    emit_progress: Callable[..., None],
) -> PlannerDesignCanaryComplete:
    """Persist and project one non-executable design-canary terminal result."""

    emit_progress(
        "plan",
        "Research-design canary completed at the validated outline boundary.",
        run_id=run_id,
        total_steps=0,
    )
    hard_stop_accounting = None
    accounting_summary = getattr(provider_hard_stop, "accounting_summary", None)
    if callable(accounting_summary):
        hard_stop_accounting = accounting_summary()
    cost_summary = (
        cost_meter.summary(hard_stop_accounting=hard_stop_accounting)
        if cost_meter is not None
        else {}
    )
    receipt, receipt_path, receipt_sha256 = (
        persist_progressive_design_canary_receipt(
            run_dir=run_dir,
            evidence=evidence,
            checkpoint=draft.checkpoint,
            prompt_metrics=draft.prompt_metrics,
            cost_summary=cost_summary,
            prompt_pack_version=prompt_pack_version,
        )
    )
    return PlannerDesignCanaryComplete(
        run_id=run_id,
        run_dir=str(run_dir),
        receipt_path=str(receipt_path),
        receipt_sha256=receipt_sha256,
        candidate_design_count=receipt.candidate_design_count,
        rejected_design_count=len(receipt.rejected_design_ids),
        selected_literature_dimension_count=(
            receipt.selected_literature_dimension_count
        ),
        provider_calls=int(receipt.planner_efficiency.get("calls") or 0),
        reported_tokens=int(
            receipt.planner_efficiency.get("reported_tokens") or 0
        ),
        estimated_cost_usd=(
            float(cost_summary["total_cost_usd"])
            if cost_summary.get("total_cost_usd") is not None
            else None
        ),
    )


def run_pipeline_progressive_planner(
    *,
    planner: ProgressivePlannerAgent,
    context: ResearchContext,
    run_dir: Path,
    evidence: ProgressiveEvidenceRegistrar,
    prompt_pack_version: str,
    resume_checkpoint_path: str | Path | None,
    resume_checkpoint_sha256: str | None,
    stop_after_outline: bool,
    cohort_path: Path,
    llm_signature: str,
    planner_kwargs: Mapping[str, Any],
    preplan_literature: Any,
    required_primary_cohort_selection_mode: str | None,
    know_how_binding: PlannerKnowHowBinding,
    planning_contract_context: str,
    finding_sink: Callable[[ValidationFinding], None],
    metadata_outline_journal_services: Any = None,
    runtime_authority: Any = None,
) -> ProgressivePlannerRunResult | ProgressiveDesignCanaryDraft:
    """Bind pipeline-owned inputs to the narrow Progressive Planner contract."""

    metadata_outline_journal_task = getattr(metadata_outline_journal_services, "metadata_outline_journal_task", None)
    metadata_outline_guard_verifier = getattr(metadata_outline_journal_services, "metadata_outline_guard_verifier", None)
    kwargs = dict(planner_kwargs)
    kwargs |= _literature_design.progressive_literature_design_kwargs(
        preplan_literature
    )
    kwargs["required_primary_cohort_selection_mode"] = (
        required_primary_cohort_selection_mode
    )
    with planner_repair_feedback_scope(planning_repair_prompt()):
        return run_progressive_planner(
            planner=planner,
            context=context,
            run_dir=run_dir,
            evidence=evidence,
            prompt_pack_version=prompt_pack_version,
            resume_checkpoint_path=resume_checkpoint_path,
            resume_checkpoint_sha256=resume_checkpoint_sha256,
            cohort_path=cohort_path,
            llm_signature=llm_signature,
            planner_kwargs=kwargs,
            know_how_binding=know_how_binding,
            planning_contract_context=planning_contract_context,
            finding_sink=finding_sink,
            runtime_authority=runtime_authority,
            stop_after_outline=stop_after_outline,
            metadata_outline_journal_task=metadata_outline_journal_task,
            metadata_outline_guard_verifier=metadata_outline_guard_verifier,
            metadata_outline_literature_sha256=(
                canonical_sha256(preplan_literature.model_dump(mode="json") if preplan_literature is not None else None)
                if metadata_outline_journal_task is not None else None
            ),
        )


def _resume_finding(
    *,
    receipt: ProgressiveResumePersistenceReceipt,
    terminal_artifact_sha256: str,
) -> ValidationFinding:
    return ValidationFinding(
        validator="progressive_planner_resume",
        severity="warning",
        message=(
            "Development-only Progressive Planner prefix was dependency-verified "
            "and recompiled by the current host."
        ),
        detail={
            "reason_code": "progressive_development_checkpoint_resumed",
            "development_only": True,
            "source_terminal_artifact_sha256": terminal_artifact_sha256,
            "source_checkpoint_sha256": receipt.source_checkpoint_sha256,
            "source_sequence": receipt.source_sequence,
            "reused_materialization_count": receipt.reused_materialization_count,
            "new_checkpoint_count": receipt.new_checkpoint_count,
        },
    )


_POPULATION_STOP_CAUSES = {
    "requires_extraction": (
        "that the data bound to the study cannot apply; an extraction of the "
        "study's own population can"
    ),
    "not_applied": "that cannot be applied as stated",
}


def _criterion_row(item: CompiledCriterion) -> dict[str, Any]:
    criterion = item.criterion
    return {
        "id": criterion.id,
        "kind": criterion.kind,
        "role": criterion.role,
        "source": criterion.source,
        **item.provenance_record(),
        "quote": criterion.quote,
        "disposition": item.disposition,
        "reason": item.reason,
    }


def population_approval_findings(
    population: CompiledPopulation,
) -> list[ValidationFinding]:
    """Why the plan cannot be approved: criteria its cohort does not apply.

    They do not stop planning (population spec design 3.3 and 3.5).  The plan
    lists them as unapplied and the researcher reviews it with these typed
    reasons, but approving it would analyse a broader population than the
    study states, so each stop refuses approval (``approval_allowed``), one
    finding per remedy (``POPULATION_APPROVAL_STOPS``).
    """

    findings: list[ValidationFinding] = []
    for disposition, reason in POPULATION_APPROVAL_STOPS.items():
        blocking = [
            item for item in population.blocking
            if item.disposition == disposition
            or (disposition == "requires_extraction" and item.disposition == "pending_materialization")
        ]
        if not blocking:
            continue
        findings.append(
            ValidationFinding(
                validator="population_compile",
                severity="error",
                message=(
                    "This plan cannot be approved: the cohort does not apply "
                    + ("a stated criterion " if len(blocking) == 1 else "stated criteria ")
                    + f"{_POPULATION_STOP_CAUSES[disposition]}, so the plan would "
                    "analyse a different population than the study states. "
                    + " ".join(
                        f"{item.criterion.id} {item.criterion.quote!r}: {item.detail}"
                        for item in blocking
                    )
                ),
                evidence_ids=["analysis_plan"],
                detail={
                    "reason": reason,
                    "human_review_required": True,
                    "approval_allowed": False,
                    "criteria": [_criterion_row(item) for item in blocking],
                    "time_zero_hours": population.time_zero_hours,
                    "population_compile_sha256": population.sha256(),
                    # A host remedy must use the typed parameters, never
                    # reconstruct a restriction from its display quote.
                    "population_compile": population.record(),
                },
            )
        )
    return findings


def population_pending_review_findings(
    population: CompiledPopulation, *, context: Any, plan: Any, run_dir: Path, evidence: Any,
) -> list[ValidationFinding]:
    """Describe a verified pending recipe for review, never for direct execution.

    Any missing, stale, mixed or unbound evidence returns the ordinary blocking
    findings. The caller must still require complete human plan review and a
    separate post-approval actual-input check.
    """
    fallback = population_approval_findings(population)
    try:
        import json
        from ..authority.filesystem import AnchoredDirectory
        from ..authority.runtime_artifacts import verified_run_evidence_path
        from ..canonical_json import canonical_sha256
        from ..planning.population_compile import compile_population
        from ..planning.population_spec import PopulationSpec

        first = [item for item in population.criteria if item.criterion.kind == "first_observed_icu_single_hospital_adult"
                 and item.criterion.role == "include" and item.disposition == "pending_materialization"]
        extra = [item for item in population.criteria if item not in first]
        if (len(first) != 1 or len(extra) > 1 or any(
            item.criterion.kind != "age_years" or item.criterion.role != "include"
            or item.criterion.min_years != 18 or item.criterion.max_years is not None
            or not (item.disposition == "applied_by_plan" or (
                item.disposition == "requires_extraction" and item.reason == "population_concept_not_in_export"))
            for item in extra
        )):
            return fallback
        spec = PopulationSpec.model_validate({"criteria": [item.criterion.model_dump(mode="json") for item in population.criteria]})
        current = compile_population(spec, context, time_zero_hours=population.time_zero_hours)
        if current.sha256() != population.sha256():
            return fallback
        record = evidence.get("first_observed_deferred_recipe")
        path = verified_run_evidence_path(run_dir, record) if record is not None else None
        if path is None:
            return fallback
        with AnchoredDirectory.open(path.parent) as directory:
            raw = directory.read_bytes(path.name, max_bytes=4 * 1024 * 1024, expected_sha256=record.sha256)
            directory.assert_still_selected()
        recipe = json.loads(raw)
        if (recipe.get("criterion") != first[0].criterion.model_dump(mode="json")
                or (len(population.criteria) > 1 and recipe.get("population_spec") != spec.model_dump(mode="json"))
                or recipe.get("schema_version") != "easyicu.first-observed-pending-materialization/1"
                or recipe.get("status") != "pending_materialization"
                or recipe.get("analysis_authorized") is not False
                or recipe.get("actual_cohort_exists") is not False
                or recipe.get("decoded_scope_enforced") is not True
                or recipe.get("same_skeleton_compilation_verified") is not True
                or recipe.get("plan_sha256") != canonical_sha256(plan.model_dump(mode="json"))
                or recipe.get("context_sha256") != canonical_sha256(context.model_dump(mode="json"))
                or recipe.get("population_status", {}).get("compilation_sha256") != population.sha256()):
            return fallback
    except Exception:
        return fallback
    return [ValidationFinding(
        validator="population_compile", severity="info",
        message=("The verified first-observed adult population, including any explicit age 18 or older criterion, "
                 "is pending materialization after complete plan review; no analysis input exists yet."),
        evidence_ids=["first_observed_deferred_recipe"],
        detail={"reason": "population_pending_materialization_review", "analysis_authorized": False,
                "population_compile": population.record(), "population_compile_sha256": population.sha256()},
    )]


def population_criterion_decision_finding(
    population: CompiledPopulation, context: Any,
) -> ValidationFinding | None:
    """Ask for unmade decisions on dynamic cohort conditions in a new plan.

    A threshold by itself neither chooses an input unit nor says what happens
    when the input cannot be evaluated. Only new candidate planning calls this
    owner; existing sealed review records and approvals are never rewritten.
    """
    unresolved = []
    variables = tuple(getattr(context, "variables", ()) or ())
    for item in population.criteria:
        criterion = item.criterion
        if not isinstance(criterion, (Measurement, ConditionPresent, EventAbsent)):
            continue
        missing = []
        if criterion.missing_policy is None:
            missing.append("missing_value_policy")
        if isinstance(criterion, Measurement) and criterion.unit is None:
            matching = [
                v for v in variables
                if getattr(v, "name", None) == criterion.concept
                or getattr(v, "source_concept", None) == criterion.concept
            ]
            # Only a positively identified dimensionless input can omit the
            # threshold unit. An absent unit is unknown, not dimensionless.
            if not matching or any(str(getattr(v, "unit", "") or "").strip() != "1"
                                   for v in matching):
                missing.append("threshold_unit")
        if missing:
            unresolved.append({"id": criterion.id, "quote": criterion.quote, "decisions": missing})
    if not unresolved:
        return None
    return ValidationFinding(
        validator="population_decision_review", severity="error",
        message=(
            "This plan cannot be approved until it explicitly states "
            "the missing-value handling and any required measurement unit for "
            "its dynamic population criteria: "
            + "; ".join(f"{row['id']} {row['quote']!r} ({', '.join(row['decisions'])})"
                        for row in unresolved)
        ),
        evidence_ids=["analysis_plan"],
        detail={"reason": "population_criterion_decision_unconfirmed",
                "human_review_required": True, "approval_allowed": False,
                "criteria": unresolved},
    )


def population_proposals_finding(
    population: CompiledPopulation,
) -> ValidationFinding | None:
    """The criteria the study did not state, which the plan proposes.

    A criterion whose source is the Planner's outline or a preset cites no
    words of the researcher's.  It is compiled like the study's own, so this
    record keeps it apart from what the researcher asked for.
    """

    proposed = [
        item
        for item in population.criteria
        if not item.stated_by_study
    ]
    if not proposed:
        return None
    return ValidationFinding(
        validator="population_compile",
        severity="warning",
        message=(
            "The plan proposes population criteria the study does not state: "
            + "; ".join(
                f"{item.criterion.id} {item.criterion.quote!r} "
                f"(from the {item.criterion.source}, {item.disposition})"
                for item in proposed
            )
            + "."
        ),
        evidence_ids=["analysis_plan"],
        detail={
            "reason_code": "population_criteria_proposed_by_system",
            "criteria": [_criterion_row(item) for item in proposed],
        },
    )


def registered_stop(finding: ValidationFinding) -> ValidationFinding:
    """A finding that refuses approval names a stop every plan-review reader knows.

    The readers (the conversation's workflow, the run projection, the agent
    route) spread ``approval_stops.PLAN_APPROVAL_STOPS``; a stop missing from
    it would leave a plan that cannot be approved looking ready, so planning
    stops with a typed reason instead.
    """

    detail = finding.detail or {}
    if (
        detail.get("approval_allowed") is False
        and detail.get("reason") not in PLAN_APPROVAL_STOPS
    ):
        raise ProgressivePlanCompileError(
            "progressive_approval_stop_unregistered",
            f"approval stop {detail.get('reason')!r} is not in "
            "approval_stops.PLAN_APPROVAL_STOPS",
            path="plan_review",
        )
    return finding


def refuse_substance_form_substitution(
    *, context: ResearchContext, plan: AnalysisPlan
) -> None:
    """Stop a plan whose primary exposure reads a named substance in its other form.

    The question named albumin given, and the plan studies the serum level
    (``planning.question_interpretation``): it answers another question, so
    planning stops with a typed reason rather than analyse it.
    """

    try:
        forms = question_substance_forms(context)
    except QuestionSubstanceFormError as exc:
        raise ProgressivePlanCompileError(
            f"progressive_{exc.reason_code}",
            str(exc),
            path=QUESTION_SUBSTANCE_FORMS_KEY,
        ) from exc
    substituted = substance_form_substitutions(
        forms, plan=plan, relatives=concept_relatives(context)
    )
    if substituted:
        raise ProgressivePlanCompileError(
            f"progressive_{SUBSTITUTED_REASON}",
            " ".join(item.message() for item in substituted),
            path=QUESTION_SUBSTANCE_FORMS_KEY,
        )


def _collect_requirement_shadow(
    metrics: dict[str, Any] | None, judged: tuple[JudgedRequirement, ...], *,
    context: ResearchContext, plan: AnalysisPlan, facts: Any,
) -> None:
    if metrics is None or not requirement_shadow.typing_shadow_enabled():
        return
    proposals = getattr(facts, "question_requirement_typings", ())
    if proposals == ():
        return
    try:
        observation = requirement_shadow.observe_requirements(
            judged, plan=plan, context=context, question=context.research_question, proposals=proposals,
        )
    except Exception:
        # This diagnostic is advisory and must not affect the compiled plan or approval.
        observation = requirement_shadow.shadow_failure(proposals)
    metrics[requirement_shadow.SHADOW_METRICS_FIELD] = observation


def question_requirement_outcome(
    *,
    context: ResearchContext,
    plan: AnalysisPlan,
    facts: Any,
    run_dir: Path,
    planning_contract_context: str = "",
    prompt_metrics: dict[str, Any] | None = None,
    runtime_authority: Any = None,
) -> list[ValidationFinding]:
    """Judge the question's requirements on the compiled plan and record them.

    The family route (``facts.family_template``) states its requirements in
    the spec; its templates have no subgroup step, and only the prediction
    template draws a comparing step, so the host decides the other gaps.  The outline route states none: each concept the
    question names, other than a sealed coordinate, is a warning there.  A gap
    the Planner declared is checked against the study as the spec parser
    checked it (``planning.capability_gap``).  The record is a run fact beside
    the plan, not evidence; it carries what the judgment read of the study, so
    the plan a review request offers is judged again from it
    (``question_requirements_on_plan_under_review``).
    """

    family_template = bool(facts.family_template)
    requirements = tuple(facts.question_requirements)
    relatives = concept_relatives(context)
    try:
        stated = named_question_concepts(context)
        decisions = exposure_arrangement_decisions(context)
    except QuestionRequirementsError as exc:
        raise ProgressivePlanCompileError(
            f"progressive_{exc.reason_code}", str(exc), path="question_named_concepts"
        ) from exc
    named = bind_named_question_concepts(
        stated,
        roster=[str(variable.name) for variable in context.variables],
        relatives=relatives,
    )
    # The host reads the effect measure the question names itself; the plan's
    # binary primary is held to it on every route.
    stated_measures = question_effect_measures(context.research_question)
    measures = judge_stated_effect_measures(
        stated_measures, plan=plan, requirements=requirements
    )
    if not requirements and not named and not stated_measures and not measures:
        _collect_requirement_shadow(prompt_metrics, (), context=context, plan=plan, facts=facts)
        return []
    sealed = tuple(
        value
        for value in (context.primary_exposure or "", context.target_outcome or "")
        if value
    )
    # The signed trajectory candidate owner fits the representation of the
    # sealed coordinates; its inputs name only the representation's products.
    suite = sealed_trajectory_suite_coordinates(planning_contract_context)
    sealed_owner_concepts = (
        {suite.candidate_owner: tuple(suite.coordinate_concepts)}
        if suite is not None and suite.candidate_owner
        else {}
    )
    host_facts = question_requirement_host_facts(
        context=context, plan=plan, requirements=requirements, runtime_authority=runtime_authority,
    )
    judged = judge_question_requirements(
        requirements,
        plan=plan,
        family_template=family_template,
        relatives=relatives,
        check_gap=lambda gap: check_capability_gap(
            gap, context=context, planning_contract_context=planning_contract_context
        ),
        sealed_owner_concepts=sealed_owner_concepts,
        host_facts=host_facts, sealed=sealed,
        question=context.research_question,
        decisions=decisions,
    )
    unstated = (
        ()
        if family_template
        else outline_route_unstated(named, plan=plan, sealed=sealed)
    )
    write_question_requirements(
        run_dir,
        question_requirements_record(
            route="family_template" if family_template else "outline",
            plan=plan,
            requirements=requirements,
            named=named,
            judged=judged,
            unstated=unstated,
            coverage=question_requirement_coverage(
                judged, context=context, plan=plan, measures=measures
            ),
            denoted={
                concept: relatives(concept)
                for item in requirements
                for concept in item.concepts
            },
            sealed=sealed,
            stated_measures=stated_measures,
            measures=measures,
            sealed_owner_concepts=sealed_owner_concepts,
            host_facts=host_facts,
            question=context.research_question,
            decisions=decisions,
        ),
    )
    findings = question_requirement_findings(judged, unstated=unstated, measures=measures)
    _collect_requirement_shadow(prompt_metrics, judged, context=context, plan=plan, facts=facts)
    return findings


def run_progressive_planner(
    *,
    planner: ProgressivePlannerAgent,
    context: ResearchContext,
    run_dir: Path,
    evidence: ProgressiveEvidenceRegistrar,
    prompt_pack_version: str,
    resume_checkpoint_path: str | Path | None,
    resume_checkpoint_sha256: str | None,
    cohort_path: Path,
    llm_signature: str,
    planner_kwargs: Mapping[str, Any],
    know_how_binding: PlannerKnowHowBinding,
    planning_contract_context: str,
    finding_sink: Callable[[ValidationFinding], None],
    stop_after_outline: bool = False,
    metadata_outline_journal_task: Any = None,
    metadata_outline_guard_verifier: Any = None,
    metadata_outline_literature_sha256: str | None = None,
    runtime_authority: Any = None,
) -> ProgressivePlannerRunResult | ProgressiveDesignCanaryDraft:
    """Run Progressive v2 while importing only a host-validated Dev chain."""

    from ..planning.outline_retry_journal import FILE_NAME as OUTLINE_RETRY_FILE

    retry_source = (
        Path(resume_checkpoint_path).expanduser()
        if resume_checkpoint_path is not None
        and Path(resume_checkpoint_path).name == OUTLINE_RETRY_FILE else None
    )
    if retry_source is not None and metadata_outline_journal_task is None:
        raise ValueError("metadata outline recovery requires its original Provider task")
    source_chain = (
        load_progressive_planner_checkpoint_chain(
            last_checkpoint_path=Path(resume_checkpoint_path).expanduser(),
            expected_artifact_sha256=str(resume_checkpoint_sha256 or ""),
        )
        if resume_checkpoint_path is not None and retry_source is None
        else ()
    )
    recorder = ProgressivePlannerCheckpointRecorder(
        run_dir=run_dir,
        evidence=evidence,
        prompt_pack_version=prompt_pack_version,
        source_chain=source_chain,
    )
    reserved = {
        "checkpoint_callback",
        "resume_checkpoint",
        "resume_dependency_context",
        "outline_retry_journal",
        "resume_outline_validated_callback",
    }
    overlap = sorted(reserved & set(planner_kwargs))
    if overlap:
        raise ValueError(
            "progressive orchestration owns replay kwargs: " + ", ".join(overlap)
        )

    try:
        attempt = planner.run_attempt(
            context,
            **dict(planner_kwargs),
            checkpoint_callback=recorder.record,
            resume_checkpoint=source_chain[-1] if source_chain else None,
            resume_outline_validated_callback=(
                recorder.persist_validated_outline
                if (source_chain and len(source_chain) == 1
                    and source_chain[0].stage == "outline"
                    and metadata_outline_journal_task is not None)
                else None
            ),
            resume_dependency_context={
                "cohort_file_sha256": sha256_of_file(cohort_path),
                "llm_signature": llm_signature,
                "prompt_version": prompt_pack_version,
            },
            outline_retry_journal=(
                {"task": metadata_outline_journal_task, "run_dir": run_dir,
                 "guard_verifier": metadata_outline_guard_verifier,
                 "literature_sha256": metadata_outline_literature_sha256,
                 "source_path": retry_source, "source_sha256": resume_checkpoint_sha256,
                 "accepted_checkpoint_path": (
                     Path(resume_checkpoint_path).expanduser() if source_chain else None
                 )}
                if metadata_outline_journal_task is not None else None
            ),
            stop_after_outline=stop_after_outline,
        )
    except BaseException as error:
        facts = progressive_planner_failure_facts(error)
        if source_chain and facts.resume_validated:
            receipt = recorder.persist_validated_resume()
            finding_sink(
                _resume_finding(
                    receipt=receipt,
                    terminal_artifact_sha256=str(resume_checkpoint_sha256),
                )
            )
        if facts.compile_failure_attempts and recorder.latest_checkpoint is not None:
            persist_progressive_compile_failure_replay(
                run_dir=run_dir,
                evidence=evidence,
                attempts=facts.compile_failure_attempts,
                prefix_checkpoint=recorder.latest_checkpoint,
                prompt_pack_version=prompt_pack_version,
            )
        raise

    generated = attempt.output
    facts = attempt.facts
    if source_chain:
        if not facts.resume_validated:
            raise RuntimeError(
                "Progressive Planner returned without validating its development "
                "resume checkpoint."
            )
        receipt = recorder.persist_validated_resume()
        finding_sink(
            _resume_finding(
                receipt=receipt,
                terminal_artifact_sha256=str(resume_checkpoint_sha256),
            )
        )
    prompt_metrics = know_how_binding.prompt_metrics(
        planner,
        context,
        planning_contract_context=planning_contract_context,
        run_prompt_metrics=facts.prompt_metrics,
    )
    if stop_after_outline:
        if not isinstance(generated, ProgressivePlanOutline):
            raise RuntimeError(
                "Progressive outline-only canary returned an executable plan"
            )
        checkpoint = recorder.latest_checkpoint
        if checkpoint is None or checkpoint.stage != "outline":
            raise RuntimeError(
                "Progressive outline-only canary has no validated outline checkpoint"
            )
        return ProgressiveDesignCanaryDraft(
            outline=generated,
            checkpoint=checkpoint,
            generation_mode=(
                "llm_progressive_v2_design_canary_dev_resume"
                if source_chain
                else "llm_progressive_v2_design_canary"
            ),
            prompt_metrics=prompt_metrics,
        )
    if not isinstance(generated, AnalysisPlan):
        raise RuntimeError("Progressive Planner returned no executable AnalysisPlan")
    persist_progressive_planner_output(
        facts=facts,
        run_dir=run_dir,
        evidence=evidence,
        prompt_metrics=prompt_metrics,
        prompt_pack_version=prompt_pack_version,
    )
    # The population audit never raises.  A spec decided the plan's cohort
    # (step 2b); predicates the Planner wrote beside it that differ are a
    # typed finding, never a silent choice between the two.
    audit = population_cohort_audit(
        context=context, plan=generated, cohort=facts.skeleton.cohort
    )
    write_population_audit(run_dir, audit)
    superseded = superseded_predicates_finding(audit)
    if superseded is not None:
        finding_sink(superseded)
    # The population that decided the cohort, compiled as it was: an
    # inclusion the cohort does not apply refuses approval, never planning.
    population = stated_population(
        facts.skeleton.cohort, context=context, plan=generated
    )
    if population is not None:
        decision = population_criterion_decision_finding(population, context)
        if decision is not None:
            finding_sink(registered_stop(decision))
        for finding in population_approval_findings(population):
            finding_sink(registered_stop(finding))
        proposals = population_proposals_finding(population)
        if proposals is not None:
            finding_sink(proposals)
    refuse_substance_form_substitution(context=context, plan=generated)
    for finding in exposure_group_label_findings(
        context, facts.skeleton.display_labels
    ):
        finding_sink(finding)
    # What the question asks beyond the design: an analysis the plan does not
    # answer, or cannot, refuses approval, never planning.
    for finding in question_requirement_outcome(
        context=context,
        plan=generated,
        facts=facts,
        run_dir=run_dir,
        planning_contract_context=planning_contract_context,
        prompt_metrics=prompt_metrics,
        runtime_authority=runtime_authority,
    ):
        finding_sink(registered_stop(finding))
    return ProgressivePlannerRunResult(
        plan=generated,
        generation_mode=(
            "llm_progressive_v2_dev_resume"
            if source_chain
            else "llm_progressive_v2"
        ),
        prompt_metrics=prompt_metrics,
        facts=facts,
    )


def persist_progressive_planner_output(
    *,
    facts: ProgressivePlannerRunFacts,
    run_dir: Path,
    evidence: ProgressiveEvidenceRegistrar,
    prompt_metrics: Mapping[str, Any],
    prompt_pack_version: str,
) -> None:
    """Persist the complete outline-to-compiler chain from one Planner run."""

    if not facts.complete_for_persistence:
        raise RuntimeError(
            "Progressive Planner returned without its outline, foundation, step "
            "materializations, skeleton, or compile receipt"
        )
    persist_progressive_planning_artifacts(
        run_dir=run_dir,
        evidence=evidence,
        outline=facts.outline,
        foundation=facts.foundation,
        materializations=facts.materializations,
        skeleton=facts.skeleton,
        compile_receipt=facts.compile_receipt,
        prompt_metrics=prompt_metrics,
        prompt_pack_version=prompt_pack_version,
    )


__all__ = [
    "finalize_progressive_design_canary",
    "ProgressiveDesignCanaryDraft",
    "ProgressivePlannerRunResult",
    "persist_progressive_planner_output",
    "population_approval_findings",
    "question_requirement_outcome",
    "registered_stop",
    "population_proposals_finding",
    "run_progressive_planner",
    "run_pipeline_progressive_planner",
]
