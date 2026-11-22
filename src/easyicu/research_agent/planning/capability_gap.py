"""Host verification and bounded reconsideration of planning capability gaps."""

from __future__ import annotations

import json
import math
from typing import Any, Callable, Literal, NamedTuple, Sequence

from pydantic import BaseModel, ConfigDict, Field

from ..authority.declared_levels import closed_planning_levels_for
from ..bounded_repair import BoundedRepair, DEFAULT_REPAIR_ATTEMPTS, RepairFeedback
from ..schema import ConceptDescriptor, ResearchContext
from ..trajectory.plan_contract import trajectory_context_is_bound
from .family_spec.request import sealed_trajectory_suite_coordinates
from .progressive_contract import (
    CapabilityGapRequirement, ProgressiveCapabilityGap, ProgressivePlanCompileError,
    ProgressivePlanOutline, ProgressivePlannerCheckpoint,
)
from .question_quote import QuestionQuoteMatcher

CapabilityGapVerification = Literal["verified", "unverified", "unverifiable"]
CAPABILITY_GAP_CONFIRMATION_REQUIRED = "progressive_capability_gap_confirmation_required"
UNGROUNDED_CAPABILITY_GAP = "progressive_capability_gap_ungrounded"


def capability_gap_confirmed_in_context(context: ResearchContext) -> bool:
    """Whether the researcher already recorded typed confirmation of a capability gap."""

    preferences = getattr(context, "user_preferences", None)
    raw = getattr(preferences, "data_constraints", None) if preferences is not None else None
    if not raw:
        return False
    try:
        constraints = json.loads(raw) if isinstance(raw, str) else raw
    except (TypeError, ValueError):
        return False
    if not isinstance(constraints, dict):
        return False
    confirmations = constraints.get("confirmations")
    return isinstance(confirmations, dict) and confirmations.get("plan_capability_gap_confirmed") is True


class CapabilityGapCheck(NamedTuple):
    verification: CapabilityGapVerification
    #: What the context shows, for the Planner's repair or the run record.
    fact: str


class CapabilityGapNextAction(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["request_user"] = "request_user"
    message: str


class CapabilityGapQuestionSource(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["question_clause"] = "question_clause"
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    quote: str


def outline_gap_question_source(
    outline: ProgressivePlanOutline, context: ResearchContext,
) -> CapabilityGapQuestionSource | None:
    """Bind the Planner's reference to the original question, never its rationale."""
    if not outline.capability_gap_quote:
        return None
    match = QuestionQuoteMatcher(context.research_question).find(outline.capability_gap_quote)
    if match is None:
        return None
    return CapabilityGapQuestionSource(start=match.start, end=match.end, quote=match.text)


def outline_gap_need_is_host_verified(
    gap: ProgressiveCapabilityGap, context: ResearchContext,
) -> bool:
    """Prove that the study needs the capability independently of its availability."""
    from .adjustment_authority import STATED_VARIABLE_FIELDS, context_stated_variables
    from .analysis_types import longitudinal_trajectory_requested

    if gap.requirement == "longitudinal_representation_unavailable":
        return longitudinal_trajectory_requested(context)
    return gap.requirement == "design_element_unsupported" and gap.concept is not None and any(
        (item.concept or item.variable) == gap.concept
        for field in STATED_VARIABLE_FIELDS
        for item in context_stated_variables(context, field)
    )


def ground_outline_gap(
    outline: ProgressivePlanOutline, context: ResearchContext, *prompt_metrics: dict[str, Any],
) -> tuple[bool, CapabilityGapQuestionSource | None]:
    """Discard a gap claim with no question authority and keep a typed receipt."""
    gap = outline.declared_capability_gap()
    assert gap is not None
    source = outline_gap_question_source(outline, context)
    if outline_gap_need_is_host_verified(gap, context) or (
        source is not None and gap.requirement != "longitudinal_representation_unavailable"
    ):
        return True, source
    note = {"requirement": gap.requirement, "reason_code": UNGROUNDED_CAPABILITY_GAP}
    for metrics in prompt_metrics:
        discarded = metrics.setdefault("discarded_capability_gaps", [])
        if note not in discarded:
            discarded.append(note)
    return False, None


class CapabilityGapDiagnostic(BaseModel):
    """Host-owned stopped-outline receipt, for private planning artifacts."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    requirement: CapabilityGapRequirement
    concept: str | None = Field(default=None, min_length=1, max_length=128)
    verification: CapabilityGapVerification
    fact: str = Field(min_length=1, max_length=2_000)
    rationale: str = Field(min_length=8, max_length=1_200)
    next_action: CapabilityGapNextAction | None = None
    question_source: CapabilityGapQuestionSource | None = Field(
        default=None, exclude_if=lambda value: value is None,
    )


def capability_gap_next_action(
    gap: ProgressiveCapabilityGap, check: CapabilityGapCheck,
) -> CapabilityGapNextAction:
    coordinate = f"{gap.requirement} for {gap.concept}" if gap.concept else gap.requirement
    return CapabilityGapNextAction(
        message=f"Ask the researcher to resolve {coordinate}. {check.fact} "
        "Request the missing capability or an explicit revision of the question."
    )


def capability_gap_feedback(
    gap: ProgressiveCapabilityGap, check: CapabilityGapCheck, *,
    offered_families: Sequence[str], path: str = "capability_gap",
) -> RepairFeedback:
    return RepairFeedback(
        "progressive_capability_gap_claim_unverified" if check.verification == "unverified"
        else CAPABILITY_GAP_CONFIRMATION_REQUIRED,
        path, {
            "requirement": gap.requirement, "concept": gap.concept, "element": gap.element,
            "verification": check.verification, "offered_families": list(offered_families),
            "verified_fact": check.fact,
        },
    )


def capability_gap_confirmation_stop(
    gap: ProgressiveCapabilityGap,
    check: CapabilityGapCheck,
    *,
    path: str = "capability_gap",
    rationale: str | None = None,
    findings: Sequence[dict[str, Any]] = (),
    question_source: CapabilityGapQuestionSource | None = None,
) -> ProgressivePlanCompileError:
    """Surface an unverifiable capability gap as a user-confirmation stop after bounded reconsideration."""

    explanation = str(rationale or gap.detail or check.fact or "").strip()
    if len(explanation) < 8:
        explanation = f"Capability gap requires confirmation ({gap.requirement})."
    diagnostic = CapabilityGapDiagnostic(
        requirement=gap.requirement,
        concept=gap.concept,
        verification=check.verification,
        fact=check.fact,
        rationale=explanation[:1_200],
        next_action=capability_gap_next_action(gap, check),
        question_source=question_source,
    )
    stop = ProgressivePlanCompileError(
        CAPABILITY_GAP_CONFIRMATION_REQUIRED,
        f"the planner reported an unverified limitation for a question requirement "
        f"that needs researcher confirmation "
        f"({gap.requirement}, {check.verification}): {diagnostic.next_action.message}",
        path=path,
        cause_code=gap.requirement,
        concepts=(gap.concept,) if gap.concept else (),
        element=gap.element or gap.requirement,
        question_required=True,
        findings=list(findings) or [diagnostic.model_dump(mode="json", exclude={"rationale"})],
    )
    stop.easyicu_planning_capability_gap = diagnostic
    stop.easyicu_capability_gap_confirmation_required = True
    return stop


class CapabilityGapRepair:
    """Use the same bounded reconsideration for outlines and family specs."""

    def __init__(
        self, offered_families: Sequence[str], progress_callback: Callable[[Any], None] | None,
        *, limit: int = DEFAULT_REPAIR_ATTEMPTS,
    ) -> None:
        self.offered_families = tuple(offered_families)
        self.progress_callback = progress_callback
        self.loop = BoundedRepair(min(limit, DEFAULT_REPAIR_ATTEMPTS))
        self._unrecorded_attempts = 0
        self.pending: tuple[RepairFeedback, ...] = ()
        self.retry_available = False

    @property
    def count(self) -> int:
        return self._unrecorded_attempts + len(self.loop.receipt["attempts"])

    @property
    def _remaining(self) -> int:
        return max(0, self.loop.receipt["max_attempts"] - self.count)

    def on_progress(self, event: Any) -> None:
        if event.phase == "started":
            self.retry_available = event.attempt < event.total_attempts
            if self.pending and self._remaining:
                attempt_number = self.count + 1
                row = self.loop.begin(self.pending)
                row["attempt"] = attempt_number
                self.pending = ()
        elif self.loop.active:
            if event.phase == "rejected":
                findings = (RepairFeedback(event.reason_code or "invalid_repair_response", "response"),)
                self.loop.finish("rejected", findings=findings)
            else:
                self.loop.finish("resolved")
        if self.progress_callback is not None:
            self.progress_callback(event)

    def seed_saved_outline(
        self, checkpoint: ProgressivePlannerCheckpoint, check: CapabilityGapCheck,
        *, grounded: bool = True,
    ) -> str | None:
        gap = checkpoint.outline.declared_capability_gap()
        if gap is None or (grounded and check.verification == "verified"):
            return None
        previous = checkpoint.prompt_metrics.get("capability_gap_repair", {})
        attempts = list(previous.get("attempts", ()))
        self.loop.receipt["attempts"] = attempts
        # Older checkpoints may record only the count. Spend that budget
        # without manufacturing receipts for the missing attempts.
        saved_count = checkpoint.prompt_metrics.get("capability_gap_confirmation_count", 0)
        self._unrecorded_attempts = max(0, saved_count - len(attempts))
        if not self._remaining:
            return None
        self.pending = (self._outline_feedback(gap, check, grounded=grounded),)
        return (
            _capability_gap_repair_message(gap.requirement, self.pending[0].code) + "\n"
            + json.dumps([item.as_dict() for item in self.pending], ensure_ascii=False)
        )

    def transport_retries(self, client: Any) -> int:
        limit = self._remaining - bool(self.pending)
        journal_limit = getattr(client, "structured_retry_limit", None)
        return min(limit, journal_limit) if type(journal_limit) is int else limit

    def _outline_feedback(
        self, gap: ProgressiveCapabilityGap, check: CapabilityGapCheck, *, grounded: bool,
    ) -> RepairFeedback:
        if grounded or check.verification == "unverified":
            return capability_gap_feedback(gap, check, offered_families=self.offered_families)
        return RepairFeedback(UNGROUNDED_CAPABILITY_GAP, "capability_gap", {
            "requirement": gap.requirement,
            "verification": "unverified",
            "verified_fact": check.fact,
            "offered_families": list(self.offered_families),
        })

    def check_outline(
        self, outline: ProgressivePlanOutline, check: CapabilityGapCheck, *, grounded: bool = True,
    ) -> None:
        gap = outline.declared_capability_gap()
        if gap is not None and (not grounded or check.verification != "verified"):
            try:
                self.check((self._outline_feedback(gap, check, grounded=grounded),))
            except ProgressivePlanCompileError as error:
                if check.verification == "unverified":
                    error.easyicu_rejected_planning_capability_gap = _gap_diagnostic(outline, gap, check)
                raise

    def check(
        self, feedback: tuple[RepairFeedback, ...], *, regressions: tuple[RepairFeedback, ...] = (),
    ) -> None:
        if self.loop.active:
            status = "unresolved" if feedback else "resolved"
            self.loop.finish(status, findings=feedback, regressions=regressions)
        self.pending = ()
        issues = (*feedback, *regressions)
        if not issues:
            return
        if self.retry_available and self._remaining:
            self.pending = issues
            first = issues[0]
        else:
            blocking = (*(item for item in feedback if item.facts.get("verification") == "unverified"), *regressions)
            if not blocking:
                return
            first = blocking[0]
        message = json.dumps([item.as_dict() for item in issues], ensure_ascii=False)
        raise ProgressivePlanCompileError(
            first.code, _capability_gap_repair_message(first.facts.get("requirement"), first.code) + "\n" + message,
            path=first.path, cause_code=first.facts.get("requirement"),
            findings=[item.as_dict() for item in issues],
        )


def _capability_gap_repair_message(requirement: str | None, reason_code: str) -> str:
    if reason_code == UNGROUNDED_CAPABILITY_GAP:
        return (
            "Discard the unsupported gap and draft executable steps for the original question. "
            "For a genuine gap, cite the verbatim requirement in capability_gap_quote."
        )
    if requirement == "longitudinal_representation_unavailable":
        return (
            "The host cannot establish that an outer window or allowed aggregation supplies "
            "a selected summary. Planning metadata is not patient data. Preserve eligibility, "
            "exposure alignment and time origin. If representation is still unproven, keep an "
            "appropriate capability gap and explain what is missing."
        )
    return (
        "Check what the question asks against the typed evidence and offered families. "
        "Draft only a design that answers the original question, otherwise keep the gap "
        "and name the missing requirement in the rationale."
    )


def _gap_diagnostic(
    outline: ProgressivePlanOutline, gap: ProgressiveCapabilityGap, check: CapabilityGapCheck,
) -> CapabilityGapDiagnostic:
    return CapabilityGapDiagnostic(
        requirement=gap.requirement, concept=gap.concept,
        verification=check.verification, fact=check.fact, rationale=outline.rationale,
        next_action=capability_gap_next_action(gap, check),
    )


def capability_gap_stop(
    outline: ProgressivePlanOutline, check: CapabilityGapCheck,
    *, question_source: CapabilityGapQuestionSource | None = None,
) -> ProgressivePlanCompileError:
    """Bind the typed stop to its private, validated planning receipt."""

    gap = outline.declared_capability_gap()
    if gap is None:
        raise ValueError("a capability-gap stop requires a declared gap")
    diagnostic = _gap_diagnostic(outline, gap, check).model_copy(
        update={"question_source": question_source},
    )
    if check.verification == "unverified":
        # A saved outline bypasses response parsing. It must still never turn
        # a contradicted claim into a terminal capability-gap receipt.
        stop = ProgressivePlanCompileError(
            "progressive_capability_gap_claim_unverified",
            f"the declared capability gap does not hold: {check.fact}; "
            "draft the steps the offered families can express, or declare a gap the study shows",
            path="capability_gap", cause_code=gap.requirement,
        )
        stop.easyicu_rejected_planning_capability_gap = diagnostic
        raise stop
    message = (
        "the question needs something no offered family can express"
        if check.verification == "verified"
        else "the planner reported an unverified limitation for a question requirement"
    )
    stop = ProgressivePlanCompileError(
        "progressive_capability_gap",
        f"{message} ({gap.requirement}, {check.verification}): {outline.rationale} {diagnostic.next_action.message}",
        path="capability_gap", cause_code=gap.requirement,
        concepts=(gap.concept,) if gap.concept else (),
        element=gap.requirement,
        question_required=True if check.verification == "verified" else None,
        findings=[diagnostic.model_dump(mode="json", exclude={"rationale"})],
    )
    stop.easyicu_planning_capability_gap = diagnostic
    return stop


def capability_gap_confirmation_facts(
    context: ResearchContext, *, offered_families: Sequence[str],
) -> str:
    """Project existing context owners, without data rows or guessed semantics.

    Keep the outer materialization windows even when a column has no named
    analysis_window. They bound its observations without declaring time zero.
    This goes in the retry reminder, outside the validator-message clipping.
    """

    from .adjustment_authority import STATED_VARIABLE_FIELDS, context_stated_variables
    from .analysis_types import infer_analysis_type_with_basis

    def column(name: str | None) -> dict:
        variable = context.variable(name) if name else None
        return {
            "column": name,
            "metadata": variable.model_dump(mode="json", include={
                "role", "dtype", "source_concept", "derived_from_concepts",
                "analysis_window", "analysis_window_role", "aggregation_default",
                "allowed_aggregations", "unit_normalization", "temporal_resolution",
            }) if variable else None,
        }

    family, basis = infer_analysis_type_with_basis(context)
    facts = {
        "family": family.key, "family_basis": basis,
        "offered_families": list(offered_families),
        "exposure": column(context.primary_exposure),
        "outcome": column(context.target_outcome),
        "endpoint": context.endpoint.model_dump(mode="json") if context.endpoint else None,
        "time_windows": [window.model_dump(mode="json", exclude={"rationale"}) for window in context.time_windows],
        "temporal_constraints": [item.model_dump(mode="json", exclude={"raw_text", "executable_repr"})
                                 for item in context.temporal_constraints],
        "fixed_window_association": fixed_window_association_facts(context),
        "metadata_continuous_association_options": metadata_continuous_association_options(context),
        "stay_level_representation": stay_level_representation_facts(context),
        "longitudinal_representation": longitudinal_representation_facts(context),
        **{field: [item.model_dump(mode="json") for item in context_stated_variables(context, field)]
           for field in STATED_VARIABLE_FIELDS},
    }
    return "Host facts for capability-gap confirmation:\n" + json.dumps(facts, ensure_ascii=False, separators=(",", ":"))


def longitudinal_representation_facts(context: ResearchContext) -> dict[str, Any] | None:
    """The per-timepoint representation a trajectory-class question is planned on.

    A study planned on a registered source's metadata holds no row yet: its
    run materializes each stay's timed values of the trajectory design's
    coordinates as a long panel over the design's own window, which the outer
    stay-summary window does not bound (``acquisition``, the web trajectory
    projection).  So the planning catalog lacking a time column is not the
    source lacking repeated measurements.  ``None`` unless the question asks
    for trajectories, the family router reads it as discovering their classes,
    the study is planned on metadata, the window the question states is one
    the signed fixed-window owner counts, and the roster holds a time-varying
    variable that owner can count eligible windows on
    (``contracts.trajectory_design``).  Which variables the question asks
    about stays the Planner's reading; the host names the roster's candidates
    and the exposure its reader bound.
    """

    from ..concept_availability import variable_source_unavailability
    from ..contracts.concept_values import names_without_values
    from ..contracts.trajectory_design import (
        TRAJECTORY_PRIMARY_ACTION,
        executable_trajectory_coordinates,
        time_varying_role,
        trajectory_window_design,
    )
    from ..research_context.stay_events import stay_outcome_columns
    from ..research_context.temporal_semantics import trajectory_window_statements
    from .analysis_types import infer_analysis_type, longitudinal_trajectory_requested
    from .exposure_group_compile import planned_on_metadata

    if (
        not longitudinal_trajectory_requested(context)
        or not planned_on_metadata(context)
        or infer_analysis_type(context).key != "trajectory_clustering"
    ):
        return None
    window = trajectory_window_design(
        trajectory_window_statements(str(context.research_question or ""))
    )
    if window.get("executable") is not True:
        return None
    excluded = {*context.cohort.id_columns, *stay_outcome_columns(context)}
    unavailable = names_without_values(context)
    candidates = [
        variable.name
        for variable in context.variables
        if variable.name not in excluded
        and time_varying_role(variable.role)
        and not variable_source_unavailability(variable, context.cohort.database)
        and not {variable.name, variable.source_concept, *variable.derived_from_concepts} & unavailable
        and executable_trajectory_coordinates([variable.name])
    ]
    if not candidates:
        return None
    named = [name for name in (context.primary_exposure,) if name in candidates]
    span = (
        f"{window['window_start_hours']}-{window['window_end_hours']} h after ICU admission "
        f"in {window['grid_width_hours']}-hour windows"
    )
    window_clause = (
        f"over {span}, the window the question states"
        if window["source"] == "question"
        else f"over its default {span}; the question states no trajectory window"
    )
    return {
        "analysis_family": "trajectory_clustering",
        "requires_longitudinal_representation": True,
        "representation": "per_timepoint_panel_materialized_by_the_run",
        "time_varying_variables": candidates,
        "question_reading_variables": named,
        "trajectory_window": window,
        "planning_rule": (
            "This study is planned on the source's metadata; its run materializes each "
            "stay's timed values of the trajectory design's coordinates as a "
            "per-timepoint panel over the design's window, which the outer stay-summary "
            "window does not bound. Time-varying variables the signed fixed-window owner "
            f"can model: {', '.join(candidates)}"
            + (f" (the question's reading names {', '.join(named)})" if named else "")
            + ". Plan trajectory_clustering with one primary "
            f"{TRAJECTORY_PRIMARY_ACTION} step whose inputs are the time-varying "
            "variables the question asks about, and no outcome or one-value-per-stay "
            "variable; the host compiles them into the signed fixed-window trajectory "
            f"design {window_clause}. An analysis the question asks of the frozen "
            "classes that no offered step expresses (for example assigning a stay to a "
            "class from features available earlier) goes in cannot_prove and the "
            "rationale; the plan on the signed suite states it as a question "
            "requirement for review."
        ),
    }


def stay_level_representation_facts(context: ResearchContext) -> dict[str, Any] | None:
    """Prove the question's required values fit one record per ICU stay.

    Only bound question variables and required adjustment/subgroup receipts
    participate; an optional roster column does not add a requirement. Read
    source prohibitions, materialization receipts and stay-value kinds through
    their owners. Neither a time window in prose nor a summary-like suffix on
    prepared data establishes a summary. This is representation evidence, not
    approval of time alignment, prediction eligibility or patient dependence.
    """

    from ..concept_availability import variable_source_unavailability
    from ..contracts.concept_values import names_without_values
    from .adjustment_authority import (
        AdjustmentSetAuthority, STATED_VARIABLE_FIELDS, context_stated_variables,
        stated_adjustment_columns,
    )
    from .analysis_types import infer_analysis_type, longitudinal_trajectory_requested

    if longitudinal_trajectory_requested(context) or len(context.cohort.id_columns) != 1:
        return None
    required = {name for name in (context.primary_exposure, context.target_outcome) if name}
    if not required:
        return None
    authority = AdjustmentSetAuthority.from_context(context)
    if authority.selection == "exact":
        required.update(authority.operational_covariates)
    for field in STATED_VARIABLE_FIELDS:
        for item in context_stated_variables(context, field):
            columns = stated_adjustment_columns(context, item)
            if not columns and item.concept:
                # Representation sufficiency does not impose model-term
                # eligibility: a grouping may itself be a stay's outcome.
                columns = tuple(variable.name for variable in context.variables
                                if item.concept in {variable.name, variable.source_concept})
            if item.source_status != "available" or not columns:
                return None
            required.update(columns)
    unavailable = names_without_values(context)
    stay_values: list[str] = []
    summaries: list[dict[str, Any]] = []
    for name in sorted(required):
        variable = context.variable(name)
        if (
            variable is None
            or variable_source_unavailability(variable, context.cohort.database)
            or {variable.name, variable.source_concept, *variable.derived_from_concepts} & unavailable
        ):
            return None
        representation = _stay_variable_representation(context, variable)
        if representation is None:
            return None
        if representation:
            summaries.append(representation)
        else:
            stay_values.append(name)
    family = infer_analysis_type(context).key
    summary_labels = [
        f"{item['column']} ({item['summary']} over {item['window_hours'][0]:g}-{item['window_hours'][1]:g} h "
        f"from {item['anchor']})"
        for item in summaries
    ]
    return {
        "analysis_family": family,
        "stay_level_variables": stay_values, "window_summary_variables": summaries,
        "requires_longitudinal_representation": False,
        "planning_rule": (
            f"{family} can use stay-level variables {stay_values} and fixed-window summaries {summary_labels} "
            "without repeated measurements. Preserve the question's outcome, grouping and predictors. "
            "Check time alignment, eligibility and patient dependence separately; "
            "their unresolved status does not establish a longitudinal representation requirement."
        ),
    }


def _stay_variable_representation(context: ResearchContext, variable: ConceptDescriptor) -> dict[str, Any] | None:
    """A supplied summary receipt, an empty stay-value receipt, or no proof."""

    from ..cohort.materializer import EVENT_SUMMARIES, summary_column_name
    from ..research_context.materialization_window import column_materialized_window
    from ..research_context.stay_events import column_kind, stay_outcome_columns
    from .exposure_group_compile import grouping_sources, planned_on_metadata

    concept = variable.source_concept or variable.name
    summary = next((
        item for item in sorted(EVENT_SUMMARIES)
        if variable.unit_normalization == f"window_numeric_{item}"
        or (planned_on_metadata(context) and variable.name == summary_column_name(concept, item))
    ), None)
    if summary is not None:
        window = column_materialized_window(context, variable.name)
        if (
            window is None or window.anchor is None
            or window.start_hours is None or window.end_hours is None
            or not all(math.isfinite(hour) for hour in (window.start_hours, window.end_hours))
            or not window.start_hours < window.end_hours
        ):
            return None
        if variable.unit_normalization != f"window_numeric_{summary}" and not any(
            source.concept == concept and summary in source.summaries
            and source.window == (window.start_hours, window.end_hours)
            for source in grouping_sources(context)
        ):
            return None
        return {"column": variable.name, "summary": summary, "anchor": window.anchor,
                "window_hours": [window.start_hours, window.end_hours]}
    if variable.unit_normalization == "stay_level_unique_value" or column_kind(
        variable, column=variable.name, concept=concept, outcomes=stay_outcome_columns(context),
    ) != "window_summary":
        return {}
    return None


def fixed_window_association_facts(context: ResearchContext) -> dict[str, Any] | None:
    """A window summary can propose a landmark without a trajectory.

    This proves representation sufficiency, not a runnable risk set. Read the
    materialization/grouping owners, including their metadata-only projection;
    a suggestive column suffix or a time window in prose proves nothing. Keep
    death timing and patient grouping separate from measurement representation.
    Neither a missing death time nor an unbound patient identifier establishes
    that the question requires repeated measurements.
    """

    from ..cohort.materializer import summary_column_name
    from ..concept_availability import variable_source_unavailability
    from ..contracts.concept_values import names_without_values
    from ..contracts.patient_grouping_need import PATIENT_GROUPING_STATUSES, PATIENT_GROUPING_STATUS_KEY
    from ..research_context.stay_events import recorded_event_time_semantics
    from ..research_context.materialization_window import column_materialized_window
    from .analysis_types import infer_analysis_type, longitudinal_trajectory_requested
    from .exposure_group_compile import grouping_sources, planned_on_metadata

    if longitudinal_trajectory_requested(context) or infer_analysis_type(context).key != "association_study":
        return None
    exposure = context.variable(context.primary_exposure) if context.primary_exposure else None
    outcome = context.variable(context.target_outcome) if context.target_outcome else None
    if exposure is None or outcome is None or len(context.cohort.id_columns) != 1:
        return None
    if any(variable_source_unavailability(item, context.cohort.database) for item in (exposure, outcome)):
        return None
    unavailable = names_without_values(context)
    if any({item.name, item.source_concept, *item.derived_from_concepts} & unavailable for item in (exposure, outcome)):
        return None
    variables = {item.name: item for item in context.variables}
    levels = closed_planning_levels_for(name=outcome.name, variables=variables)
    endpoint = context.endpoint
    if len(levels) != 2 and not (endpoint and endpoint.name == outcome.name and endpoint.kind == "binary"):
        return None
    window = column_materialized_window(context, exposure.name)
    if (
        window is None or window.anchor != "icu_admission"
        or window.start_hours is None or window.end_hours is None
        or not all(math.isfinite(hour) for hour in (window.start_hours, window.end_hours))
        or not 0 <= window.start_hours < window.end_hours
    ):
        return None
    concept = exposure.source_concept or exposure.name
    summary = next((
        summary for source in grouping_sources(context)
        if source.concept == concept and source.window == (window.start_hours, window.end_hours)
        for summary in source.summaries
        if exposure.unit_normalization == f"window_numeric_{summary}"
        or (planned_on_metadata(context) and exposure.name == summary_column_name(concept, summary))
    ), None)
    if summary is None:
        return None
    semantics = recorded_event_time_semantics(context) or {}
    grouping = (context.cohort.provenance or {}).get(PATIENT_GROUPING_STATUS_KEY)
    return {
        "analysis_family": "association_study", "exposure": exposure.name, "summary": summary,
        "window_hours": [window.start_hours, window.end_hours],
        "proposed_time_zero_hours": window.end_hours,
        "requires_longitudinal_representation": False,
        "death_time_semantics": semantics.get("death_time"),
        "patient_grouping_status": grouping if grouping in PATIENT_GROUPING_STATUSES else None,
        "planning_rule": (
            f"association_study can propose a fixed-landmark association for {exposure.name}, "
            f"a {summary} summary over {window.start_hours:g}-{window.end_hours:g} h after ICU admission; "
            "it does not require repeated measurements. "
            f"Explicitly propose time zero at {window.end_hours:g} h, with deaths before the landmark excluded "
            "and rows still under observation. Preserve the outcome, subgroup and adjustment requirements. "
            "Verify landmark eligibility separately before execution; do not invent death times or "
            "equate ICU length of stay with survival. If eligibility cannot be established, name that "
            "design_element_unsupported gap. Never silently substitute an admission-time estimand."
        ),
    }


def metadata_continuous_association_options(context: ResearchContext) -> dict[str, Any] | None:
    """Unbound components a metadata-only continuous association may propose.

    This is not a prepared-column receipt, a chosen aggregation, a risk-set
    authority or an executable model contract.  Project only existing owners'
    choices, without reading rows or deciding the scientific design.
    """

    from ..cohort.materializer import summary_column_name
    from ..concept_availability import variable_source_unavailability
    from ..contracts.association_execution import ASSOCIATION_HOST_ESTIMATORS
    from ..contracts.concept_values import names_without_values
    from .analysis_types import infer_analysis_type, longitudinal_trajectory_requested
    from .exposure_group_compile import grouping_sources, planned_on_metadata

    provenance = context.cohort.provenance or {}
    if (
        not planned_on_metadata(context)
        or provenance.get("patient_rows_read") is not False
        or longitudinal_trajectory_requested(context)
        or infer_analysis_type(context).key != "association_study"
    ):
        return None
    exposure = context.variable(context.primary_exposure) if context.primary_exposure else None
    outcome = context.variable(context.target_outcome) if context.target_outcome else None
    endpoint = context.endpoint
    if (
        exposure is None or outcome is None or endpoint is None
        or endpoint.name != outcome.name or endpoint.kind != "continuous"
        or exposure.unit_normalization
        or (exposure.source_concept and exposure.name != exposure.source_concept)
        or any(variable_source_unavailability(item, context.cohort.database) for item in (exposure, outcome))
    ):
        return None
    unavailable = names_without_values(context)
    if any({item.name, item.source_concept, *item.derived_from_concepts} & unavailable for item in (exposure, outcome)):
        return None
    concept = exposure.source_concept or exposure.name
    sources = [
        source for source in grouping_sources(context)
        if source.concept == concept and source.window is not None
        and all(math.isfinite(hour) for hour in source.window)
        and 0 <= source.window[0] < source.window[1]
    ]
    if not sources:
        return None
    return {
        "status": "proposal_only_not_selected_or_materialized",
        "exposure_concept": concept,
        "outcome": outcome.name,
        "summary_options": [
            {
                "window_hours_after_icu_admission": list(source.window),
                "unit": source.unit,
                "options": [
                    {"summary": summary, "proposed_column": summary_column_name(concept, summary)}
                    for summary in source.summaries
                ],
            }
            for source in sources
        ],
        "continuous_estimator_component": ASSOCIATION_HOST_ESTIMATORS["continuous"],
        "planning_rule": (
            "These are separate host components offered for consideration, not an "
            "approved choice, materialized column, proven source, validated risk set "
            "or executable combined design. Summary options operate on the selected "
            "export's values; source-specific time binning or aggregation may mean they "
            "are not the first, maximum or other summary of raw clinical records. "
            "A landmark at a window end is one candidate only: define and verify the "
            "at-risk population, time origin, source-specific outcome semantics, death "
            "and discharge handling, follow-up and patient dependence. Restricting "
            "the population changes the estimand and requires review. The listed "
            "continuous estimator is a component, not a recommendation that its "
            "assumptions hold. Select no unsupported or unbound input in steps. "
            "If the original question cannot be expressed and validated with the "
            "actual offered contracts, keep the precise capability gap."
        ),
    }


def threshold_grouping_expressible(context: ResearchContext, concept: str) -> bool:
    """Whether a typed exposure grouping could group ``concept`` by thresholds.

    Read the grouping compiler's source menu, including units and physical
    windows. Availability of a numeric dtype alone proves no grouping source.
    """

    from .exposure_group_compile import grouping_sources

    return any(source.concept == concept for source in grouping_sources(context))


#: A stated reading no source concept was matched to proves no gap: the host
#: could not name the variable, which is not the source lacking it.
_UNRESOLVED_FACT = (
    "no source concept was matched to the stated words {words!r}, which does not show "
    "the source lacks the variable; use the roster column that is this variable, or "
    "plan without it, and scientific review shows the unresolved requirement"
)


def check_capability_gap(
    gap: ProgressiveCapabilityGap,
    *,
    context: ResearchContext,
    planning_contract_context: str = "",
) -> CapabilityGapCheck:
    """Check one declared gap against the study's typed context."""

    if gap.requirement == "design_element_unsupported" and gap.concept is not None:
        # Source, timing and family owners can prove a named requirement gap.
        # A variable can have both roles; a verified gap in either still stops.
        from .adjustment_authority import (
            context_stated_adjustments, context_stated_variables, stated_adjustment_after_time_zero,
            stated_adjustment_columns,
        )
        from .analysis_types import infer_analysis_type
        from .requirement_coverage import family_describes_by_group, subgroup_actions_for_family

        adjustment = next((item for item in context_stated_adjustments(context)
                           if (item.concept or item.variable) == gap.concept), None)
        if adjustment is not None:
            if adjustment.source_status == "unavailable":
                return CapabilityGapCheck("verified", f"the bound source lacks {gap.concept!r}")
            if stated_adjustment_after_time_zero(context, adjustment):
                return CapabilityGapCheck("verified", f"{gap.concept!r} is measured after typed time zero")
        subgroup = next((item for item in context_stated_variables(context, "stated_subgroups")
                         if (item.concept or item.variable) == gap.concept), None)
        if subgroup is not None:
            if subgroup.source_status == "unavailable":
                return CapabilityGapCheck("verified", f"the bound source lacks subgroup {gap.concept!r}")
            family = infer_analysis_type(context).key
            if not subgroup_actions_for_family(family) and not family_describes_by_group(family):
                return CapabilityGapCheck("verified", f"{family} has no subgroup owner for {gap.concept!r}")
            if subgroup.source_status == "unresolved":
                return CapabilityGapCheck("unverified", _UNRESOLVED_FACT.format(words=subgroup.words))
            if subgroup.source_status != "available" or subgroup.concept is None:
                return CapabilityGapCheck("unverifiable", f"source availability for subgroup {gap.concept!r} needs resolution")
            return CapabilityGapCheck("unverified", f"{family} offers a subgroup owner and the source supplies {gap.concept!r}")

        if adjustment is None:
            from ..concept_availability import explain_concept_availability

            available = explain_concept_availability(concept=gap.concept, database=context.cohort.database)
            if available.available:
                return CapabilityGapCheck(
                    "unverified", f"the bound source offers registered concept {available.concept!r}; "
                    "a missing method would require separate typed evidence",
                )
            if available.structural_unavailable:
                return CapabilityGapCheck("verified", f"the bound source cannot supply {available.concept!r}")
            return CapabilityGapCheck("unverified", f"{gap.concept!r} is not a stated adjustment or subgroup")
        if adjustment.source_status == "available" or stated_adjustment_columns(context, adjustment):
            return CapabilityGapCheck(
                "unverified", f"the study offers {gap.concept!r} by time zero"
            )
        if adjustment.source_status == "unresolved":
            return CapabilityGapCheck("unverified", _UNRESOLVED_FACT.format(words=adjustment.words))
        return CapabilityGapCheck("unverifiable", f"source availability for {gap.concept!r} needs resolution")

    if gap.requirement == "levels_from_thresholds_unavailable":
        variables = {variable.name: variable for variable in context.variables}
        concept = str(gap.concept or "")
        if concept not in variables:
            return CapabilityGapCheck(
                "unverified", f"{concept!r} is not a variable of this study"
            )
        levels = closed_planning_levels_for(name=concept, variables=variables)
        if len(levels) >= 2:
            return CapabilityGapCheck(
                "unverified",
                f"{concept!r} already has {len(levels)} closed levels to compare",
            )
        if threshold_grouping_expressible(context, concept):
            return CapabilityGapCheck(
                "unverified",
                f"{concept!r} can be grouped by thresholds with a typed exposure grouping",
            )
        return CapabilityGapCheck(
            "verified",
            f"{concept!r} has no closed levels, and nothing groups it by thresholds",
        )
    if gap.requirement == "multiple_sources_required":
        sources = {
            str(value).strip()
            for value in (context.cohort.database, *context.cross_database_validation)
            if str(value or "").strip()
        }
        if len(sources) >= 2:
            return CapabilityGapCheck(
                "unverified", f"this study uses {len(sources)} sources"
            )
        return CapabilityGapCheck("verified", "this study uses one source")
    if gap.requirement == "longitudinal_representation_unavailable":
        from .analysis_types import longitudinal_trajectory_requested

        if (
            trajectory_context_is_bound(context)
            or sealed_trajectory_suite_coordinates(planning_contract_context)
            is not None
        ):
            return CapabilityGapCheck(
                "unverified", "this study has a longitudinal representation"
            )
        if longitudinal_trajectory_requested(context):
            planned = longitudinal_representation_facts(context)
            if planned is not None:
                return CapabilityGapCheck("unverified", planned["planning_rule"])
            return CapabilityGapCheck(
                "verified", "the question requests within-stay trajectories or repeated measurements, "
                "and this study has no longitudinal representation",
            )
        scalar = stay_level_representation_facts(context)
        if scalar is not None:
            fixed_window = fixed_window_association_facts(context)
            fact = scalar["planning_rule"]
            if fixed_window is not None:
                fact += " " + fixed_window["planning_rule"]
            return CapabilityGapCheck("unverified", fact)
        return CapabilityGapCheck(
            "unverifiable", "this study has no longitudinal representation, but the host has no evidence "
            "that the question requires within-stay trajectories or repeated measurements",
        )
    return CapabilityGapCheck(
        "unverifiable", f"the host has no typed evidence about {gap.requirement}"
    )


__all__ = [
    "CAPABILITY_GAP_CONFIRMATION_REQUIRED",
    "CapabilityGapCheck",
    "CapabilityGapRepair",
    "CapabilityGapDiagnostic",
    "CapabilityGapVerification",
    "capability_gap_confirmation_facts",
    "capability_gap_confirmation_stop",
    "capability_gap_confirmed_in_context",
    "capability_gap_next_action",
    "capability_gap_stop",
    "check_capability_gap",
    "fixed_window_association_facts",
    "longitudinal_representation_facts",
    "metadata_continuous_association_options",
    "stay_level_representation_facts",
    "threshold_grouping_expressible",
]
