"""Compile reviewed plan decisions into typed StudyContext updates.

The browser must never turn a UI action into a synthetic paragraph for the LLM
to reinterpret.  This owner compiles either a genuine whole-plan review action
or a structured Agent-plan decision.  Internal method choices remain
system-owned and never become extra instructions the researcher must write.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

from easyicu.research_agent.contracts.trajectory_design import (
    TrajectoryDesignError,
    executable_trajectory_coordinates,
    normalize_trajectory_design,
)
from easyicu.research_agent.research_context.concept_hints import classify_variable
from easyicu.research_agent.schema import AggregationRule, EndpointSpec, ResearchContext
from easyicu.webserver import primary_cohort
from easyicu.webserver.study_scientific_configuration import ScientificConfiguration


class PlanDecisionError(ValueError):
    """A rendered plan choice cannot be compiled for the bound plan."""

    def __init__(
        self, code: str, message: str, *, details: Mapping[str, Any] | None = None
    ):
        super().__init__(message)
        self.code = code
        self.details = dict(details or {})


@dataclass(frozen=True)
class CompiledPlanDecision:
    patch: Dict[str, Any]
    display_label_en: str
    display_label_zh: str
    next_action: str


@dataclass(frozen=True)
class CompiledAgentPlanConfiguration:
    """Typed StudyContext projection of decisions already made by the Agent."""

    patch: Dict[str, Any]
    runtime_finding_codes: tuple[str, ...]


_AGENT_COMPILED_RUNTIME_FINDINGS = frozenset(
    {
        "PRIMARY_POPULATION_EXECUTION_OWNER_MISSING",
        "POST_BASELINE_EXPOSURE_TIMING_NOT_CLOSED",
        "REPEATED_STAY_IDENTITY_UNAVAILABLE",
        "REPEATED_STAY_METHOD_NOT_DECLARED",
        "REPEATED_STAY_DEDUP_UNDECLARED",
        "SURVIVAL_LANDMARK_OWNER_NOT_SEALED",
        "TRAJECTORY_LONGITUDINAL_OWNER_NOT_SEALED",
    }
)
#: Runtime findings the reviewer records for the reader without asking any
#: owner to execute something: complete-case refits that keep exactly the
#: primary model's rows restate its estimate, and are documented, not counted
#: as robustness (research_agent/planning/scientific_review.py).  Nothing
#: closes them, so they never make a reviewed plan uncompilable.
_DOCUMENTED_RUNTIME_FINDINGS = frozenset({"COMPLETE_CASE_SENSITIVITY_REPEATS_PRIMARY"})
#: The review facts distinguish a host-fixed association variance from a plan
#: without a dependence estimator. The former retains the population and
#: compiles clustering; the latter needs the first-stay population.
_ONE_STAY_POPULATION_FINDING = "REPEATED_STAY_METHOD_NOT_DECLARED"
#: The reviewer hands this finding to the host only for a trajectory plan that
#: clusters one value per stay of coordinates the signed fixed-window owner can
#: model; its closure is the study's declared trajectory design.
_TRAJECTORY_OWNER_FINDING = "TRAJECTORY_LONGITUDINAL_OWNER_NOT_SEALED"
_TRAJECTORY_WINDOW_FIELDS = ("window_start_hours", "window_end_hours", "grid_width_hours")
#: The reviewer hands this finding to the host only for a survival plan that
#: names the landmark survival suite with coordinates that close from host
#: owners; its closure is the study's declared survival design.
_SURVIVAL_OWNER_FINDING = "SURVIVAL_LANDMARK_OWNER_NOT_SEALED"
#: The suite's landmark is the plan's timing design, so the same declaration
#: closes the post-baseline timing gap the review reports beside it.
_TIMING_FINDING = "POST_BASELINE_EXPOSURE_TIMING_NOT_CLOSED"
# The host, never a review artifact, marks the timing finding as the
# researcher's choice when no landmark can close it (B2); the card shows
# only marked timing questions.
RESEARCHER_CHOICE_LANDMARK_UNAVAILABLE = "landmark_unavailable"


_AGGREGATION_SUFFIXES = ("_first", "_last", "_min", "_max", "_mean", "_sum")
#: Reader qualifier for a window operation on the exposure coordinate.
_AGGREGATION_LABELS = {
    "first": ("first value", "首次值"),
    "last": ("last value", "末次值"),
    "min": ("minimum", "最低值"),
    "max": ("maximum", "最高值"),
    "mean": ("mean", "平均值"),
    "sum": ("total", "累计值"),
}


def _reader_labels(concept: str, aggregation: str | None = None) -> tuple[str, str]:
    """English and Chinese reader names for one concept coordinate.

    Every concept is named by the shared catalog -- its dictionary name, else
    the head of its catalog description -- and an uncatalogued concept keeps
    its id.  No concept carries a label written for one study.  A window
    operation qualifies a measurement; on a boolean status it only means
    "present in the window", which the status name already says.
    """

    from easyicu.concept.catalog import CONCEPT_DESCRIPTIONS, CONCEPT_DICTIONARY

    name_en = name_zh = concept
    entry = CONCEPT_DICTIONARY.get(concept)
    description = CONCEPT_DESCRIPTIONS.get(concept)
    if entry:
        name_en = str(entry[0] or concept)
        name_zh = str((entry[1] if len(entry) > 1 else "") or name_en)
        if len(entry) > 2 and str(entry[2] or "").strip() == "boolean":
            aggregation = None
    elif description:
        name_en = str(description[0] or "").split(":", 1)[0].strip() or concept
        head_zh = str((description[1] if len(description) > 1 else "") or "")
        name_zh = head_zh.split("：", 1)[0].split(":", 1)[0].strip() or name_en
    if aggregation in _AGGREGATION_LABELS:
        qualifier_en, qualifier_zh = _AGGREGATION_LABELS[aggregation]
        return f"{name_en} ({qualifier_en})", f"{name_zh}（{qualifier_zh}）"
    return name_en, name_zh


def _source_concept(materialized: Any, *, field: str) -> str:
    value = str(materialized or "").strip()
    if not value:
        raise PlanDecisionError(
            "plan_decision_coordinate_missing",
            f"The reviewed plan does not declare {field}.",
            details={"field": field},
        )
    for suffix in _AGGREGATION_SUFFIXES:
        if value.endswith(suffix) and len(value) > len(suffix):
            return value[: -len(suffix)]
    return value


def _source_coordinate(materialized: Any, *, field: str) -> tuple[str, str | None]:
    """Return a source concept and only an explicitly encoded aggregation."""

    value = str(materialized or "").strip()
    concept = _source_concept(value, field=field)
    for suffix in _AGGREGATION_SUFFIXES:
        if value.endswith(suffix) and len(value) > len(suffix):
            return concept, suffix[1:]
    return concept, None


def _grouping_source_column(
    materialized: Any, exposure_groups: Sequence[Mapping[str, Any]] | None,
) -> Any:
    """The measured column a grouped exposure's groups are formed from.

    A grouped variable (``<concept>_group_<id>``) is no source concept: the
    study prepares the measurement its rules read, and the run forms the
    groups again from the question that states them.  A grouping read from
    more than one measured column has no single exposure to prepare.
    """

    rows = [
        row for row in (exposure_groups or ())
        if isinstance(row, Mapping) and row.get("variable") == materialized
    ]
    if not rows:
        return materialized
    columns = rows[0].get("source_columns")
    if not isinstance(columns, Mapping) or len(columns) != 1:
        raise PlanDecisionError(
            "agent_plan_grouped_exposure_source_unresolved",
            "The grouped exposure is not formed from exactly one measured column.",
            details={"variable": str(materialized)},
        )
    return str(next(iter(columns.values())))


def _agent_primary_source_coordinate(
    materialized: Any, *, fixed_window: bool, study: Mapping[str, Any],
) -> tuple[str, str | None]:
    """Resolve one Agent-selected exposure through case-neutral ICU policy.

    A structured Plan may still name a row-level concept. Preserve an exact
    operation from the plan coordinate, existing configuration, or a directly
    named measurement in the research question; disagreement fails closed.
    Only an otherwise unbound fixed-window ordinal proposal uses the existing
    ``max_or_last`` owner default. A table-summary default such as median/IQR
    must never substitute for a requested maximum measurement.
    """

    from easyicu.research_agent.contracts.host_derivations import (
        host_derivation_producing,
    )
    from easyicu.webserver.study_intent import explicit_exposure_aggregation

    concept, aggregation = _source_coordinate(
        materialized, field="primary exposure"
    )
    if host_derivation_producing(concept) is not None:
        # A declared host derivation already publishes one window reading per
        # stay (for the strict KDIGO stage: "any positive wins, stage 0 needs an
        # observed complete negative").  No per-concept aggregation applies, and
        # ``<column>_max`` would name a column nothing materializes.
        return concept, None
    configuration = ScientificConfiguration.inspect(study)
    existing = (
        configuration.primary_exposure_aggregation()
        if configuration.executable_primary_exposure() == concept else None
    )
    question = str(study.get("question") or "").strip()
    requested = (
        explicit_exposure_aggregation(question, concept_id=concept)
        if question else None
    )
    operations = {
        value for value in (
            aggregation, existing,
            requested.aggregation if requested is not None else None,
        ) if value
    }
    if len(operations) > 1:
        raise PlanDecisionError(
            "agent_plan_exposure_aggregation_conflict",
            "The plan's exposure operation conflicts with its bound question or configuration.",
            details={"concept": concept, "operations": sorted(operations)},
        )
    if operations:
        return concept, next(iter(operations))
    if aggregation is not None or not fixed_window:
        return concept, aggregation
    hint = classify_variable(concept, "float64")
    if hint.aggregation_default == AggregationRule.MAX_LAST:
        return concept, "max"
    return concept, None


def _selected_design(plan: Mapping[str, Any]) -> Mapping[str, Any]:
    selection = plan.get("design_selection")
    candidates = selection.get("candidates") if isinstance(selection, Mapping) else None
    if not isinstance(candidates, Sequence) or isinstance(candidates, (str, bytes)):
        raise PlanDecisionError(
            "plan_decision_design_missing",
            "The reviewed plan has no selected design.",
        )
    selected = [
        item
        for item in candidates
        if isinstance(item, Mapping) and item.get("disposition") == "selected"
    ]
    if len(selected) != 1:
        raise PlanDecisionError(
            "plan_decision_design_ambiguous",
            "The reviewed plan must declare exactly one selected design.",
        )
    return selected[0]


def _primary_requirement(plan: Mapping[str, Any]) -> Mapping[str, Any]:
    matches: list[Mapping[str, Any]] = []
    steps = plan.get("steps")
    if isinstance(steps, Sequence) and not isinstance(steps, (str, bytes)):
        for step in steps:
            requirements = (
                step.get("model_requirements") if isinstance(step, Mapping) else None
            )
            if not isinstance(requirements, Sequence) or isinstance(
                requirements, (str, bytes)
            ):
                continue
            matches.extend(
                item
                for item in requirements
                if isinstance(item, Mapping) and item.get("analysis_role") == "primary"
            )
    if len(matches) != 1:
        raise PlanDecisionError(
            "plan_decision_primary_model_ambiguous",
            "The reviewed plan must declare exactly one primary model requirement.",
        )
    return matches[0]


def proposed_adjustment_set(plan: Mapping[str, Any]) -> list[str]:
    """Project the exact, bounded covariate roster from the primary model."""

    requirement = _primary_requirement(plan)
    raw = requirement.get("covariates")
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return []
    result: list[str] = []
    for value in raw:
        concept = str(value or "").strip()
        if concept and concept not in result:
            result.append(concept)
    return result


def decision_is_resolved(study: Mapping[str, Any], decision_code: str) -> bool:
    """Return whether the StudyContext already carries a typed human choice."""

    if decision_code == _SURVIVAL_OWNER_FINDING:
        from easyicu.webserver.landmark_survival_runtime_projection import validate_landmark_survival_declaration

        try:
            return validate_landmark_survival_declaration(study) is not None
        except ValueError:
            return False
    if decision_code == "COMPLETE_CASE_SENSITIVITY_REPEATS_PRIMARY":
        confirmations = study.get("confirmations")
        return (
            isinstance(confirmations, Mapping)
            and confirmations.get("plan_robustness_analysis_only") is True
        )
    return ScientificConfiguration.inspect(study).decision_is_resolved(decision_code)


def pending_authorization_questions(
    study: Mapping[str, Any], questions: Any
) -> list[Dict[str, Any]]:
    """Keep unresolved review questions in their original evidence order."""

    if not isinstance(questions, Sequence) or isinstance(questions, (str, bytes)):
        return []
    result: list[Dict[str, Any]] = []
    for raw in questions:
        if not isinstance(raw, Mapping):
            continue
        code = str(raw.get("code") or "").strip()
        if not code or decision_is_resolved(study, code):
            continue
        result.append(dict(raw))
    return result


def _landmark_axis_columns(outcome: str) -> Dict[str, str]:
    """The host follow-up columns a landmark on ``outcome`` is analysed on."""

    event_time = "death_time_hours" if outcome == "death" else f"{outcome}_time"
    # ``los_icu`` ends at ICU discharge.  It cannot stand in for the hospital
    # follow-up axis of an in-hospital mortality analysis: a stay may leave the
    # ICU alive and still die before hospital discharge.  Issue the required
    # owner coordinate here; data readiness will fail closed until a source-bound
    # follow-up contract materializes it.
    observation_duration = (
        "hospital_followup_time_hours"
        if outcome == "death"
        else f"{outcome}_followup_time_hours"
    )
    return {
        "event_time": event_time,
        "observation_duration": observation_duration,
        "observation_duration_unit": "hours",
    }


def landmark_followup_axis_available(outcome: str) -> bool:
    """Whether the host materializes the follow-up axis a landmark on ``outcome`` needs.

    Only in-hospital death has a source-bound follow-up column today
    (``hospital_followup_time_hours``).  A landmark on any other outcome would
    name a column no owner produces, and the launch gate would refuse the
    compiled study with no way on (B2, 11-19 walk: mort_28d).  The question
    and post-baseline landmarks already apply this rule by outcome.
    """

    return _landmark_axis_columns(outcome)["observation_duration"] == "hospital_followup_time_hours"


def landmark_unavailable_timing_question(
    study: Mapping[str, Any], agent_plan: Mapping[str, Any], finding_codes: Sequence[str],
) -> Dict[str, Any] | None:
    """The timing choice the researcher makes when no landmark can close it (B2).

    The reviewer leaves an Agent-selected temporal design to the host
    compiler.  When the outcome has no host follow-up axis that compiler
    refuses, so the same finding becomes the researcher's choice on the
    existing timing card (descriptive, or re-extract for a time-varying
    model) instead of a paused review with no way on.
    """

    if _TIMING_FINDING not in {str(code) for code in finding_codes}:
        return None
    if decision_is_resolved(study, _TIMING_FINDING):
        return None
    try:
        outcome = _timing_coordinates(agent_plan)["outcome"]
        if landmark_followup_axis_available(outcome):
            return None
        context = plan_decision_context(agent_plan, _TIMING_FINDING, study)
    except PlanDecisionError:
        return None
    return {
        "code": _TIMING_FINDING,
        "question": (
            "A 24-hour landmark is not available for this outcome. Choose how the "
            "exposure window should align with outcome follow-up."
        ),
        "decision_context": context,
        "researcher_choice": RESEARCHER_CHOICE_LANDMARK_UNAVAILABLE,
    }


def landmark_timing_specification(
    *, outcome: str, landmark_hours: float, spec_id: str
) -> Dict[str, Any]:
    """The executable landmark timing sensitivity, with host-owned columns.

    All routes that close a post-baseline timing gap -- an Agent-selected
    landmark before planning or after review, and one stated in the question
    -- compile to this one shape, so neither invents a follow-up column name.
    """

    if not landmark_followup_axis_available(outcome):
        # Every landmark producer compiles through here: none may issue a
        # follow-up column that data readiness would later refuse (B2).
        raise PlanDecisionError(
            "agent_plan_landmark_not_compilable",
            "No owner materializes the follow-up axis a landmark on this outcome needs.",
            details={"outcome": outcome},
        )
    columns = _landmark_axis_columns(outcome)
    return {
        "spec_id": spec_id,
        "axis": "timing",
        "strategy": "landmark",
        "execution_variables": [
            columns["event_time"],
            columns["observation_duration"],
        ],
        "landmark_hours": landmark_hours,
        "require_alive_at_landmark": True,
        "exclude_negative_event_times": True,
        "event_time_variable": columns["event_time"],
        "observation_duration_variable": columns["observation_duration"],
        "observation_duration_unit": columns["observation_duration_unit"],
    }


#: The question-stated and Agent-selected landmark share this runtime owner.
QUESTION_LANDMARK_HOURS = 24.0
AGENT_POST_BASELINE_LANDMARK_SPEC_ID = "agent_post_baseline_landmark_24h"


def post_baseline_landmark_configuration(
    *, study: Mapping[str, Any], context: ResearchContext,
) -> Dict[str, Any] | None:
    """Close a first-day association's timing before its first plan exists.

    Read the review's classification, then require a window the hospital-death
    landmark actually closes. No question text or proposed method is evidence
    for this rule. Every existing timing choice keeps its authority.
    """

    from easyicu.research_agent.planning.scientific_review import post_baseline_exposure
    from easyicu.research_agent.research_context.materialization_window import (
        column_window_from_label,
        host_materialization_window_hours,
    )
    from easyicu.research_agent.research_context.temporal_semantics import normalise_time_anchor

    configuration = ScientificConfiguration.inspect(study)
    design = study.get("analysis_design")
    if not isinstance(design, Mapping) or design.get("analysis_family") != "association_study":
        return None
    if context.target_outcome != "death" or context.endpoint is None or context.endpoint.kind != "binary":
        return None
    if any(
        str(key).startswith("plan_timing_") and value is True
        for key, value in (study.get("confirmations") or {}).items()
    ) or any(spec.axis == "timing" for spec in configuration.sensitivity_specs()):
        return None
    preferences = context.user_preferences
    if preferences is not None and (
        preferences.landmark_hours is not None
        or preferences.timing_and_design
        or any(spec.axis == "timing" for spec in preferences.sensitivity_specs)
    ):
        return None
    if not post_baseline_exposure(context)[0]:
        return None
    descriptor = context.variable(str(context.primary_exposure or ""))
    if descriptor is None:
        return None
    definition = descriptor.clinical_definition
    if definition is not None and definition.definition_time_anchor and (
        normalise_time_anchor(definition.definition_time_anchor) != "icu_admission"
    ):
        return None
    own_window = column_window_from_label(descriptor.analysis_window)
    if own_window is not None:
        if (
            own_window.anchor != "icu_admission"
            or own_window.start_hours is None or own_window.start_hours < 0
            or own_window.end_hours is None
            or own_window.end_hours <= own_window.start_hours
        ):
            return None
        end = own_window.end_hours
    else:
        end = host_materialization_window_hours(context)
    if end is None or not 0 < end <= QUESTION_LANDMARK_HOURS:
        return None
    return agent_post_baseline_landmark_patch(study)


def agent_post_baseline_landmark_patch(study: Mapping[str, Any]) -> Dict[str, Any]:
    """The exact StudyContext patch of the host's agent 24 h landmark.

    One owner for its value: the launch rule above writes it and the raw Demo
    choice follows only this patch (demo_planning_authority.follow_launch_timing).
    """

    configuration = ScientificConfiguration.inspect(study)
    return {
        "sensitivity_specs": configuration.replace_sensitivity(
            axis="timing",
            replacement=landmark_timing_specification(
                outcome="death", landmark_hours=QUESTION_LANDMARK_HOURS,
                spec_id=AGENT_POST_BASELINE_LANDMARK_SPEC_ID,
            ),
        ),
        "confirmations": configuration.merge_confirmations(
            plan_timing_landmark_24h=True,
            plan_timing_descriptive_only=False,
            plan_timing_time_varying=False,
        ),
    }


def record_post_baseline_landmark(
    *, study: Mapping[str, Any], materialization_study: Mapping[str, Any],
    primary_exposure: str | None, target: str | None, endpoint: EndpointSpec | None, database: str,
) -> Mapping[str, Any]:
    """Apply the rule once, where launch has resolved all exposure bindings.

    A zero-row context uses the same concept descriptors as planning/review;
    the outer window is the launch owner's coordinate. Saved setup, plan-card
    bindings and metadata-only proposals all arrive here. Only the timing is
    persisted; a metadata-only exposure remains a proposal for plan review.
    """

    design = study.get("analysis_design")
    if (
        not isinstance(design, Mapping) or design.get("analysis_family") != "association_study"
        or not primary_exposure or target != "death" or endpoint is None
    ):
        return study
    import json
    import pandas as pd

    from easyicu.research_agent.research_context.builder import build_research_context
    from easyicu.webserver import study_contexts

    context = build_research_context(
        research_question="", cohort_name="launch_timing", database=database,
        cohort=pd.DataFrame({name: pd.Series(dtype="float64") for name in {primary_exposure, target}}),
        primary_exposure=primary_exposure, target_outcome=target, endpoint=endpoint,
        user_preferences={"data_constraints": json.dumps({
            "materialization_window": {
                **dict(materialization_study.get("time_window") or {}),
                "role": "outer_observation_window",
            },
        })},
    )
    patch = post_baseline_landmark_configuration(study=study, context=context)
    if patch is None:
        return study
    authority: Dict[str, Any] = {}
    if study.get("demo_planning_authority_ref"):
        # The confirmed raw Demo choice follows this host-derived timing only.
        from easyicu.research_agent.authority.filesystem import AuthorityFilesystemError
        from easyicu.webserver import dataio

        from .demo_planning_authority import follow_launch_timing

        try:
            followed = follow_launch_timing(study, patch)
        except (ValueError, OSError, dataio.ExportCohortError, AuthorityFilesystemError) as exc:
            # An unreadable or damaged receipt is a stale choice, never a crash.
            raise ValueError("demo_planning_authority_stale") from exc
        patch = {**patch, "demo_planning_authority_ref": followed}
        authority["_server_demo_planning_authority_write"] = True
    if (
        not study.get("id") or study.get("revision") is None
        or study_contexts.get_context(str(study["id"])) is None
    ):
        # A study this launch was handed but the store does not hold (a
        # synthesized benchmark or CLI context) gets the timing in memory.
        return {**dict(study), **patch}
    # A concurrent researcher edit wins. Propagate the revision conflict so
    # this launch cannot continue on stale scientific coordinates.
    from easyicu.webserver.launch_study_updates import upsert_launch_context

    return upsert_launch_context(study,
        {"id": study["id"], **patch}, active=True,
        expected_revision=int(study["revision"]), require_revision=True,
        lifecycle_write=False, _server_agent_landmark_decision=True, **authority,
    )


def question_landmark_configuration(
    *, study: Mapping[str, Any], user_message: str
) -> Dict[str, Any] | None:
    """Persist a landmark the researcher stated in their own words.

    A question that says "24 小时 landmark" has already chosen the timing
    design.  Without this the first candidate is planned with no timing, the
    review reports ``POST_BASELINE_EXPOSURE_TIMING_NOT_CLOSED``, the host then
    compiles this same landmark from the plan, and a second planning round
    starts.  Compiling it up front changes no decision: it is the design the
    researcher wrote, in the shape the Agent route would produce.

    It compiles nothing it would have to guess: only the 24-hour landmark on
    in-hospital death (the host follow-up contract), never over an existing
    timing choice, a descriptive design, or an exposure window that outlasts
    the landmark.  Returns the StudyContext patch, or ``None``.
    """

    from easyicu.webserver.study_intent import (
        explicit_landmark_hours,
        explicit_outcome_concepts,
    )

    if explicit_landmark_hours(user_message) != QUESTION_LANDMARK_HOURS:
        return None
    configuration = ScientificConfiguration.inspect(study)
    specs = study.get("sensitivity_specs")
    if isinstance(specs, Sequence) and not isinstance(specs, (str, bytes)) and any(
        isinstance(spec, Mapping) and str(spec.get("axis") or "").strip() == "timing"
        for spec in specs
    ):
        return None
    design = study.get("analysis_design")
    if isinstance(design, Mapping) and (
        str(design.get("analysis_family") or "") == "descriptive_epidemiology"
    ):
        return None
    execution = study.get("execution_concepts")
    configured_outcome = (
        str(execution.get("outcome") or "").strip()
        if isinstance(execution, Mapping)
        else ""
    )
    if configured_outcome:
        if configured_outcome != "death":
            return None
    elif "death" not in explicit_outcome_concepts(user_message):
        return None
    window = study.get("time_window")
    if isinstance(window, Mapping) and window.get("hours") not in (None, ""):
        try:
            if float(window.get("hours")) > QUESTION_LANDMARK_HOURS:
                return None
        except (TypeError, ValueError):
            return None
    specification = landmark_timing_specification(
        outcome="death",
        landmark_hours=QUESTION_LANDMARK_HOURS,
        spec_id="question_landmark_24h",
    )
    return {
        "sensitivity_specs": configuration.replace_sensitivity(
            axis="timing", replacement=specification
        ),
        "confirmations": configuration.merge_confirmations(
            plan_timing_landmark_24h=True,
            plan_timing_descriptive_only=False,
            plan_timing_time_varying=False,
        ),
    }


def _timing_coordinates(plan: Mapping[str, Any]) -> Dict[str, str]:
    requirement = _primary_requirement(plan)
    _selected_design(plan)
    exposure_materialized = str(requirement.get("exposure_source") or "").strip()
    outcome_materialized = str(requirement.get("outcome") or "").strip()
    exposure = _source_concept(exposure_materialized, field="primary exposure")
    outcome = _source_concept(outcome_materialized, field="outcome")
    return {
        "exposure": exposure,
        "outcome": outcome,
        "exposure_materialized": exposure_materialized,
        "outcome_materialized": outcome_materialized,
        **_landmark_axis_columns(outcome),
    }


#: Estimators that close a temporal design by themselves; a plan that selects
#: one is not given the host's landmark on its window.
_OWN_TEMPORAL_ESTIMATORS = frozenset(
    {"time_varying_exposure_model", "signed_target_trial_suite"}
)


def _selects_own_temporal_estimator(plan: Mapping[str, Any]) -> bool:
    steps = plan.get("steps")
    if not isinstance(steps, Sequence) or isinstance(steps, (str, bytes)):
        return False
    return any(
        str(step.get("method") or "").strip().casefold().split("(", 1)[0].strip()
        in _OWN_TEMPORAL_ESTIMATORS
        for step in steps
        if isinstance(step, Mapping)
    )


def _fixed_24h_landmark_candidate(
    plan: Mapping[str, Any],
    study: Mapping[str, Any] | None = None,
) -> bool:
    """Recognize a fixed-window design the 24-hour landmark closes.

    The landmark is the host's closure of an exposure read over ICU hours
    0-24: it is offered when the StudyContext's window is 24 hours and the
    selected design does not close its timing with an estimator of its own
    (a time-varying exposure model, a target trial).  No exposure earns the
    choice by its name, and neither does a design: the design id is the
    Planner's own slug.  pilot1 (10-22) planned a landmark as
    ``landmark_age_adjusted_association`` and a first-day maximum's design
    as ``adjusted_linear_k_association``.  The review routes the timing gap
    of any selected design to this host closure, so a slug test refused
    both and the card offered no way on.
    """

    _selected_design(plan)
    _timing_coordinates(plan)
    if _selects_own_temporal_estimator(plan):
        return False
    window = study.get("time_window") if isinstance(study, Mapping) else None
    if not isinstance(window, Mapping):
        return False
    try:
        hours = float(window.get("hours"))
    except (TypeError, ValueError):
        return False
    return hours == 24.0


def _planned_window_for_agent_landmark(
    study: Mapping[str, Any],
) -> Dict[str, Any] | None:
    """The window a study without a declared one was planned on, else ``None``.

    Only the Agent-plan compiler reads this: the researcher's own landmark
    choice still requires a declared window.  The value is the launch owner's
    standing window, never a second copy of its default.
    """

    from easyicu.webserver.research_launch_scientific import (
        launch_materialization_window,
    )

    raw = study.get("time_window")
    if raw is not None and not (isinstance(raw, Mapping) and not raw):
        return None
    return launch_materialization_window(study)


_ENDPOINT_DECISION = "OUTCOME_DEFINITION_UNRESOLVED"


_AUTHORIZATION_DECISION_SPECS: Mapping[str, Mapping[str, Any]] = {
    "ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE": {
        "options": (
            {
                "option_id": "analysis_results_only",
                "kind": "decision",
                "confirmation_key": "plan_robustness_analysis_only",
                "label_en": "Analysis results only",
                "label_zh": "只要分析结果",
                "effect_en": (
                    "Record that no independent sensitivity variant is available on this data "
                    "and generate an approvable analysis-only plan."
                ),
                "effect_zh": (
                    "记录当前数据缺少独立敏感性分析的局限，并生成可批准的仅分析计划。"
                ),
                "requirement_en": "The final report will explicitly state this robustness limitation.",
                "requirement_zh": "最终报告将明确说明这项稳健性分析局限。",
                "display_label_en": "Analysis results only (robustness limitation recorded)",
                "display_label_zh": "只要分析结果（已记录稳健性分析局限）",
                "next_action": "replan",
            },
            {
                "option_id": "add_variables_new_version",
                "kind": "prefill",
                "label_en": "Add variables, generate a new study version",
                "label_zh": "补充变量，生成新的研究版本",
                "effect_en": (
                    "Put a prefilled request in the message box to add variables or change "
                    "extraction for a new study version."
                ),
                "effect_zh": (
                    "在输入框填入补充变量与提取变更的请求，核对后发送以创建新研究版本。"
                ),
                "requirement_en": "Nothing is sent automatically; review and edit the request first.",
                "requirement_zh": "不会自动发送，请先核对并补充所需变量。",
                "draft_en": (
                    "Add the variables needed for an independent sensitivity analysis "
                    "(such as ICU length of stay or additional baseline covariates) and "
                    "generate a new study version: "
                ),
                "draft_zh": (
                    "请补充可运行独立敏感性分析所需的变量（例如 ICU 住院时长或更多基线变量），"
                    "并生成新的研究版本："
                ),
            },
        ),
    },
    "ROBUSTNESS_AXES_TOO_NARROW": {
        "options": (
            {
                "option_id": "analysis_results_only",
                "kind": "decision",
                "confirmation_key": "plan_robustness_analysis_only",
                "label_en": "Analysis results only",
                "label_zh": "只要分析结果",
                "effect_en": (
                    "Record narrower robustness coverage as a limitation and generate an "
                    "approvable analysis-only plan."
                ),
                "effect_zh": (
                    "将稳健性分析维度较窄记为局限，并生成可批准的仅分析计划。"
                ),
                "requirement_en": "The final report will explicitly state the narrower robustness coverage.",
                "requirement_zh": "最终报告将明确说明稳健性分析维度较窄的局限。",
                "display_label_en": "Analysis results only (narrower robustness recorded)",
                "display_label_zh": "只要分析结果（已记录稳健性维度局限）",
                "next_action": "replan",
            },
            {
                "option_id": "add_variables_new_version",
                "kind": "prefill",
                "label_en": "Add variables, generate a new study version",
                "label_zh": "补充变量，生成新的研究版本",
                "effect_en": (
                    "Put a prefilled request in the message box to add supported sensitivity "
                    "variables or axes in a new study version."
                ),
                "effect_zh": (
                    "在输入框填入补充敏感性分析变量或维度的请求，核对后发送以创建新研究版本。"
                ),
                "requirement_en": "Nothing is sent automatically; review and edit the request first.",
                "requirement_zh": "不会自动发送，请先核对并补充所需变量。",
                "draft_en": (
                    "Add variables or supported sensitivity axes for a new study version "
                    "and regenerate the plan: "
                ),
                "draft_zh": (
                    "请补充可支持的敏感性分析变量或维度，创建新的研究版本并重新生成计划："
                ),
            },
        ),
    },
    "UNADJUSTED_ASSOCIATION_NOT_ARTICLE_GRADE": {
        "options": (
            {
                "option_id": "keep_descriptive_only",
                "kind": "decision",
                "confirmation_key": "plan_unadjusted_analysis_only",
                "label_en": "Keep unadjusted descriptive analysis",
                "label_zh": "保留未调整的描述性分析",
                "effect_en": (
                    "Record the unadjusted descriptive scope and generate an approvable "
                    "analysis-only plan."
                ),
                "effect_zh": (
                    "记录未调整描述性分析局限，并生成可批准的仅分析计划。"
                ),
                "requirement_en": "The report states that the primary comparison is unadjusted.",
                "requirement_zh": "报告将明确说明主比较未做混杂调整。",
                "display_label_en": "Keep unadjusted analysis (descriptive limitation recorded)",
                "display_label_zh": "保留未调整分析（已记录描述性局限）",
                "next_action": "replan",
            },
            {
                "option_id": "add_adjustment_new_version",
                "kind": "prefill",
                "label_en": "Add adjustment variables in a new study version",
                "label_zh": "在新研究版本中增加调整变量",
                "effect_en": (
                    "Put a prefilled request in the message box to specify baseline "
                    "adjustment covariates in a new study version."
                ),
                "effect_zh": (
                    "在输入框填入添加基线调整协变量的请求，核对后发送。"
                ),
                "requirement_en": "Nothing is sent automatically; specify the covariates before sending.",
                "requirement_zh": "不会自动发送，请先填写需要调整的基线变量。",
                "draft_en": (
                    "Create a new study version with clinically timed baseline adjustment "
                    "covariates: "
                ),
                "draft_zh": (
                    "请创建新的研究版本，并按基线时序加入以下调整协变量："
                ),
            },
        ),
    },
    "ADJUSTMENT_RATIONALE_OR_TIMING_UNBOUND": {
        "options": (
            {
                "option_id": "accept_adjustment_limitation",
                "kind": "decision",
                "confirmation_key": "plan_adjustment_limitation_accepted",
                "label_en": "Analysis results only (record adjustment limitation)",
                "label_zh": "只要分析结果（记录协变量局限）",
                "effect_en": (
                    "Record that covariate rationale/baseline timing is unbound and generate "
                    "an approvable analysis-only plan."
                ),
                "effect_zh": (
                    "记录协变量混杂理由或基线时间定位未完整绑定的局限，并生成可批准的仅分析计划。"
                ),
                "requirement_en": "The report explicitly states the residual-confounding limitation.",
                "requirement_zh": "报告将明确说明残余混杂与基线时间定位局限。",
                "display_label_en": "Analysis results only (adjustment limitation recorded)",
                "display_label_zh": "只要分析结果（已记录调整变量局限）",
                "next_action": "replan",
            },
            {
                "option_id": "record_covariate_rationale_new_version",
                "kind": "prefill",
                "label_en": "Specify rationale and baseline timing in a new version",
                "label_zh": "在新版本中补充协变量理由与基线时间",
                "effect_en": (
                    "Put a prefilled request in the message box to record clinical rationales "
                    "and baseline timing for each covariate."
                ),
                "effect_zh": (
                    "在输入框填入补充各协变量临床理由与基线时间定位的请求。"
                ),
                "requirement_en": "Nothing is sent automatically; review before sending.",
                "requirement_zh": "不会自动发送，请核对后发送。",
                "draft_en": (
                    "Record the confounding rationale and pre-time-zero baseline timing for "
                    "each exact adjustment covariate in a new study version: "
                ),
                "draft_zh": (
                    "请在新研究版本中为每个调整协变量补充混杂理由与时间零点前的基线定位："
                ),
            },
        ),
    },
    "POPULATION_SCOPE_AMENDMENT_DECLARED": {
        "options": (
            {
                "option_id": "accept_population_scope_amendment",
                "kind": "decision",
                "confirmation_key": "plan_population_scope_amendment_accepted",
                "label_en": "Accept declared population scope change",
                "label_zh": "接受已声明的人群范围变更",
                "effect_en": (
                    "Record acceptance of the declared descriptive population amendment "
                    "and generate an approvable plan with this limitation noted."
                ),
                "effect_zh": (
                    "记录对已声明人群范围变更的确认，并在报告局限中说明该变更。"
                ),
                "requirement_en": "The report notes that the descriptive result uses the amended population.",
                "requirement_zh": "报告将说明该描述性结果对应变更后的人群范围。",
                "display_label_en": "Accept declared population amendment",
                "display_label_zh": "已接受声明的人群范围变更",
                "next_action": "replan",
            },
            {
                "option_id": "restore_original_population",
                "kind": "prefill",
                "label_en": "Restore original study population",
                "label_zh": "恢复原定研究人群",
                "effect_en": (
                    "Put a prefilled request in the message box to restore the original "
                    "population scope in a revised plan."
                ),
                "effect_zh": (
                    "在输入框填入恢复原定人群范围并修订计划的请求。"
                ),
                "requirement_en": "Nothing is sent automatically; review before sending.",
                "requirement_zh": "不会自动发送，请核对后发送。",
                "draft_en": (
                    "Revise the plan to restore the original study population scope without "
                    "amending the descriptive cohort."
                ),
                "draft_zh": (
                    "请修订计划，恢复原定研究人群范围，不更改描述性结果的队列范围。"
                ),
            },
        ),
    },
    "QUESTION_UNCERTAINTY_UNRESOLVED": {
        "options": (
            {
                "option_id": "specify_confidence_level",
                "kind": "prefill",
                "label_en": "Specify exact confidence interval level (e.g. 95% CI)",
                "label_zh": "明确置信区间水平（如 95% 置信区间）",
                "effect_en": (
                    "Put a prefilled request in the message box stating the exact confidence "
                    "level to report."
                ),
                "effect_zh": (
                    "在输入框填入明确置信区间水平的请求，核对后发送。"
                ),
                "requirement_en": "Clarifies the question before regenerating the plan.",
                "requirement_zh": "明确题面要求后再重新生成计划。",
                "draft_en": (
                    "Please report 95% confidence intervals (not cardiac index) for the "
                    "primary estimates and regenerate the plan."
                ),
                "draft_zh": (
                    "请为主要估计报告 95% 置信区间（指置信区间而非心指数），并重新生成计划。"
                ),
            },
            {
                "option_id": "omit_confidence_intervals",
                "kind": "prefill",
                "label_en": "Report point estimates without confidence intervals",
                "label_zh": "只报告点估计，不报告置信区间",
                "effect_en": (
                    "Put a prefilled request in the message box to report counts/point "
                    "estimates without confidence intervals."
                ),
                "effect_zh": (
                    "在输入框填入不报告置信区间、仅报告点估计/计数的请求。"
                ),
                "requirement_en": "Clarifies the question before regenerating the plan.",
                "requirement_zh": "明确题面要求后再重新生成计划。",
                "draft_en": (
                    "Do not report confidence intervals; report point estimates and counts "
                    "only, and regenerate the plan."
                ),
                "draft_zh": (
                    "不需要报告置信区间，只报告点估计和计数，并重新生成计划。"
                ),
            },
        ),
    },
    "REQUESTED_DOSE_RESPONSE_NOT_ESTIMABLE": {
        "options": (
            {
                "option_id": "compare_two_levels",
                "kind": "prefill",
                "label_en": "Ask for the two-level comparison instead",
                "label_zh": "改为比较两个暴露水平",
                "effect_en": (
                    "Put a prefilled request in the message box to reframe the question "
                    "around the two available exposure levels."
                ),
                "effect_zh": (
                    "在输入框填入改为比较两个暴露水平的请求，核对后发送。"
                ),
                "requirement_en": "A two-level contrast cannot stand in for a dose-response gradient.",
                "requirement_zh": "两水平对比不能替代剂量反应梯度，需明确修订问题。",
                "draft_en": (
                    "Revise the research question to estimate the comparison between the two "
                    "exposure levels instead of a dose-response gradient, and regenerate the plan."
                ),
                "draft_zh": (
                    "请将研究问题改为比较当前暴露的两个水平（不做剂量反应梯度），并重新生成计划。"
                ),
            },
            {
                "option_id": "use_graded_exposure",
                "kind": "prefill",
                "label_en": "Use a graded or continuous exposure in a new study version",
                "label_zh": "在新研究版本中改用分级或连续暴露",
                "effect_en": (
                    "Put a prefilled request in the message box to select a continuous or "
                    "multi-level exposure variable."
                ),
                "effect_zh": (
                    "在输入框填入指定连续或至少三水平有序暴露变量的请求。"
                ),
                "requirement_en": "Dose-response estimation requires at least three ordered levels or a continuous exposure.",
                "requirement_zh": "剂量反应估计至少需要三个有序水平或连续暴露。",
                "draft_en": (
                    "Create a new study version using a continuous or multi-level ordered "
                    "exposure for the dose-response analysis: "
                ),
                "draft_zh": (
                    "请在新研究版本中改用以下连续或至少三水平有序暴露变量来做剂量反应分析："
                ),
            },
        ),
    },
    "PRIMARY_EXPOSURE_TIME_ANCHOR_MISMATCH": {
        "options": (
            {
                "option_id": "adopt_owner_clinical_anchor",
                "kind": "prefill",
                "label_en": "Adopt the concept owner's clinical definition anchor",
                "label_zh": "采用概念所有者发布的临床定义锚点",
                "effect_en": (
                    "Put a prefilled request in the message box to align the study's time "
                    "zero with the exposure concept's published anchor."
                ),
                "effect_zh": (
                    "在输入框填入使研究时间零点与暴露概念临床定义锚点一致的请求。"
                ),
                "requirement_en": "Aligns declared time zero with the executable exposure definition.",
                "requirement_zh": "使声明的时间零点与可执行暴露定义保持一致。",
                "draft_en": (
                    "Update the study's declared clinical time zero to match the primary "
                    "exposure concept's published clinical-definition anchor, then regenerate the plan."
                ),
                "draft_zh": (
                    "请将研究声明的时间零点调整为与主暴露概念发布的临床定义锚点一致，然后重新生成计划。"
                ),
            },
            {
                "option_id": "revise_exposure_anchor_new_version",
                "kind": "prefill",
                "label_en": "Use another exposure definition in a new study version",
                "label_zh": "在新研究版本中更换匹配的暴露定义",
                "effect_en": (
                    "Put a prefilled request in the message box to choose a new exposure "
                    "definition matching your declared clinical time zero."
                ),
                "effect_zh": (
                    "在输入框填入更换与目标时间零点匹配的暴露定义的请求。"
                ),
                "requirement_en": "Preserves your intended clinical time zero with a matching concept.",
                "requirement_zh": "保留目标时间零点并更换与之匹配的暴露定义。",
                "draft_en": (
                    "Keep my declared clinical time zero and create a new study version "
                    "with an exposure definition anchored to that time zero: "
                ),
                "draft_zh": (
                    "请保留我声明的时间零点，并在新的研究版本中改用锚定该时间零点的暴露定义："
                ),
            },
        ),
    },
    "PRIMARY_EXPOSURE_TIME_ANCHOR_UNVERIFIED": {
        "options": (
            {
                "option_id": "adopt_owner_clinical_anchor",
                "kind": "prefill",
                "label_en": "Align time zero with the bound exposure window",
                "label_zh": "使时间零点与绑定暴露的定义对齐",
                "effect_en": (
                    "Put a prefilled request in the message box to align declared time zero "
                    "with the exposure's verified anchor."
                ),
                "effect_zh": (
                    "在输入框填入对齐研究时间零点与暴露锚点的请求。"
                ),
                "requirement_en": "Resolves the unverified anchor before regenerating the plan.",
                "requirement_zh": "解决未核实的时间锚点后再重新生成计划。",
                "draft_en": (
                    "Align the study's declared clinical time zero with the bound primary "
                    "exposure definition anchor, then regenerate the plan."
                ),
                "draft_zh": (
                    "请将研究声明的时间零点与当前主暴露概念已核实的定义锚点对齐，然后重新生成计划。"
                ),
            },
            {
                "option_id": "revise_exposure_anchor_new_version",
                "kind": "prefill",
                "label_en": "Use a verified anchored exposure in a new study version",
                "label_zh": "在新研究版本中改用带核实锚点的暴露定义",
                "effect_en": (
                    "Put a prefilled request in the message box to choose an exposure "
                    "concept with a verified clinical-definition anchor."
                ),
                "effect_zh": (
                    "在输入框填入改用带已核实临床锚点暴露定义的请求。"
                ),
                "requirement_en": "Preserves your intended clinical time zero in a new study version.",
                "requirement_zh": "在新研究版本中保留目标时间零点。",
                "draft_en": (
                    "Create a new study version with a primary exposure concept whose "
                    "clinical-definition anchor matches my declared time zero: "
                ),
                "draft_zh": (
                    "请在新研究版本中改用临床定义锚点与我声明的时间零点一致的主暴露概念："
                ),
            },
        ),
    },
    "STUDY_TIME_ZERO_MISMATCH": {
        "options": (
            {
                "option_id": "align_time_zero_to_window",
                "kind": "prefill",
                "label_en": "Use the observation window's start as time zero",
                "label_zh": "以观察窗起点作为研究时间零点",
                "effect_en": (
                    "Put a prefilled request in the message box to set study time zero to "
                    "the materialized observation window's origin."
                ),
                "effect_zh": (
                    "在输入框填入将研究时间零点设为已物化观察窗起点的请求。"
                ),
                "requirement_en": "Aligns the declared time zero with the data's measurement origin.",
                "requirement_zh": "使声明的时间零点与数据观察窗起点一致。",
                "draft_en": (
                    "Set the study's time zero to the materialized observation window's "
                    "origin (ICU admission) and regenerate the plan."
                ),
                "draft_zh": (
                    "请将研究时间零点设为已物化观察窗的起点（入 ICU 时刻），并重新生成计划。"
                ),
            },
            {
                "option_id": "revise_window_start_new_version",
                "kind": "prefill",
                "label_en": "Re-extract windows from the declared time zero",
                "label_zh": "按声明的时间零点重新提取观察窗",
                "effect_en": (
                    "Put a prefilled request in the message box to create a new study "
                    "version whose windows count from the declared time zero."
                ),
                "effect_zh": (
                    "在输入框填入按声明的时间零点重新提取数据并创建新研究版本的请求。"
                ),
                "requirement_en": "Requires a new extraction anchored to your declared time zero.",
                "requirement_zh": "需要按声明的时间零点重新提取数据。",
                "draft_en": (
                    "Keep my declared time zero and prepare a new study version whose "
                    "observation windows count from that time zero: "
                ),
                "draft_zh": (
                    "请保留我声明的时间零点，并在新的研究版本中按该时间零点重新提取观察窗："
                ),
            },
        ),
    },
    "COMPLETE_CASE_SENSITIVITY_REPEATS_PRIMARY": {
        "options": (
            {
                "option_id": "analysis_results_only",
                "kind": "decision",
                "confirmation_key": "plan_robustness_analysis_only",
                "label_en": "Remove duplicate sensitivity and run analysis results only",
                "label_zh": "移除重复敏感性分析并只要分析结果",
                "effect_en": (
                    "Remove the complete-case sensitivity that repeats the primary "
                    "model, record the narrower robustness limitation, and generate "
                    "an approvable analysis-only plan."
                ),
                "effect_zh": (
                    "移除与主模型重复的完全病例敏感性分析，记录稳健性覆盖局限，并生成可批准的仅分析计划。"
                ),
                "requirement_en": "The final report explicitly states the robustness limitation.",
                "requirement_zh": "最终报告将明确说明这项稳健性分析局限。",
                "display_label_en": "Remove duplicate sensitivity (analysis results only)",
                "display_label_zh": "已移除重复敏感性分析（只要分析结果）",
                "next_action": "replan",
            },
            {
                "option_id": "add_variables_new_version",
                "kind": "prefill",
                "label_en": "Add variables for an independent sensitivity in a new version",
                "label_zh": "在新研究版本中补充独立敏感性分析变量",
                "effect_en": (
                    "Put a prefilled request in the message box to add variables "
                    "supporting an independent sensitivity axis."
                ),
                "effect_zh": (
                    "在输入框填入补充独立敏感性分析变量的请求，核对后发送以创建新研究版本。"
                ),
                "requirement_en": "Nothing is sent automatically; review before sending.",
                "requirement_zh": "不会自动发送，请先核对并补充所需变量。",
                "draft_en": (
                    "Remove the duplicating complete-case sensitivity and add variables "
                    "needed for an independent sensitivity analysis in a new study version: "
                ),
                "draft_zh": (
                    "请移除重复的完全病例敏感性分析，并在新的研究版本中补充可运行独立敏感性分析的变量："
                ),
            },
        ),
    },
    "SCIENTIFIC_CAPABILITY_NOT_REPORTABLE": {
        "options": (
            {
                "option_id": "downgrade_to_analysis_results_only",
                "kind": "decision",
                "confirmation_key": "plan_capability_analysis_only",
                "target_execution_tier": "first_result",
                "label_en": "Downgrade to analysis results only",
                "label_zh": "降级为只要分析结果",
                "effect_en": (
                    "Switch this run to the analysis-only execution tier, record the "
                    "capability downgrade limitation, and generate an approvable "
                    "analysis-only plan without manuscript delivery."
                ),
                "effect_zh": (
                    "将本次运行降级为仅输出分析结果的执行层级，记录科学能力降级局限，"
                    "并生成可批准的仅分析计划（不生成论文）。"
                ),
                "requirement_en": (
                    "Counts toward analysis completion only; manuscript, publication, "
                    "and paper authority stay withheld and the report states the downgrade."
                ),
                "requirement_zh": (
                    "仅计入分析完成，不会标记为可成稿、可发表或获论文授权，且报告会明确说明此次降级。"
                ),
                "display_label_en": "Downgrade to analysis results only (capability downgrade recorded)",
                "display_label_zh": "降级为只要分析结果（已记录能力降级局限）",
                "next_action": "replan",
            },
            {
                "option_id": "regenerate_with_registered_capability",
                "kind": "prefill",
                "label_en": "Regenerate with a registered reportable capability",
                "label_zh": "改用已注册的可报告分析能力并重新规划",
                "effect_en": (
                    "Put a prefilled request in the message box to revise the plan to "
                    "use a registered typed capability with a deterministic scientific "
                    "validator."
                ),
                "effect_zh": (
                    "在输入框填入改用带确定性科学校验器的已注册分析能力并重新生成计划的请求。"
                ),
                "requirement_en": "Nothing is sent automatically; review and edit the request first.",
                "requirement_zh": "不会自动发送，请先核对并补充所需修改。",
                "draft_en": (
                    "Revise the plan to use a registered reportable scientific "
                    "capability with a deterministic validator while preserving my "
                    "research question, and regenerate the plan: "
                ),
                "draft_zh": (
                    "请在保留原研究问题的前提下，将计划修订为使用带确定性科学校验器的"
                    "已注册可报告分析能力，并重新生成计划："
                ),
            },
        ),
    },
    "SURVIVAL_LANDMARK_OWNER_NOT_SEALED": {
        "options": (
            {
                "option_id": "supply_survival_landmark_coordinates",
                "kind": "prefill",
                "label_en": "Specify survival horizon, landmark and covariates",
                "label_zh": "指定生存随访时限、landmark 与协变量",
                "effect_en": (
                    "Put a prefilled request in the message box to supply the fixed-horizon "
                    "mortality endpoint, landmark hour and baseline covariates."
                ),
                "effect_zh": (
                    "在输入框填入固定时限死亡结局、landmark 起点和基线协变量的请求。"
                ),
                "requirement_en": "Seals the survival landmark coordinates before regenerating the plan.",
                "requirement_zh": "补齐生存分析坐标后再重新生成计划。",
                "draft_en": (
                    "For the survival analysis, specify the fixed-horizon mortality outcome, "
                    "landmark hour, follow-up duration, and baseline covariates as follows: "
                ),
                "draft_zh": (
                    "生存分析请按以下固定时限死亡结局、landmark 小时数、随访时长和基线协变量设置："
                ),
            },
            {
                "option_id": "use_alternative_outcome_design",
                "kind": "prefill",
                "label_en": "Switch to a supported binary outcome association design",
                "label_zh": "改用支持的二分类结局关联设计",
                "effect_en": (
                    "Put a prefilled request in the message box to revise the plan to a "
                    "binary mortality association design instead of survival."
                ),
                "effect_zh": (
                    "在输入框填入改为二分类结局关联分析的请求。"
                ),
                "requirement_en": "Replaces the unsealed survival suite with a supported estimator.",
                "requirement_zh": "用当前可直接执行的关联分析替代未封存的生存组件。",
                "draft_en": (
                    "Revise the study design to evaluate the binary mortality association "
                    "instead of a landmark survival model, and regenerate the plan."
                ),
                "draft_zh": (
                    "请将研究设计改为二分类死亡结局的关联分析（不使用生存模型），并重新生成计划。"
                ),
            },
        ),
    },
}

#: Grouped forward-action patterns for Class-A analysis-validity blockers that
#: cannot be repaired by the Planner loop alone.  Every option is non-waivable
#: (``kind="prefill"``): analysis validity remains blocked until the study or
#: data configuration changes, while the card always offers concrete next steps.
_CLASS_A_FORWARD_ACTION_PATTERNS: Mapping[str, Mapping[str, Any]] = {
    "sealed_cohort_retention": {
        "question_en": (
            "The primary model cannot be validly evaluated on the sealed cohort "
            "due to missingness or insufficient evaluable rows. Choose how to "
            "revise the study."
        ),
        "options": (
            {
                "option_id": "simplify_covariate_roster",
                "kind": "prefill",
                "label_en": "Drop high-missingness covariates in a new study version",
                "label_zh": "在新研究版本中移除高缺失协变量",
                "effect_en": (
                    "Put a prefilled request in the message box to keep only "
                    "well-observed covariates and regenerate the plan."
                ),
                "effect_zh": (
                    "在输入框填入移除高缺失协变量并重新规划的请求，核对后发送。"
                ),
                "requirement_en": "Preserves complete-case evaluability without fabricating values.",
                "requirement_zh": "在保证模型可估计的前提下不虚构缺失数据。",
                "draft_en": (
                    "Create a new study version that removes the high-missingness "
                    "covariate(s) causing low model retention, keep the primary "
                    "exposure and outcome, and regenerate the plan: "
                ),
                "draft_zh": (
                    "请创建新的研究版本，移除导致可评估样本不足的高缺失协变量，"
                    "保留主暴露与主结局，然后重新生成计划："
                ),
            },
            {
                "option_id": "broaden_cohort_or_switch_descriptive",
                "kind": "prefill",
                "label_en": "Broaden cohort or switch to a descriptive audit",
                "label_zh": "放宽人群范围或改为描述性分析",
                "effect_en": (
                    "Put a prefilled request in the message box to broaden cohort "
                    "eligibility or summarize observed variables descriptively."
                ),
                "effect_zh": (
                    "在输入框填入放宽人群条件或改为描述性/缺失率核查的请求。"
                ),
                "requirement_en": "Nothing is sent automatically; review before sending.",
                "requirement_zh": "不会自动发送，请先核对后发送。",
                "draft_en": (
                    "Broaden the cohort eligibility criteria or switch to a descriptive "
                    "measurement/outcome summary on this dataset, then regenerate the plan: "
                ),
                "draft_zh": (
                    "请放宽人群筛选条件，或改为在当前数据集上进行描述性汇总与缺失核查，再重新生成计划："
                ),
            },
        ),
    },
    "cohort_time_zero_ordering": {
        "question_en": (
            "Cohort eligibility or its recorded window is not proven decided by "
            "the plan's time zero. Choose how to align eligibility and time zero."
        ),
        "options": (
            {
                "option_id": "align_eligibility_to_time_zero",
                "kind": "prefill",
                "label_en": "Restrict cohort eligibility to baseline criteria before time zero",
                "label_zh": "将人群筛选限定在时间零点之前",
                "effect_en": (
                    "Put a prefilled request in the message box to keep only eligibility "
                    "criteria decided at or before time zero and re-prepare the export."
                ),
                "effect_zh": (
                    "在输入框填入仅使用时间零点前可判定的条件并重新准备数据的请求。"
                ),
                "requirement_en": "Prevents immortal-time and post-baseline selection bias.",
                "requirement_zh": "避免不朽时间偏倚和基线后选择偏倚。",
                "draft_en": (
                    "Update the cohort eligibility criteria so every inclusion/exclusion "
                    "criterion is decided by time zero (remove post-time-zero stay-length "
                    "or late-window filters), re-prepare the export, and regenerate the plan."
                ),
                "draft_zh": (
                    "请修改人群纳入排除条件，使所有筛选均在时间零点前确定（移除时间零点后的住院时长或晚窗条件），"
                    "重新准备数据并重新生成计划。"
                ),
            },
            {
                "option_id": "move_time_zero_to_landmark",
                "kind": "prefill",
                "label_en": "Move time zero to a later landmark after eligibility is decided",
                "label_zh": "将研究时间零点后移至条件确定的 landmark",
                "effect_en": (
                    "Put a prefilled request in the message box to set a later landmark "
                    "time zero once all eligibility criteria are known."
                ),
                "effect_zh": (
                    "在输入框填入将时间零点后移至所有入组条件确定的时点并重新规划的请求。"
                ),
                "requirement_en": "Keeps your intended cohort criteria with valid follow-up alignment.",
                "requirement_zh": "在保留人群条件的同时保证时间零点对齐。",
                "draft_en": (
                    "Keep the stated cohort criteria, move the study's time zero to a "
                    "landmark hour at or after eligibility is decided, re-prepare the "
                    "export, and regenerate the plan: "
                ),
                "draft_zh": (
                    "请保留当前人群条件，将研究时间零点后移至入组条件完全确定后的 landmark 时点，"
                    "重新准备数据并重新生成计划："
                ),
            },
        ),
    },
    "source_data_or_variable_gap": {
        "question_en": (
            "A required concept, ICD source, baseline item, subgroup, or adjustment "
            "variable is unavailable or unverified in the bound data source. Choose "
            "how to revise the study."
        ),
        "options": (
            {
                "option_id": "substitute_available_concept_or_source",
                "kind": "prefill",
                "label_en": "Choose an available variable or data source in a new version",
                "label_zh": "在新研究版本中更换可用变量或数据源",
                "effect_en": (
                    "Put a prefilled request in the message box to select a supported "
                    "concept or another verified database."
                ),
                "effect_zh": (
                    "在输入框填入改用当前数据源支持的变量或更换已核验数据库的请求。"
                ),
                "requirement_en": "Never fabricates unobserved measurements or unverified codes.",
                "requirement_zh": "不会虚构无记录测量值或未经核验的编码。",
                "draft_en": (
                    "Replace the unavailable or unverified variable/source requirement "
                    "with a source-supported variable or verified database in a new study "
                    "version, then regenerate the plan: "
                ),
                "draft_zh": (
                    "请在新的研究版本中将缺失或未核验的变量/数据源条件替换为当前数据支持的变量或已核验数据库，"
                    "然后重新生成计划："
                ),
            },
            {
                "option_id": "drop_unavailable_requirement",
                "kind": "prefill",
                "label_en": "Revise the question to omit the unavailable requirement",
                "label_zh": "修订研究问题，去掉不可用的变量或条件",
                "effect_en": (
                    "Put a prefilled request in the message box to update the question "
                    "scope without the missing concept, subgroup, or adjustment."
                ),
                "effect_zh": (
                    "在输入框填入修订问题范围、移除不可用变量/亚组/调整项的请求。"
                ),
                "requirement_en": "Nothing is sent automatically; review before sending.",
                "requirement_zh": "不会自动发送，请先核对后发送。",
                "draft_en": (
                    "Revise the study question and scope to omit the unavailable variable, "
                    "baseline item, subgroup, or ICD filter, and regenerate the plan: "
                ),
                "draft_zh": (
                    "请修订研究问题与范围，移除当前数据不可用的变量、基线项、亚组或 ICD 条件，然后重新生成计划："
                ),
            },
        ),
    },
    "unsupported_design_or_runtime": {
        "question_en": (
            "The requested longitudinal trajectory, time-varying runtime, subgroup "
            "route, patient grouping, or data preparation has no executable owner "
            "for this study. Choose a supported alternative."
        ),
        "options": (
            {
                "option_id": "switch_to_supported_design",
                "kind": "prefill",
                "label_en": "Switch to a supported analysis design in a new version",
                "label_zh": "在新研究版本中改用支持的分析设计",
                "effect_en": (
                    "Put a prefilled request in the message box to revise the study to "
                    "an executable supported family, fixed landmark, or supported preparation."
                ),
                "effect_zh": (
                    "在输入框填入改用当前可执行分析设计、固定 landmark 或受支持数据准备方式的请求。"
                ),
                "requirement_en": "Uses a verified runtime owner without silent fallback.",
                "requirement_zh": "改用经验证的可执行组件，不进行静默降级。",
                "draft_en": (
                    "Revise the study to use a supported executable design (such as a "
                    "fixed-window landmark/association design, first-stay single-row "
                    "cohort, or supported preparation policy), then regenerate the plan: "
                ),
                "draft_zh": (
                    "请将研究调整为受支持的可执行设计（例如固定窗 landmark/关联设计、每例首次入住队列或受支持的数据准备策略），"
                    "然后重新生成计划："
                ),
            },
            {
                "option_id": "drop_unsupported_element",
                "kind": "prefill",
                "label_en": "Remove the unsupported design element and regenerate",
                "label_zh": "移除暂不支持的设计项并重新规划",
                "effect_en": (
                    "Put a prefilled request in the message box to drop the unsupported "
                    "time-varying sensitivity, subgroup, or trajectory requirement."
                ),
                "effect_zh": (
                    "在输入框填入移除暂不支持的时变敏感性、亚组或轨迹要求并重新生成计划的请求。"
                ),
                "requirement_en": "Nothing is sent automatically; review before sending.",
                "requirement_zh": "不会自动发送，请先核对后发送。",
                "draft_en": (
                    "Remove the unsupported design element from the study request and "
                    "regenerate the plan on the supported primary analysis: "
                ),
                "draft_zh": (
                    "请从研究要求中移除暂不支持的设计项，保留受支持的主分析并重新生成计划："
                ),
            },
        ),
    },
    "descriptive_uncertainty_mismatch": {
        "question_en": (
            "The requested descriptive confidence-interval method cannot be bound on "
            "this cohort without violating unit-independence authority. Choose how to "
            "proceed."
        ),
        "options": (
            {
                "option_id": "accept_supported_interval_or_counts_only",
                "kind": "prefill",
                "label_en": "Use the source-supported interval method (or counts only)",
                "label_zh": "改用当前数据支持的置信区间方法（或仅报告计数比例）",
                "effect_en": (
                    "Put a prefilled request in the message box to accept patient-clustered "
                    "intervals or counts/proportions without intervals."
                ),
                "effect_zh": (
                    "在输入框填入采用患者聚类置信区间或仅报告计数与比例的请求。"
                ),
                "requirement_en": "Never substitutes a requested CI method silently.",
                "requirement_zh": "不会静默替换您要求的置信区间方法。",
                "draft_en": (
                    "Update the question to accept the source-supported uncertainty method "
                    "(patient-clustered intervals when patient grouping is available, or "
                    "counts and proportions without intervals), and regenerate the plan."
                ),
                "draft_zh": (
                    "请更新研究问题，改为采用当前数据源支持的置信区间方法（有患者分组时按患者聚类，否则仅报告计数与比例），"
                    "然后重新生成计划。"
                ),
            },
            {
                "option_id": "restrict_one_stay_per_patient",
                "kind": "prefill",
                "label_en": "Restrict to one ICU stay per patient to meet independence",
                "label_zh": "限定每位患者仅保留一次 ICU 入住以满足独立性",
                "effect_en": (
                    "Put a prefilled request in the message box to keep each patient's "
                    "first ICU stay when the source verifies patient ordering."
                ),
                "effect_zh": (
                    "在输入框填入限定每位患者首次 ICU 入住以支持独立样本置信区间的请求。"
                ),
                "requirement_en": "Requires verified patient/first-stay ordering in the source.",
                "requirement_zh": "需要数据源提供经核验的患者与首次入住顺序。",
                "draft_en": (
                    "Restrict the cohort to each patient's first ICU stay so rows are "
                    "independent and the requested confidence interval method can execute, "
                    "then regenerate the plan."
                ),
                "draft_zh": (
                    "请将队列限定为每位患者的首次 ICU 入住，使观测行满足独立性以执行所请求的置信区间方法，然后重新生成计划。"
                ),
            },
        ),
    },
    "plan_revision_known_gap": {
        "question_en": (
            "The plan could not automatically add a requested occurrence or coverage "
            "step under the revision guard. Choose how to revise the plan."
        ),
        "options": (
            {
                "option_id": "request_explicit_occurrence_step",
                "kind": "prefill",
                "label_en": "Generate a fresh plan including the requested occurrence step",
                "label_zh": "重新生成包含暴露发生率步骤的完整计划",
                "effect_en": (
                    "Put a prefilled request in the message box to generate a fresh plan "
                    "with an explicit study-cohort exposure occurrence table."
                ),
                "effect_zh": (
                    "在输入框填入重新生成包含研究队列暴露发生率分布步骤的计划请求。"
                ),
                "requirement_en": "Preserves your original question and data source.",
                "requirement_zh": "保留原始研究问题与数据来源。",
                "draft_en": (
                    "Generate a fresh candidate plan that includes a study-cohort exposure "
                    "occurrence/prevalence table alongside the primary analysis."
                ),
                "draft_zh": (
                    "请重新生成一份完整候选计划，在主分析之外加入研究队列的暴露发生率/分布汇总表。"
                ),
            },
            {
                "option_id": "narrow_question_to_primary_estimand",
                "kind": "prefill",
                "label_en": "Focus the question on the primary estimand only",
                "label_zh": "仅保留主要估计目标并重新规划",
                "effect_en": (
                    "Put a prefilled request in the message box to omit the extra "
                    "occurrence summary requirement."
                ),
                "effect_zh": (
                    "在输入框填入去掉额外暴露发生率汇总要求并重新规划的请求。"
                ),
                "requirement_en": "Nothing is sent automatically; review before sending.",
                "requirement_zh": "不会自动发送，请先核对后发送。",
                "draft_en": (
                    "Focus the research question on the primary estimand without a "
                    "separate exposure-occurrence step, and regenerate the plan."
                ),
                "draft_zh": (
                    "请将研究问题聚焦于主要估计目标，不需要单独的暴露发生率步骤，然后重新生成计划。"
                ),
            },
        ),
    },
}

_CLASS_A_BLOCKER_PATTERN_BY_CODE: Mapping[str, str] = {
    # Pattern 1: sealed_cohort_retention
    "PRIMARY_MODEL_NOT_EVALUABLE_ON_SEALED_COHORT": "sealed_cohort_retention",
    "PRIMARY_MODEL_RETENTION_INSUFFICIENT": "sealed_cohort_retention",
    # Pattern 2: cohort_time_zero_ordering
    "CONCEPT_POPULATION_RECORD_UNREADABLE": "cohort_time_zero_ordering",
    "COHORT_ELIGIBILITY_AFTER_TIME_ZERO": "cohort_time_zero_ordering",
    "COHORT_PREDICATE_DECIDED_AFTER_TIME_ZERO": "cohort_time_zero_ordering",
    "COHORT_PREDICATE_COLUMN_WINDOW_UNRECORDED": "cohort_time_zero_ordering",
    # Pattern 3: source_data_or_variable_gap
    "HOST_ICD_SOURCE_UNVERIFIED": "source_data_or_variable_gap",
    "REQUESTED_CONCEPT_NO_DATA": "source_data_or_variable_gap",
    "ACCEPTED_BASELINE_MATERIALIZATION_MISSING": "source_data_or_variable_gap",
    "PLAN_INPUT_STRUCTURALLY_UNAVAILABLE": "source_data_or_variable_gap",
    "STATED_SUBGROUP_UNAVAILABLE": "source_data_or_variable_gap",
    "STATED_ADJUSTMENT_UNAVAILABLE": "source_data_or_variable_gap",
    # Pattern 4: unsupported_design_or_runtime
    "TRAJECTORY_DESIGN_UNSUPPORTED": "unsupported_design_or_runtime",
    "TRAJECTORY_REPRESENTATION_NOT_LONGITUDINAL": "unsupported_design_or_runtime",
    "PREDICTION_PATIENT_GROUPING_UNAVAILABLE": "unsupported_design_or_runtime",
    "PREDICTION_PATIENT_GROUPING_NOT_CARRIED_BY_TRAJECTORY": "unsupported_design_or_runtime",
    "TIME_VARYING_RUNTIME_UNAVAILABLE": "unsupported_design_or_runtime",
    "STATED_SUBGROUP_UNSUPPORTED": "unsupported_design_or_runtime",
    "DATA_PREPARATION_UNSUPPORTED": "unsupported_design_or_runtime",
    # Pattern 5: descriptive_uncertainty_mismatch
    "QUESTION_DESCRIPTIVE_UNCERTAINTY_NOT_MET": "descriptive_uncertainty_mismatch",
    # Known plan-revision gap fallback
    "REQUESTED_OCCURRENCE_COVERAGE_INCOMPLETE": "plan_revision_known_gap",
}

_AUTHORIZATION_DECISION_SPECS = {
    **_AUTHORIZATION_DECISION_SPECS,
    **{
        code: {
            "action_pattern": pattern,
            "question_en": _CLASS_A_FORWARD_ACTION_PATTERNS[pattern]["question_en"],
            "options": _CLASS_A_FORWARD_ACTION_PATTERNS[pattern]["options"],
        }
        for code, pattern in _CLASS_A_BLOCKER_PATTERN_BY_CODE.items()
    },
}


def _projected_authorization_options(decision_code: str) -> list[Dict[str, Any]]:
    """Return UI- and agent-safe option descriptors for one registered decision code."""

    spec = _AUTHORIZATION_DECISION_SPECS.get(decision_code)
    if not spec:
        return []
    projected: list[Dict[str, Any]] = []
    for raw in spec.get("options") or ():
        row: Dict[str, Any] = {
            "option_id": str(raw["option_id"]),
            "kind": str(raw["kind"]),
            "label_en": str(raw["label_en"]),
            "label_zh": str(raw["label_zh"]),
            "effect_en": str(raw["effect_en"]),
            "effect_zh": str(raw["effect_zh"]),
        }
        if raw.get("requirement_en") or raw.get("requirement_zh"):
            row["requirement_en"] = str(raw.get("requirement_en") or "")
            row["requirement_zh"] = str(raw.get("requirement_zh") or "")
        if raw.get("target_execution_tier"):
            row["target_execution_tier"] = str(raw["target_execution_tier"])
        if raw.get("kind") == "prefill":
            row["draft_en"] = str(raw.get("draft_en") or "")
            row["draft_zh"] = str(raw.get("draft_zh") or "")
        projected.append(row)
    return projected


def _requested_endpoint_coordinates(study: Mapping[str, Any]) -> Dict[str, Any]:
    from easyicu.webserver.research_launch_scientific import (
        _metadata_only_planning_coordinates,
        study_design_family,
    )

    source = study.get("data_source")
    database = str(source.get("database") or "").strip() if isinstance(source, Mapping) else ""
    if not database:
        return {}
    configured = ScientificConfiguration.inspect(study).executable_target_outcome()
    try:
        coordinates = _metadata_only_planning_coordinates(
            question=str(study.get("question") or ""), database=database, configured_outcome=configured,
            stated_exposure=str(study.get("primary_exposure") or ""),
            stated_exposure_concept=study.get("primary_exposure_concept"),
            export_path=source.get("path"), analysis_family=study_design_family(study),
            study=study,
        )
    except (KeyError, ValueError):
        return {}
    if configured and coordinates.get("target_outcome") != configured:
        return {"target_outcome": configured, "endpoint": None}
    return coordinates


def endpoint_decision_options(study: Mapping[str, Any]) -> list[Dict[str, str]]:
    """Outcome concepts the study's source can bind as its typed endpoint.

    Preserve the requested outcome. An undefined requested quantity cannot be
    replaced with a menu of unrelated events. With no requested outcome, keep
    the existing event menu for the researcher's endpoint decision.
    """

    from easyicu.concept.catalog import CONCEPT_GROUPS_INTERNAL
    from easyicu.research_agent.acquisition.catalog import (
        build_database_capability_catalog,
    )

    source = study.get("data_source")
    database = str(source.get("database") or "").strip() if isinstance(source, Mapping) else ""
    if not database:
        return []
    coordinates = _requested_endpoint_coordinates(study)
    requested = coordinates.get("target_outcome")
    if requested:
        if coordinates.get("endpoint") is None:
            return []
        label_en, label_zh = _reader_labels(requested, coordinates.get("target_outcome_aggregation"))
        return [{"concept": requested, "label_en": label_en, "label_zh": label_zh}]
    try:
        catalog = build_database_capability_catalog(database)
    except (KeyError, ValueError):
        return []
    roles = {item.concept_id: item.column_role for item in catalog.concepts}
    options: list[Dict[str, str]] = []
    for concept in CONCEPT_GROUPS_INTERNAL.get("outcome", ()):
        if roles.get(concept) != "event_status":
            continue
        label_en, label_zh = _reader_labels(concept)
        options.append({"concept": concept, "label_en": label_en, "label_zh": label_zh})
    return options


_GROUPED_EXPOSURE_CODINGS = frozenset({"binary", "categorical", "ordinal"})


def _primary_exposure_kind(plan: Mapping[str, Any]) -> str:
    """``"grouped"`` when the primary exposure has closed levels, else ``"continuous"``.

    A descriptive result counts the outcome by exposure group, so only a
    grouped exposure has one (exposure_outcome_distribution's closed levels).
    """

    requirement = _primary_requirement(plan)
    levels = requirement.get("exposure_levels")
    if isinstance(levels, Sequence) and not isinstance(levels, (str, bytes)) and len(levels) >= 2:
        return "grouped"
    terms = requirement.get("model_terms")
    for term in terms if isinstance(terms, Sequence) and not isinstance(terms, (str, bytes)) else ():
        if isinstance(term, Mapping) and term.get("role") == "exposure":
            if str(term.get("coding") or "").strip() in _GROUPED_EXPOSURE_CODINGS:
                return "grouped"
            break
    return "continuous"


def timing_options_available(outcome: str, exposure_kind: str) -> tuple[str, ...]:
    """The timing choices that can run for this outcome and exposure (S1437/S1441).

    The landmark and the time-varying model both follow the one host
    follow-up axis (in-hospital death); without it neither runs, and a
    descriptive result needs exposure groups.
    """

    if landmark_followup_axis_available(outcome):
        return ("landmark_24h", "descriptive_only", "time_varying_reextract")
    return ("descriptive_only",) if exposure_kind == "grouped" else ()


def _timing_alternatives(outcome: str, exposure_kind: str) -> list[str]:
    """What does run when the timing choices cannot: the card's prefilled requests."""

    if landmark_followup_axis_available(outcome):
        return []
    return ["use_in_hospital_death", *(["group_exposure"] if exposure_kind == "continuous" else [])]


def plan_decision_context(
    plan: Mapping[str, Any],
    decision_code: str,
    study: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    """Project plan-bound coordinates needed to render one host decision."""

    code = str(decision_code or "").strip()
    if code == _SURVIVAL_OWNER_FINDING and not plan:
        from .survival_plan_decision import propose_survival_landmark

        proposed = propose_survival_landmark(study or {})
        return proposed.model_dump(mode="json") if proposed is not None else {}
    if code == _ENDPOINT_DECISION:
        options = endpoint_decision_options(study or {})
        if not options and _requested_endpoint_coordinates(study or {}).get("target_outcome"):
            return {"endpoint_options": [], "endpoint_definition_unavailable": True}
        return {"endpoint_options": options} if options else {}
    if code in _AUTHORIZATION_DECISION_SPECS:
        spec = _AUTHORIZATION_DECISION_SPECS[code]
        projected_options = _projected_authorization_options(code)
        if not projected_options:
            return {}
        context: Dict[str, Any] = {"options": projected_options}
        pattern = str(spec.get("action_pattern") or "").strip()
        if pattern:
            context["action_pattern"] = pattern
        return context
    if code != "POST_BASELINE_EXPOSURE_TIMING_NOT_CLOSED":
        return {}
    coordinates = _timing_coordinates(plan)
    selected = _selected_design(plan)
    exposure, aggregation = _source_coordinate(
        coordinates["exposure_materialized"], field="primary exposure"
    )
    exposure_en, exposure_zh = _reader_labels(exposure, aggregation)
    outcome_en, outcome_zh = _reader_labels(coordinates["outcome"])
    from easyicu.concept.catalog import CONCEPT_DICTIONARY

    entry = CONCEPT_DICTIONARY.get(exposure) or ()
    unit = str(entry[2] or "").strip() if len(entry) > 2 and entry[2] != "boolean" else ""
    exposure_kind = _primary_exposure_kind(plan)
    return {
        **coordinates,
        "exposure_kind": exposure_kind,
        "exposure_unit": unit,
        "available_options": list(timing_options_available(coordinates["outcome"], exposure_kind)),
        "alternatives": _timing_alternatives(coordinates["outcome"], exposure_kind),
        "exposure_label_en": exposure_en,
        "exposure_label_zh": exposure_zh,
        "outcome_label_en": outcome_en,
        "outcome_label_zh": outcome_zh,
        "time_zero": str(selected.get("time_zero") or "").strip(),
        "observation_window": str(selected.get("observation_window") or "").strip(),
        "timing_profile": (
            "fixed_24h_landmark"
            if _fixed_24h_landmark_candidate(plan, study)
            and landmark_followup_axis_available(coordinates["outcome"])
            else "unspecified_post_baseline"
        ),
    }


def _first_stay_restriction_bound(study: Mapping[str, Any]) -> bool:
    """Return whether the StudyContext keeps one first ICU stay per patient."""

    return primary_cohort.first_icu_stay_only(study.get("cohort"))


#: Whether the study's repeated-stay handling is the system's default rather
#: than the researcher's choice (confirmations; written here).  True when the
#: configuration of a reviewed plan compiles every stay with patient-clustered
#: inference on its own; False once the researcher chooses the handling: the
#: plan decision for repeated stays, a cohort option that keeps each patient's
#: first stay, or a conversation turn that names clustering or the first stay.
#: A study written before the key existed has none, and the card names no
#: default for it.  Host-owned: a conversation patch cannot write it.
REPEATED_STAYS_SYSTEM_DEFAULT = "plan_repeated_stays_system_default"


def repeated_stays_system_default_route(study: Mapping[str, Any]) -> str | None:
    """The system-default repeated-stay route the plan card names, if any.

    ``"patient_clustered"`` while the study keeps every stay with
    patient-clustered inference and the system chose it;
    ``"patient_clustered_per_hospitalization"`` when a declared restriction
    keeps each hospitalization's first stay, so one patient's admissions still
    repeat; a later design or per-patient first stay names none.
    """

    confirmations = study.get("confirmations")
    if (
        not isinstance(confirmations, Mapping)
        or confirmations.get(REPEATED_STAYS_SYSTEM_DEFAULT) is not True
    ):
        return None
    design = study.get("analysis_design")
    design = design if isinstance(design, Mapping) else {}
    if (
        design.get("variance_estimator") != "cluster_robust"
        or design.get("cluster_unit") != "patient"
        or _first_stay_restriction_bound(study)
    ):
        return None
    try:
        per_hospitalization = primary_cohort.first_icu_stay_per_hospitalization_only(
            study.get("cohort")
        )
    except primary_cohort.PrimaryCohortContractError:
        return None
    return "patient_clustered_per_hospitalization" if per_hospitalization else "patient_clustered"


_FIRST_STAY_CRITERION_KINDS = frozenset({"first_icu_stay", "first_icu_stay_per_hospitalization"})


def unlisted_question_population(
    study: Mapping[str, Any], reviewed_population_spec: Any,
) -> list[str]:
    """The question's population restrictions the reviewed population does not list (S1737).

    A condition EasyICU records (sepsis, AKI, mechanical ventilation) is a
    named concept the plan must answer for; any other restriction the
    question states (「在心衰患者中」, "among patients with heart failure")
    has no concept to select on, so the card names it when no population
    criterion quotes it.  Never a silent restriction, never an approval stop.
    """

    from easyicu.webserver.study_intent import stated_population_restrictions

    question = str(study.get("question") or "")
    if not question.strip():
        return []
    rows = (
        reviewed_population_spec.get("criteria")
        if isinstance(reviewed_population_spec, Mapping)
        else None
    )
    quotes = [
        str(quote).lower()
        for row in (rows if isinstance(rows, list) else ())
        if isinstance(row, Mapping)
        for quote in (
            row.get("quote"),
            (row.get("criterion") or {}).get("quote") if isinstance(row.get("criterion"), Mapping) else None,
        )
        if quote
    ]
    return [
        head
        for head, supported in stated_population_restrictions(question)
        if not supported and not any(head.lower() in quote for quote in quotes)
    ][:4]


def unselected_question_conditions(study: Mapping[str, Any], plan: Any) -> list[str]:
    """Recorded conditions the question restricts to that the plan selects on nowhere (S1743).

    The requirement layer answers for a condition only when the run offers its
    column; on an export without it the plan could study every row under a
    sepsis label.  So the card names the condition (with the S1737 line) when
    no cohort predicate reads one of its concepts and no unapplied criterion
    already names it.  Read only; never an approval stop.
    """

    from easyicu.webserver.study_intent import stated_population_conditions

    question = str(study.get("question") or "")
    if not question.strip() or not isinstance(plan, Mapping) or not plan:
        return []
    cohort = plan.get("cohort")
    cohort = cohort if isinstance(cohort, Mapping) else {}
    read = {
        str(predicate.get("concept_id") or "")
        for side in ("inclusion", "exclusion")
        for predicate in (cohort.get(side) if isinstance(cohort.get(side), list) else ())
        if isinstance(predicate, Mapping)
    }
    unapplied = [
        str(text).lower()
        for text in (cohort.get("unapplied_population_criteria") or ())
        if isinstance(text, str)
    ]
    named = []
    for concepts, words in stated_population_conditions(question):
        selected = any(column == concept or column.startswith(concept + "_")
                       for column in read for concept in concepts)
        if not selected and not any(words.lower() in text for text in unapplied) and words not in named:
            named.append(words)
    # An adult population is an age bound: the plan applies it, lists it as not
    # applied, or the study's saved cohort bounds age (S1747).
    adult = _ADULT_POPULATION.search(question)
    saved = study.get("cohort") if isinstance(study.get("cohort"), Mapping) else {}
    if (adult and "age" not in read and saved.get("age_min") is None
            and not any(adult.group(0).lower() in text or "age" in text or "年龄" in text for text in unapplied)):
        named.append(adult.group(0))
    return named[:4]


_ADULT_POPULATION = re.compile(r"成人|成年|\badults?\b", re.IGNORECASE)


def question_population_conflict(study: Mapping[str, Any]) -> list[str]:
    """Recorded conditions the question restricts to, against a recorded all-rows decision (S1743).

    A researcher who recorded that the study takes every input row, while the
    question restricts to a recorded condition, stated two things; the launch
    keeps the recorded decision, so the card names both for the researcher to
    resolve.  Read only.
    """

    from easyicu.webserver.study_intent import stated_population_conditions

    authority = study.get("cohort_eligibility_authority")
    if (not isinstance(authority, Mapping) or authority.get("selection_mode") != "all_input_rows"
            or authority.get("selection_state") not in {"confirmed", "declined"}):
        return []
    return list(dict.fromkeys(words for _concepts, words in stated_population_conditions(
        str(study.get("question") or ""))))[:4]


def unlisted_first_stay_setting(
    study: Mapping[str, Any], reviewed_population_spec: Any,
) -> str | None:
    """The study's first-stay setting when the reviewed population lists none.

    The study's typed cohort setting restricts the population on its own
    (``first_icu_stay`` per patient, ``first_icu_stay_per_hospitalization``
    per admission).  When the plan's reviewed population names no first-stay
    criterion, the card names the setting so the restriction is never silent;
    ``None`` when the study sets neither or the population already lists it.
    """

    cohort = study.get("cohort")
    try:
        if primary_cohort.first_icu_stay_only(cohort):
            scope = "first_icu_stay"
        elif primary_cohort.first_icu_stay_per_hospitalization_only(cohort):
            scope = "first_icu_stay_per_hospitalization"
        else:
            return None
    except primary_cohort.PrimaryCohortContractError:
        return None
    rows = (
        reviewed_population_spec.get("criteria")
        if isinstance(reviewed_population_spec, Mapping)
        else None
    )
    for row in rows if isinstance(rows, list) else ():
        criterion = row.get("criterion") if isinstance(row, Mapping) else None
        if isinstance(criterion, Mapping) and criterion.get("kind") in _FIRST_STAY_CRITERION_KINDS:
            return None
    return scope


#: The design the repeated-stay route compiles: every stay, clustered by patient.
_PATIENT_CLUSTERED_DESIGN = {
    "analysis_unit": "icu_stay",
    "variance_estimator": "cluster_robust",
    "cluster_unit": "patient",
}


def _declared_family_executes_patient_clustering(study: Mapping[str, Any]) -> bool:
    """Ask a declared sealed family's owner whether it runs clustered inference.

    The signed survival and fixed-window owners carry the patient grouping
    into inference and stability resampling. Other families keep their own
    inference contracts.
    """

    from easyicu.webserver.landmark_survival_runtime_projection import (
        survival_family_declared,
        survival_inference_supported,
    )
    from easyicu.webserver.trajectory_runtime_projection import (
        trajectory_family_declared,
        trajectory_inference_supported,
    )

    if survival_family_declared(study):
        return survival_inference_supported(_PATIENT_CLUSTERED_DESIGN)
    if trajectory_family_declared(study):
        return trajectory_inference_supported(_PATIENT_CLUSTERED_DESIGN)
    return True


def repeated_stays_planning_default(
    study: Mapping[str, Any], *, source_groups_stays: bool
) -> Dict[str, Any] | None:
    """The patient-clustered default a first candidate plan is drafted with.

    A plan drafted before the study handles repeated stays is reviewed as
    lacking patient identity, and the compiler then persists this same route
    from it and starts a second plan.  When the bound source already groups
    stays by patient and nobody has chosen the handling, the first plan uses
    the route directly.  ``None`` leaves the study unchanged: a researcher's
    choice, a one-stay population, another analysis unit, or a family that
    cannot run clustered inference.
    """

    from easyicu.webserver import study_contexts

    confirmations = study.get("confirmations")
    confirmations = confirmations if isinstance(confirmations, Mapping) else {}
    design = study.get("analysis_design")
    design = design if isinstance(design, Mapping) else {}
    cohort = study.get("cohort")
    cohort = cohort if isinstance(cohort, Mapping) else {}
    if (
        not source_groups_stays
        or confirmations.get(REPEATED_STAYS_SYSTEM_DEFAULT) is False
        or "plan_repeated_stays_clustered" in confirmations
        or "plan_repeated_stays_first" in confirmations
        or study_contexts.analysis_design_reads_patient_grouping(design)
        or cohort.get("exclude_readmissions") is True
        or _first_stay_restriction_bound(study)
        or str(design.get("analysis_unit") or "icu_stay") != "icu_stay"
        or design.get("variance_estimator") in {"bootstrap", "none_counts_only"}
        or not _declared_family_executes_patient_clustering(study)
    ):
        return None
    merged = ScientificConfiguration.inspect(study).merge_confirmations(
        plan_repeated_stays_first=False, plan_repeated_stays_clustered=True,
    )
    merged[REPEATED_STAYS_SYSTEM_DEFAULT] = True
    return {
        "analysis_design": {**dict(design), **_PATIENT_CLUSTERED_DESIGN},
        "confirmations": merged,
    }


def _one_stay_population_patch(study: Mapping[str, Any]) -> Dict[str, Any]:
    """Keep each patient's first ICU stay; the plan's own steps stay unchanged."""

    configuration = ScientificConfiguration.inspect(study)
    cohort = dict(study.get("cohort") or {})
    cohort["exclude_readmissions"] = True
    current_design = study.get("analysis_design")
    analysis_design = {
        key: value
        for key, value in (
            current_design.items() if isinstance(current_design, Mapping) else ()
        )
        if key != "cluster_unit"
    }
    # One row per patient: patient-clustered variance has nothing left to
    # cluster, and the plan's estimators never executed it.
    analysis_design.update(
        {"analysis_unit": "icu_stay", "variance_estimator": "model_based"}
    )
    return {
        "cohort": cohort,
        "analysis_design": analysis_design,
        "sensitivity_specs": configuration.replace_sensitivity(
            axis="repeated_stays", replacement=None
        ),
        "confirmations": configuration.merge_confirmations(
            plan_repeated_stays_first=True,
            plan_repeated_stays_clustered=False,
            agent_plan_configuration_compiled=True,
        ),
    }


def _patient_cluster_configuration_patch(study: Mapping[str, Any]) -> Dict[str, Any]:
    """Repair host-owned covariance while retaining every population coordinate."""

    configuration = ScientificConfiguration.inspect(study)
    prior = study.get("confirmations")
    prior = prior if isinstance(prior, Mapping) else {}
    confirmations = configuration.merge_confirmations(
        plan_repeated_stays_first=False, plan_repeated_stays_clustered=True,
        agent_plan_configuration_compiled=True,
    )
    if (prior.get("plan_repeated_stays_clustered") is not True
            or prior.get(REPEATED_STAYS_SYSTEM_DEFAULT) is True):
        confirmations[REPEATED_STAYS_SYSTEM_DEFAULT] = True
    return {
        "analysis_design": {**dict(study.get("analysis_design") or {}), **_PATIENT_CLUSTERED_DESIGN},
        "confirmations": confirmations,
    }


def _trajectory_design_configuration(
    study: Mapping[str, Any],
    *,
    codes: tuple[str, ...],
    review_facts: Mapping[str, Any] | None,
    patient_cluster_available: bool,
) -> CompiledAgentPlanConfiguration:
    """Declare the reviewed coordinates as the study's trajectory design.

    The coordinates, the window and grid, and the population are the
    reviewer's published facts for this exact plan, not a second reading of
    it here: the window the question states, or the design owner's default,
    and the cohort predicates the plan states, unchanged.  Facts published
    before the review read a window or a population carry none and keep the
    default window and every stay.  Stability knobs keep the design owner's
    defaults; the web owner validates the declaration.
    """

    from easyicu.webserver.trajectory_runtime_projection import (
        WebScientificRuntimeProjectionError,
        validate_trajectory_design_declaration,
    )

    remaining = set(codes) - {_TRAJECTORY_OWNER_FINDING, "REPEATED_STAY_METHOD_NOT_DECLARED", "REPEATED_STAY_DEDUP_UNDECLARED"}
    # Without source grouping this remains a disclosed limitation; it does
    # not prevent compiling the other coordinates.
    remaining.discard("REPEATED_STAY_IDENTITY_UNAVAILABLE")
    if remaining:
        raise PlanDecisionError(
            "agent_plan_runtime_finding_unsupported",
            "A trajectory design cannot be compiled together with other runtime coordinates.",
            details={"finding_codes": sorted(remaining)},
        )
    if study.get("trajectory_design"):
        raise PlanDecisionError(
            "agent_plan_trajectory_design_already_declared",
            "The study already declares a trajectory design; a plan that does not use it needs a fresh plan, not a second design.",
        )
    representation = (
        review_facts.get("trajectory_representation")
        if isinstance(review_facts, Mapping)
        else None
    )
    coordinates = (
        representation.get("proposed_coordinates")
        if isinstance(representation, Mapping)
        and representation.get("executable") is True
        else None
    )
    if not isinstance(coordinates, list) or not executable_trajectory_coordinates(
        [str(value) for value in coordinates]
    ):
        raise PlanDecisionError(
            "agent_plan_trajectory_coordinates_unavailable",
            "The review publishes no executable trajectory coordinates for this plan.",
        )
    window = representation.get("trajectory_window")
    window_fields = (
        {name: window[name] for name in _TRAJECTORY_WINDOW_FIELDS if name in window}
        if isinstance(window, Mapping) and window.get("executable") is True
        else {}
    )
    population = representation.get("trajectory_population")
    population = population if isinstance(population, Mapping) else {}
    # Criteria the plan states and does not apply select no stay; the
    # design keeps them so the plan on the signed owners states them too.
    unapplied = [
        str(item) for item in population.get("unapplied_criteria") or ()
    ]
    applied = bool(
        population.get("source") == "plan"
        and population.get("executable") is True
    )
    population_field = (
        {
            "population": {
                **(
                    {
                        "inclusion": list(population.get("inclusion") or ()),
                        "exclusion": list(population.get("exclusion") or ()),
                    }
                    if applied
                    else {}
                ),
                **({"unapplied_criteria": unapplied} if unapplied else {}),
            }
        }
        if applied or unapplied
        else {}
    )
    try:
        design = normalize_trajectory_design(
            {
                "coordinate_concepts": [str(value) for value in coordinates],
                **window_fields,
                **population_field,
            }
        )
    except TrajectoryDesignError as exc:
        raise PlanDecisionError(
            "agent_plan_trajectory_design_invalid",
            str(exc),
            details={"field": exc.field, "design_error_code": exc.code},
        ) from exc
    patch: Dict[str, Any] = {
        "analysis_design": {
            "analysis_family": "trajectory_clustering",
            "analysis_unit": "icu_stay",
            "variance_estimator": "model_based",
        },
        "trajectory_design": design,
        "confirmations": ScientificConfiguration.inspect(study).merge_confirmations(
            agent_plan_configuration_compiled=True,
        ),
    }
    patch = _suite_repeated_stays(study, patch, patient_cluster_available=patient_cluster_available, codes=codes)
    try:
        validate_trajectory_design_declaration({**dict(study), **patch})
    except WebScientificRuntimeProjectionError as exc:
        raise PlanDecisionError(
            "agent_plan_trajectory_design_invalid",
            str(exc),
            details={"design_error_code": exc.code},
        ) from exc
    return CompiledAgentPlanConfiguration(
        patch=patch, runtime_finding_codes=tuple(code for code in codes if (
            code == _TRAJECTORY_OWNER_FINDING or patient_cluster_available
            or _first_stay_restriction_bound(study)
        )),
    )


def _survival_design_configuration(
    study: Mapping[str, Any],
    *,
    codes: tuple[str, ...],
    review_facts: Mapping[str, Any] | None,
    first_stay_restricted: bool,
    saved_study_roster: bool = False,
    patient_cluster_available: bool = False,
) -> CompiledAgentPlanConfiguration:
    """Declare the reviewed coordinates as the study's landmark survival design.

    The coordinates are the reviewer's published facts for this exact plan:
    the exposure, the fixed-horizon endpoint with its paired follow-up, the
    landmark at the end of the window the plan was made on, and the plan's
    reviewed roster.  The suite owner validates the declaration, and the next
    plan runs on its signed authority.

    A digest-validated pre-plan click sets ``saved_study_roster`` and supplies
    the saved study's coordinates instead. It preserves their authority and
    metadata; no reviewed plan or covariate rationale is invented.
    """

    from easyicu.outcome_availability import fixed_horizon_mortality_endpoint
    from easyicu.webserver.landmark_survival_runtime_projection import (
        survival_family_declared,
        validate_landmark_survival_declaration,
    )
    from easyicu.webserver.scientific_runtime_projection import (
        WebScientificRuntimeProjectionError,
    )

    remaining = set(codes) - {_SURVIVAL_OWNER_FINDING, _TIMING_FINDING, "REPEATED_STAY_METHOD_NOT_DECLARED", "REPEATED_STAY_DEDUP_UNDECLARED"}
    remaining.discard("REPEATED_STAY_IDENTITY_UNAVAILABLE")
    if remaining:
        raise PlanDecisionError(
            "agent_plan_runtime_finding_unsupported",
            "A survival design cannot be compiled together with other runtime coordinates.",
            details={"finding_codes": sorted(remaining)},
        )
    configuration = ScientificConfiguration.inspect(study)
    timing_specs = [spec for spec in configuration.sensitivity_specs() if spec.axis == "timing"]
    if survival_family_declared(study) and timing_specs and not saved_study_roster:
        try:
            closed = validate_landmark_survival_declaration(study) is not None
        except WebScientificRuntimeProjectionError:
            closed = False
        if closed:
            raise PlanDecisionError(
                "agent_plan_survival_design_already_declared",
                "The study already declares a survival design; a plan that does not use it needs a fresh plan, not a second design.",
            )
    facts = (
        review_facts.get("landmark_survival_suite")
        if isinstance(review_facts, Mapping)
        else None
    )
    if not (
        isinstance(facts, Mapping)
        and facts.get("sealed") is False
        and facts.get("executable") is True
    ):
        raise PlanDecisionError(
            "agent_plan_survival_coordinates_unavailable",
            "The review publishes no executable landmark survival coordinates for this plan.",
        )
    endpoint = fixed_horizon_mortality_endpoint(str(facts.get("event_column") or ""))
    covariates = [str(value) for value in facts.get("covariates") or ()]
    rationales = facts.get("covariate_rationales")
    temporal_roles = facts.get("covariate_temporal_roles")
    try:
        landmark_hours = float(facts.get("landmark_hours"))
    except (TypeError, ValueError):
        landmark_hours = 0.0
    if (
        endpoint is None
        or facts.get("followup_column") != endpoint.followup_concept
        or not covariates
        or not isinstance(rationales, Mapping)
        or not isinstance(temporal_roles, Mapping)
        or (not saved_study_roster and set(rationales) != set(covariates))
        or (not saved_study_roster and set(temporal_roles) != set(covariates))
    ):
        raise PlanDecisionError(
            "agent_plan_survival_coordinates_unavailable",
            "The review's landmark survival coordinates are incomplete for this plan.",
        )

    # The landmark is the end of the window the plan was made on; a study
    # with no declared window declares that window together with it.
    planned_window = _planned_window_for_agent_landmark(study)
    window = planned_window if planned_window is not None else study.get("time_window")
    try:
        window_hours = float(window.get("hours", window.get("observation_hours"))) if isinstance(window, Mapping) else None
    except (TypeError, ValueError):
        window_hours = None
    if window_hours != landmark_hours:
        raise PlanDecisionError(
            "agent_plan_landmark_not_compilable",
            "The survival plan's landmark is not the end of the study's analytic window.",
            details={"landmark_hours": landmark_hours, "time_window_hours": window_hours},
        )
    exposure, aggregation = _agent_primary_source_coordinate(
        facts.get("exposure"), fixed_window=False, study=study,
    )
    configuration = ScientificConfiguration.inspect(study)
    execution = dict(study.get("execution_concepts") or {})
    execution.update(
        {
            "outcome": endpoint.event_concept,
            "primary_exposure": exposure,
            "covariates": list(covariates),
        }
    )
    if aggregation is not None:
        execution["primary_exposure_aggregation"] = aggregation
    else:
        execution.pop("primary_exposure_aggregation", None)
    token = f"{landmark_hours:g}".replace(".", "p")
    landmark = {
        "spec_id": f"agent_plan_survival_landmark_{token}h",
        "axis": "timing",
        "strategy": "landmark",
        "landmark_hours": landmark_hours,
        "require_alive_at_landmark": True,
        "exclude_negative_event_times": True,
        "observation_duration_variable": endpoint.followup_concept,
        "observation_duration_unit": endpoint.followup_unit,
    }
    if timing_specs and not saved_study_roster:
        if len(timing_specs) != 1 or any(
            timing_specs[0].model_dump(mode="json").get(key) != value
            for key, value in landmark.items() if key != "spec_id"
        ):
            raise PlanDecisionError(
                "agent_plan_survival_timing_conflict",
                "The reviewed landmark conflicts with the study's recorded timing rule; retain that rule and revise the plan.",
            )
        landmark = timing_specs[0].model_dump(mode="json")
    confirmations = configuration.merge_confirmations(
        feature_time_window=True,
        extraction_completed=True,
        export_format=True,
        plan_adjustment_set_confirmed=False,
        agent_plan_configuration_compiled=True,
        # The landmark route key; the persisted spec carries its hours.
        plan_timing_landmark_24h=True,
        plan_timing_descriptive_only=False,
        plan_timing_time_varying=False,
    )
    if first_stay_restricted:
        confirmations.update(
            {"plan_repeated_stays_first": True, "plan_repeated_stays_clustered": False}
        )
    patch: Dict[str, Any] = {
        "execution_concepts": execution,
        "covariates": list(covariates),
        "covariate_selection": "exact",
        "covariate_authority": "agent_plan",
        "covariate_rationales": {
            value: str(rationales[value]).strip() for value in covariates if value in rationales
        },
        "covariate_temporal_roles": {
            value: str(temporal_roles[value]).strip() for value in covariates if value in temporal_roles
        },
        "covariate_operationalizations": {value: value for value in covariates},
        "export_format": "parquet",
        "analysis_design": {
            "analysis_family": "survival",
            "analysis_unit": "icu_stay",
            "variance_estimator": "model_based",
        },
        "sensitivity_specs": configuration.replace_sensitivity(
            axis="timing", replacement=landmark
        ),
        "confirmations": confirmations,
    }
    if planned_window is not None:
        patch["time_window"] = planned_window
    patch = _suite_repeated_stays(study, patch, patient_cluster_available=patient_cluster_available, codes=codes)
    if saved_study_roster:
        for key in (
            "covariate_authority", "covariate_rationales", "covariate_temporal_roles",
            "covariate_operationalizations",
        ):
            if key in study:
                patch[key] = study[key]
        patch["confirmations"] = {
            **confirmations,
            "plan_adjustment_set_confirmed": (study.get("confirmations") or {}).get(
                "plan_adjustment_set_confirmed", False,
            ),
        }
    try:
        validate_landmark_survival_declaration({**dict(study), **patch})
    except WebScientificRuntimeProjectionError as exc:
        raise PlanDecisionError(
            "agent_plan_survival_design_invalid",
            str(exc),
            details={"design_error_code": exc.code, **dict(exc.details or {})},
        ) from exc
    return CompiledAgentPlanConfiguration(
        patch=patch,
        runtime_finding_codes=tuple(
            code for code in codes if code in {_SURVIVAL_OWNER_FINDING, _TIMING_FINDING}
            or patient_cluster_available or first_stay_restricted
        ),
    )


def _suite_repeated_stays(
    study: Mapping[str, Any], patch: Dict[str, Any], *,
    patient_cluster_available: bool, codes: Sequence[str],
) -> Dict[str, Any]:
    """Apply the existing default owner; a recorded researcher choice wins."""
    current = dict(study.get("analysis_design") or {})
    if current.get("analysis_unit", "icu_stay") != "icu_stay":
        raise PlanDecisionError("agent_plan_suite_analysis_unit_unsupported", "The signed landmark and fixed-window suites support ICU-stay analysis. Retain the declared analysis unit and revise the study explicitly before using either suite.")
    if not _first_stay_restriction_bound(study):
        patch["analysis_design"].update({
            key: current[key] for key in ("variance_estimator", "cluster_unit") if key in current
        })
        if (study.get("confirmations") or {}).get("plan_repeated_stays_clustered") is True:
            patch["analysis_design"].update(_PATIENT_CLUSTERED_DESIGN)
    candidate = {**dict(study), **patch}
    default = repeated_stays_planning_default(candidate, source_groups_stays=patient_cluster_available)
    if default is not None:
        patch.update(default)
    if not _first_stay_restriction_bound(study):
        required = bool(set(codes) & {"REPEATED_STAY_METHOD_NOT_DECLARED", "REPEATED_STAY_DEDUP_UNDECLARED"})
        clustered = patch["analysis_design"].get("variance_estimator") == "cluster_robust"
        if (required or clustered) and not patient_cluster_available:
            raise PlanDecisionError("agent_plan_patient_grouping_unavailable", "The recorded repeated-stay rule requires verified patient grouping, which this source cannot supply.")
        if required and not clustered:
            raise PlanDecisionError("agent_plan_repeated_stays_choice_unexecutable", "The recorded repeated-stay rule cannot execute on this suite. Supported alternatives are retaining each stay with patient clustering, or a researcher-declared first-stay population.")
    return patch


def compile_agent_plan_configuration(
    *,
    study: Mapping[str, Any],
    agent_plan: Mapping[str, Any],
    runtime_finding_codes: Sequence[str],
    patient_cluster_available: bool,
    first_stay_coordinate_available: bool | None = None,
    review_facts: Mapping[str, Any] | None = None,
    exposure_groups: Sequence[Mapping[str, Any]] | None = None,
) -> CompiledAgentPlanConfiguration:
    """Compile structured Agent decisions into executable study coordinates.

    This is not a user-choice shortcut.  It accepts only runtime gaps published
    by the scientific reviewer, reads only typed fields from the immutable
    Agent plan, and leaves the researcher's natural-language question intact.
    Unsupported or incomplete coordinates fail closed instead of being guessed
    from prose or repaired with a more detailed prompt.  ``review_facts`` are
    the same review's facts; the trajectory route compiles the coordinates
    they publish.  ``exposure_groups`` are the reviewed run's grouping rows
    (``recorded_exposure_group_labels``): a plan that models a grouped
    exposure prepares the measured column its groups are formed from.
    """

    codes = tuple(
        sorted(
            {
                str(value or "").strip()
                for value in runtime_finding_codes
                if str(value or "").strip()
            }
            - _DOCUMENTED_RUNTIME_FINDINGS
        )
    )
    if not codes:
        raise PlanDecisionError(
            "agent_plan_runtime_finding_required",
            "The reviewed plan has no runtime finding owned by this compiler.",
        )
    unsupported = sorted(set(codes) - _AGENT_COMPILED_RUNTIME_FINDINGS)
    if unsupported:
        raise PlanDecisionError(
            "agent_plan_runtime_finding_unsupported",
            "The reviewed plan requires a runtime owner that this compiler does not provide.",
            details={"finding_codes": unsupported},
        )
    # A typed first-stay restriction already answers the repeated-stay finding:
    # the reviewer's question was how to handle repeated ICU stays, and the
    # researcher (or the cohort-eligibility owner on their behalf) closed it by
    # keeping one stay per patient.  Compiling the all-stay clustered route on
    # top of that choice would contradict it, and demanding patient grouping
    # for it would block the remaining runtime findings for no reason.  It is
    # an answer only when the source can prove each patient's first stay:
    # otherwise the compiled plan would be refused at launch.
    first_stay_restricted = _first_stay_restriction_bound(study)
    if first_stay_restricted and first_stay_coordinate_available is not True:
        raise PlanDecisionError(
            "agent_plan_first_stay_coordinate_unavailable",
            "The study keeps each patient's first ICU stay, but the selected source cannot prove which stay came first.",
        )
    if "REPEATED_STAY_IDENTITY_UNAVAILABLE" in codes and first_stay_restricted:
        codes = tuple(
            code for code in codes if code != "REPEATED_STAY_IDENTITY_UNAVAILABLE"
        )
    if _TRAJECTORY_OWNER_FINDING in codes:
        return _trajectory_design_configuration(
            study, codes=codes, review_facts=review_facts,
            patient_cluster_available=patient_cluster_available,
        )
    if _SURVIVAL_OWNER_FINDING in codes:
        return _survival_design_configuration(
            study,
            codes=codes,
            review_facts=review_facts,
            first_stay_restricted=first_stay_restricted,
            patient_cluster_available=patient_cluster_available,
        )
    family = str((study.get("analysis_design") or {}).get("analysis_family") or "")
    if family in {"survival", "trajectory_clustering"} and set(codes) & {
        "REPEATED_STAY_IDENTITY_UNAVAILABLE", "REPEATED_STAY_METHOD_NOT_DECLARED", "REPEATED_STAY_DEDUP_UNDECLARED",
    }:
        raise PlanDecisionError(
            "agent_plan_family_clustering_unsupported",
            "Retain the declared family and compile its reviewed coordinates through the signed landmark survival or fixed-window trajectory owner; the generic association compiler cannot replace that family.",
            details={"analysis_family": family},
        )
    clustering_refusal: PlanDecisionError | None = None
    if (
        "REPEATED_STAY_IDENTITY_UNAVAILABLE" in codes
        and not _declared_family_executes_patient_clustering(study)
    ):
        declared = study.get("analysis_design")
        clustering_refusal = PlanDecisionError(
            "agent_plan_family_clustering_unsupported",
            "The study's analysis family executes one model-based fit per ICU stay; patient-clustered inference has no executable owner for it.",
            details={
                "analysis_family": (
                    declared.get("analysis_family")
                    if isinstance(declared, Mapping)
                    else None
                ),
            },
        )
    elif (
        "REPEATED_STAY_IDENTITY_UNAVAILABLE" in codes
        and not patient_cluster_available
    ):
        clustering_refusal = PlanDecisionError(
            "agent_plan_patient_grouping_unavailable",
            "The selected all-stay analysis cannot be compiled without source-owned patient grouping.",
        )
    if clustering_refusal is not None:
        if codes == ("REPEATED_STAY_IDENTITY_UNAVAILABLE",):
            raise clustering_refusal
        # Without an executable patient clustering, the reviewer's own remedy
        # is to keep every stay, disclose the dependence limitation and keep
        # paper authority off.  That limitation stays with the review; it does
        # not stop the plan's other runtime findings from compiling.
        codes = tuple(
            code for code in codes if code != "REPEATED_STAY_IDENTITY_UNAVAILABLE"
        )
    cluster_configuration_required = bool(
        _ONE_STAY_POPULATION_FINDING in codes
        and isinstance(review_facts, Mapping)
        and review_facts.get("patient_cluster_configuration_required") is True
    )
    if cluster_configuration_required:
        if first_stay_restricted:
            raise PlanDecisionError(
                "agent_plan_runtime_finding_unsupported",
                "A patient-clustering repair cannot replace a first-stay population.",
            )
        if not _declared_family_executes_patient_clustering(study):
            raise PlanDecisionError(
                "agent_plan_family_clustering_unsupported",
                "The study's analysis family has no patient-clustered execution owner.",
            )
        if not patient_cluster_available:
            raise PlanDecisionError(
                "agent_plan_patient_grouping_unavailable",
                "Patient-clustered inference requires source-owned patient grouping.",
            )
        if codes == (_ONE_STAY_POPULATION_FINDING,):
            return CompiledAgentPlanConfiguration(
                patch=_patient_cluster_configuration_patch(study), runtime_finding_codes=codes,
            )
    elif _ONE_STAY_POPULATION_FINDING in codes:
        cohort = study.get("cohort")
        if isinstance(cohort, Mapping) and cohort.get("exclude_readmissions") is False:
            # Retaining every stay is a population commitment; an executor
            # limitation must not narrow it without the researcher.
            raise PlanDecisionError(
                "agent_plan_every_stay_commitment_unexecutable",
                "The study keeps every ICU stay, but no step of this plan can carry patient-level dependence; keeping each patient's first ICU stay needs the researcher's decision.",
            )
        if first_stay_coordinate_available is not True:
            # Its own code: the study keeps every stay, so its exit is a plan
            # that accounts for repeated stays (Carbon b9).
            raise PlanDecisionError(
                "agent_plan_one_stay_coordinate_unavailable",
                "The plan needs one ICU stay per patient, but the selected source cannot prove which stay came first.",
            )
        if codes != (_ONE_STAY_POPULATION_FINDING,):
            # The reviewer routes this finding here only for a plan without a
            # model estimator, which never also carries model coordinates.
            raise PlanDecisionError(
                "agent_plan_runtime_finding_unsupported",
                "A one-stay population cannot be compiled together with model runtime coordinates.",
                details={"finding_codes": list(codes)},
            )
        return CompiledAgentPlanConfiguration(
            patch=_one_stay_population_patch(study),
            runtime_finding_codes=codes,
        )

    selected = _selected_design(agent_plan)
    requirement = _primary_requirement(agent_plan)
    coordinates = _timing_coordinates(agent_plan)
    configuration = ScientificConfiguration.inspect(study)
    covariates = proposed_adjustment_set(agent_plan)
    if not covariates:
        raise PlanDecisionError(
            "agent_plan_adjustment_set_missing",
            "The Agent plan does not declare an exact primary adjustment set.",
        )
    rationales = requirement.get("covariate_rationales")
    temporal_roles = requirement.get("covariate_temporal_roles")
    if not isinstance(rationales, Mapping) or set(rationales) != set(covariates):
        raise PlanDecisionError(
            "agent_plan_covariate_rationales_incomplete",
            "The Agent plan must justify every selected primary covariate.",
        )
    if not isinstance(temporal_roles, Mapping) or set(temporal_roles) != set(
        covariates
    ):
        raise PlanDecisionError(
            "agent_plan_covariate_temporal_roles_incomplete",
            "The Agent plan must classify the temporal role of every selected covariate.",
        )

    # A study with no declared window was planned on the standing window its
    # launch materializes.  The Agent's landmark on that window is its
    # proposal of the analytic window, so it is compiled, and declared, only
    # together with that landmark.
    planned_window = _planned_window_for_agent_landmark(study)
    landmark_study = (
        {**dict(study), "time_window": planned_window}
        if planned_window is not None
        else study
    )
    fixed_window = (
        "POST_BASELINE_EXPOSURE_TIMING_NOT_CLOSED" in codes
        and _fixed_24h_landmark_candidate(agent_plan, landmark_study)
    )
    exposure, aggregation = _agent_primary_source_coordinate(
        _grouping_source_column(coordinates["exposure_materialized"], exposure_groups),
        fixed_window=fixed_window, study=study,
    )
    outcome, _outcome_aggregation = _source_coordinate(
        coordinates["outcome_materialized"], field="outcome"
    )
    execution = dict(study.get("execution_concepts") or {})
    execution.update(
        {
            "outcome": outcome,
            "primary_exposure": exposure,
            "covariates": list(covariates),
        }
    )
    if aggregation is not None:
        execution["primary_exposure_aggregation"] = aggregation
    else:
        execution.pop("primary_exposure_aggregation", None)

    patch: Dict[str, Any] = {
        "execution_concepts": execution,
        "covariates": list(covariates),
        "covariate_selection": "exact",
        "covariate_authority": "agent_plan",
        "covariate_rationales": {
            value: str(rationales[value]).strip() for value in covariates
        },
        "covariate_temporal_roles": {
            value: str(temporal_roles[value]).strip() for value in covariates
        },
        "covariate_operationalizations": {value: value for value in covariates},
        "export_format": "parquet",
    }
    confirmations = configuration.merge_confirmations(
        feature_time_window=True,
        extraction_completed=True,
        export_format=True,
        plan_adjustment_set_confirmed=False,
        agent_plan_configuration_compiled=True,
    )

    if "POST_BASELINE_EXPOSURE_TIMING_NOT_CLOSED" in codes:
        if fixed_window and not landmark_followup_axis_available(coordinates["outcome"]):
            raise PlanDecisionError(
                "agent_plan_landmark_not_compilable",
                "No owner materializes the follow-up axis a landmark on this outcome needs.",
                details={"outcome": coordinates["outcome"]},
            )
        if not fixed_window:
            window = landmark_study.get("time_window")
            raise PlanDecisionError(
                "agent_plan_landmark_not_compilable",
                "The Agent-selected temporal design is not a closed 24-hour landmark contract.",
                details={
                    "design_id": str(selected.get("design_id") or ""),
                    "time_window_hours": (
                        window.get("hours") if isinstance(window, Mapping) else None
                    ),
                },
            )
        if planned_window is not None:
            patch["time_window"] = planned_window
        sensitivity = landmark_timing_specification(
            outcome=coordinates["outcome"],
            landmark_hours=24,
            spec_id="agent_plan_landmark_24h",
        )
        patch["sensitivity_specs"] = configuration.replace_sensitivity(
            axis="timing", replacement=sensitivity
        )
        confirmations.update(
            {
                "plan_timing_landmark_24h": True,
                "plan_timing_descriptive_only": False,
                "plan_timing_time_varying": False,
            }
        )

    analysis_design: Dict[str, Any] = {
        "analysis_family": "association_study",
        "analysis_unit": "icu_stay",
        "variance_estimator": "model_based",
    }
    current_design = study.get("analysis_design")
    if (
        not first_stay_restricted
        and isinstance(current_design, Mapping)
        and all(current_design.get(key) == value for key, value in _PATIENT_CLUSTERED_DESIGN.items())
    ):
        # A study already clustered by patient, as the researcher's landmark
        # choice keeps it: the review raised no repeated-stay finding because
        # the plan was made on that design (pilot1 round 3, 10-22: compiling
        # it model-based reopened the finding for one more planning round).
        analysis_design.update(_PATIENT_CLUSTERED_DESIGN)
    if first_stay_restricted:
        confirmations.update(
            {
                "plan_repeated_stays_first": True,
                "plan_repeated_stays_clustered": False,
            }
        )
    if "REPEATED_STAY_IDENTITY_UNAVAILABLE" in codes:
        analysis_design.update(
            {
                "variance_estimator": "cluster_robust",
                "cluster_unit": "patient",
            }
        )
        cohort = dict(study.get("cohort") or {})
        cohort["exclude_readmissions"] = False
        patch["cohort"] = cohort
        patch["sensitivity_specs"] = ScientificConfiguration.inspect(
            {**dict(study), **patch}
        ).replace_sensitivity(axis="repeated_stays", replacement=None)
        prior = study.get("confirmations")
        prior = prior if isinstance(prior, Mapping) else {}
        confirmations.update(
            {
                "plan_repeated_stays_clustered": True,
                "plan_repeated_stays_first": False,
            }
        )
        # The system chose this route, unless clustering was already
        # confirmed by someone else: the researcher's choice keeps its False,
        # and a study clustered before the key existed keeps none.
        if (
            prior.get("plan_repeated_stays_clustered") is not True
            or prior.get(REPEATED_STAYS_SYSTEM_DEFAULT) is True
        ):
            confirmations[REPEATED_STAYS_SYSTEM_DEFAULT] = True
    patch["analysis_design"] = analysis_design
    patch["confirmations"] = confirmations
    if cluster_configuration_required:
        patch.update(_patient_cluster_configuration_patch({**dict(study), **patch}))
    return CompiledAgentPlanConfiguration(
        patch=patch,
        runtime_finding_codes=codes,
    )


def agent_plan_configuration_available(
    *,
    study: Mapping[str, Any],
    agent_plan: Mapping[str, Any],
    runtime_finding_codes: Sequence[str],
    review_facts: Mapping[str, Any] | None = None,
    exposure_groups: Sequence[Mapping[str, Any]] | None = None,
) -> bool:
    """Return structural availability; the mutation path rechecks source facts."""

    try:
        compile_agent_plan_configuration(
            study=study,
            agent_plan=agent_plan,
            runtime_finding_codes=runtime_finding_codes,
            review_facts=review_facts,
            exposure_groups=exposure_groups,
            patient_cluster_available=True,
            first_stay_coordinate_available=(
                True
                if _first_stay_restriction_bound(study) or _ONE_STAY_POPULATION_FINDING in {str(code) for code in runtime_finding_codes}
                else None
            ),
        )
    except PlanDecisionError:
        return False
    return True


def duplicate_primary_robustness_spec_ids(
    agent_plan: Any,
) -> tuple[str, ...]:
    """Identify complete-case robustness specs in ``agent_plan`` that restate primary."""

    from easyicu.research_agent.planning.scientific_review import (
        _complete_case_specs_restating_primary,
    )
    from easyicu.research_agent.schema import AnalysisPlan

    if isinstance(agent_plan, AnalysisPlan):
        return _complete_case_specs_restating_primary(agent_plan)
    if not isinstance(agent_plan, Mapping) or not agent_plan:
        return ()
    try:
        parsed = AnalysisPlan.model_validate(agent_plan)
    except Exception:
        return ()
    return _complete_case_specs_restating_primary(parsed)


def remove_duplicate_primary_robustness_specs(
    plan: Any,
) -> tuple[Any, tuple[str, ...]]:
    """Remove complete-case robustness specs that duplicate the primary model."""

    from easyicu.research_agent.planning.scientific_review import (
        strip_duplicate_primary_robustness_specs,
    )

    return strip_duplicate_primary_robustness_specs(plan)


def blocker_forward_action_item(
    finding: Mapping[str, Any],
    *,
    plan: Mapping[str, Any],
    study: Mapping[str, Any] | None = None,
) -> Dict[str, Any] | None:
    """Build one non-waivable forward-action item for a Class-A review blocker."""

    if not isinstance(finding, Mapping):
        return None
    code = str(finding.get("code") or "").strip()
    pattern = _CLASS_A_BLOCKER_PATTERN_BY_CODE.get(code)
    if not pattern:
        return None
    context = plan_decision_context(plan, code, study)
    if not context.get("options"):
        return None
    spec = _AUTHORIZATION_DECISION_SPECS[code]
    question = (
        str(finding.get("authorization_question") or "").strip()
        or str(spec.get("question_en") or "").strip()
        or str(finding.get("remediation") or "").strip()
    )
    row: Dict[str, Any] = {
        "code": code[:120],
        "question": question[:1_200],
        "forward_action_pattern": pattern,
        "decision_context": context,
    }
    evidence = str(finding.get("message") or "").strip()
    if evidence:
        row["evidence"] = evidence[:1_600]
    evidence_refs = finding.get("evidence_refs")
    if isinstance(evidence_refs, Sequence) and not isinstance(evidence_refs, (str, bytes)):
        refs = [str(value)[:240] for value in list(evidence_refs)[:12] if str(value).strip()]
        if refs:
            row["evidence_refs"] = refs
    remediation = str(finding.get("remediation") or "").strip()
    if remediation:
        row["remediation"] = remediation[:1_600]
    return row


def _strip_duplicate_study_sensitivity_specs(
    study: Mapping[str, Any],
    agent_plan: Mapping[str, Any],
) -> list[dict[str, Any]] | None:
    """Drop duplicating complete-case specs from StudyContext.sensitivity_specs."""

    raw_specs = study.get("sensitivity_specs")
    if not isinstance(raw_specs, Sequence) or isinstance(raw_specs, (str, bytes)) or not raw_specs:
        return None
    duplicate_ids = set(duplicate_primary_robustness_spec_ids(agent_plan))
    if not duplicate_ids:
        return None
    kept: list[dict[str, Any]] = []
    removed_any = False
    for spec in raw_specs:
        if not isinstance(spec, Mapping):
            continue
        spec_id = str(spec.get("spec_id") or "").strip()
        is_complete_case = (
            str(spec.get("axis") or "").strip() in {"missing", "missing_data"}
            and str(spec.get("strategy") or "").strip().casefold() == "complete_case"
        )
        if spec_id in duplicate_ids or is_complete_case:
            removed_any = True
            continue
        kept.append(dict(spec))
    return kept if removed_any else None


def compile_plan_decision(
    *,
    decision_code: str,
    option_id: str,
    study: Mapping[str, Any],
    agent_plan: Mapping[str, Any],
    decision_card: Mapping[str, Any] | None = None,
    card_sha256: str | None = None,
    wrapper_dir: Path | None = None,
) -> CompiledPlanDecision:
    """Return one typed patch for a known review decision and option."""

    code = str(decision_code or "").strip()
    option = str(option_id or "").strip()
    if code == _SURVIVAL_OWNER_FINDING:
        from .survival_plan_decision import compile_survival_landmark_choice

        return compile_survival_landmark_choice(
            study=study, option_id=option, decision_card=decision_card,
            card_sha256=card_sha256, wrapper_dir=wrapper_dir,
        )
    configuration = ScientificConfiguration.inspect(study)
    if code == _ENDPOINT_DECISION:
        chosen = next(
            (row for row in endpoint_decision_options(study) if row["concept"] == option),
            None,
        )
        if chosen is None:
            raise PlanDecisionError(
                "plan_decision_option_unknown",
                "The selected option is not available for this scientific review decision.",
                details={"decision_code": code, "option_id": option},
            )
        execution = study.get("execution_concepts")
        return CompiledPlanDecision(
            patch={
                "outcome": f"{chosen['label_en']} ({chosen['concept']})",
                "execution_concepts": {
                    **(dict(execution) if isinstance(execution, Mapping) else {}),
                    "outcome": chosen["concept"],
                },
            },
            display_label_en=f"Primary endpoint: {chosen['label_en']}",
            display_label_zh=f"主要结局：{chosen['label_zh']}",
            next_action="replan",
        )
    if code == "REQUIRED_SENSITIVITY_IS_PROTOCOL_ONLY":
        if option != "keep_executable_sensitivities":
            raise PlanDecisionError(
                "plan_decision_option_unknown",
                "The selected option is not available for this scientific review decision.",
                details={"decision_code": code, "option_id": option},
            )
        # “Keep and execute” authorizes execution of an already confirmed
        # specification.  It must never reinterpret a protocol-only plan and
        # replace (for example) a time-varying design with a landmark design.
        # A missing timing specification is therefore an authority error, not
        # permission to synthesize a convenient fallback from the agent plan.
        raw_specs = study.get("sensitivity_specs")
        timing_rows = (
            [
                dict(spec)
                for spec in raw_specs
                if isinstance(spec, Mapping)
                and str(spec.get("axis") or "") == "timing"
            ]
            if isinstance(raw_specs, Sequence) and not isinstance(raw_specs, (str, bytes))
            else []
        )
        if len(timing_rows) != 1:
            raise PlanDecisionError(
                "plan_decision_confirmed_timing_missing",
                "Keeping a required sensitivity requires exactly one existing typed timing specification.",
                details={"timing_spec_count": len(timing_rows)},
            )
        from easyicu.research_agent.planning.sensitivity_authority import (
            EXECUTABLE_METHODS_BY_STRATEGY,
            PrespecifiedSensitivitySpec,
        )

        try:
            timing = PrespecifiedSensitivitySpec.model_validate(
                timing_rows[0]
            ).model_dump(mode="json")
        except ValueError as exc:
            raise PlanDecisionError(
                "plan_decision_confirmed_timing_invalid",
                "The existing timing specification is not a valid executable sensitivity contract.",
                details={"reason": str(exc)[:500]},
            ) from exc
        if (not EXECUTABLE_METHODS_BY_STRATEGY[timing["strategy"]]
            or (timing["strategy"] == "time_varying" and timing.get("time_varying_execution") is None)):
            raise PlanDecisionError(
                "plan_decision_confirmed_timing_runtime_unavailable",
                "The saved timing strategy has no registered deterministic runtime.",
                details={
                    "spec_id": timing["spec_id"],
                    "strategy": timing["strategy"],
                },
            )
        return CompiledPlanDecision(
            patch={
                "sensitivity_specs": configuration.replace_sensitivity(
                    axis="timing", replacement=timing
                ),
                "confirmations": configuration.merge_confirmations(
                    plan_required_sensitivities_executable=True,
                ),
            },
            display_label_en="Keep and execute the confirmed robustness analyses",
            display_label_zh="已保留并执行确认的稳健性分析",
            next_action="replan",
        )

    if code == "REPEATED_STAY_IDENTITY_UNAVAILABLE":
        if option != "all_icu_stays_clustered":
            raise PlanDecisionError(
                "plan_decision_option_unknown",
                "The selected option is not available for this scientific review decision.",
                details={"decision_code": code, "option_id": option},
            )
        current_design = study.get("analysis_design")
        current_family = (
            str(current_design.get("analysis_family") or "").strip()
            if isinstance(current_design, Mapping)
            else ""
        )
        current_cohort = study.get("cohort")
        cohort = dict(current_cohort) if isinstance(current_cohort, Mapping) else {}
        # This option explicitly changes the estimand from a first-stay
        # restriction to every ICU stay.  Persist that population choice with
        # the dependence model; otherwise a prior unverified first-stay flag
        # survives the click and the full launch correctly rejects the
        # contradictory configuration later.
        cohort["exclude_readmissions"] = False
        return CompiledPlanDecision(
            patch={
                "cohort": cohort,
                "analysis_design": {
                    **(
                        {"analysis_family": current_family}
                        if current_family
                        else {}
                    ),
                    "analysis_unit": "icu_stay",
                    "variance_estimator": "cluster_robust",
                    "cluster_unit": "patient",
                },
                # Patient-clustered uncertainty is the primary estimator's
                # dependence model, not a second sensitivity analysis.  Drop
                # any legacy duplicate written by older host versions so the
                # scientific reviewer does not require a redundant replay.
                "sensitivity_specs": configuration.replace_sensitivity(
                    axis="repeated_stays", replacement=None
                ),
                "confirmations": configuration.merge_confirmations(
                    plan_repeated_stays_clustered=True,
                    **{REPEATED_STAYS_SYSTEM_DEFAULT: False},
                ),
            },
            display_label_en="Keep every ICU stay with patient-clustered uncertainty",
            display_label_zh="已选择保留每次 ICU 入住并按患者聚类",
            next_action="continue_review",
        )

    if code == "ADJUSTMENT_SET_NOT_USER_CONFIRMED":
        if option != "accept_proposed_adjustment":
            raise PlanDecisionError(
                "plan_decision_option_unknown",
                "The selected option is not available for this scientific review decision.",
                details={"decision_code": code, "option_id": option},
            )
        covariates = proposed_adjustment_set(agent_plan)
        if not covariates:
            raise PlanDecisionError(
                "plan_decision_adjustment_set_missing",
                "The reviewed plan does not declare a proposed adjustment set.",
            )
        rationales = {
            covariate: (
                "入 ICU 时已确定的基线人口学因素，可能同时关联主要暴露与结局。"
                if covariate in {"age", "sex"}
                else "候选计划提出的基线混杂因素；仅在研究时间零点前可用时纳入调整。"
            )
            for covariate in covariates
        }
        execution = dict(study.get("execution_concepts") or {})
        execution["covariates"] = covariates
        return CompiledPlanDecision(
            patch={
                "covariates": covariates,
                "covariate_selection": "exact",
                "covariate_authority": "user",
                "covariate_rationales": rationales,
                "covariate_temporal_roles": {
                    covariate: "baseline_static" for covariate in covariates
                },
                "covariate_operationalizations": {
                    covariate: covariate for covariate in covariates
                },
                "execution_concepts": execution,
                "confirmations": configuration.merge_confirmations(
                    plan_adjustment_set_confirmed=True,
                ),
            },
            display_label_en="Use the proposed adjustment set",
            display_label_zh="已采用计划建议的调整变量",
            next_action="replan",
        )

    if code in _AUTHORIZATION_DECISION_SPECS:
        spec = _AUTHORIZATION_DECISION_SPECS[code]
        decision_options = [
            row for row in (spec.get("options") or ()) if row.get("kind") == "decision"
        ]
        if not decision_options:
            raise PlanDecisionError(
                "plan_decision_requires_study_revision",
                "This scientific review blocker cannot be waived; revise the study configuration or research question instead.",
                details={"decision_code": code, "option_id": option},
            )
        chosen = next(
            (row for row in decision_options if row.get("option_id") == option),
            None,
        )
        if chosen is None:
            raise PlanDecisionError(
                "plan_decision_option_unknown",
                "The selected option is not available for this scientific review decision.",
                details={"decision_code": code, "option_id": option},
            )
        confirmation_key = str(chosen["confirmation_key"])
        patch: Dict[str, Any] = {
            "confirmations": configuration.merge_confirmations(
                **{confirmation_key: True},
            ),
        }
        if confirmation_key == "plan_robustness_analysis_only":
            cleaned_specs = _strip_duplicate_study_sensitivity_specs(study, agent_plan)
            if cleaned_specs is not None:
                patch["sensitivity_specs"] = cleaned_specs
        return CompiledPlanDecision(
            patch=patch,
            display_label_en=str(chosen["display_label_en"]),
            display_label_zh=str(chosen["display_label_zh"]),
            next_action=str(chosen.get("next_action") or "replan"),
        )

    if code != "POST_BASELINE_EXPOSURE_TIMING_NOT_CLOSED":
        raise PlanDecisionError(
            "plan_decision_code_unknown",
            "The scientific review decision is not supported by this host action.",
            details={"decision_code": code},
        )
    coordinates = _timing_coordinates(agent_plan)
    outcome = coordinates["outcome"]
    if option in {"descriptive_only", "time_varying_reextract"} and option not in timing_options_available(
        outcome, _primary_exposure_kind(agent_plan)
    ):
        # The card leaves these out; a conversation route cannot pick them either.
        raise PlanDecisionError(
            "plan_decision_option_not_applicable",
            "This timing choice cannot run for this outcome and exposure.",
            details={"decision_code": code, "option_id": option, "outcome": outcome},
        )
    fixed_24h_landmark = _fixed_24h_landmark_candidate(agent_plan, study)
    # The exposure keeps the plan's own window operation (or none, for a host
    # derivation that already publishes one reading per stay), resolved by
    # the same case-neutral owner as an Agent-compiled configuration.
    exposure, aggregation = _agent_primary_source_coordinate(
        coordinates["exposure_materialized"],
        fixed_window=fixed_24h_landmark,
        study=study,
    )
    exposure_en, exposure_zh = _reader_labels(exposure, aggregation)
    outcome_en, outcome_zh = _reader_labels(outcome)
    execution = dict(study.get("execution_concepts") or {})
    execution.update({"outcome": outcome, "primary_exposure": exposure})
    if aggregation is not None:
        execution["primary_exposure_aggregation"] = aggregation
    else:
        execution.pop("primary_exposure_aggregation", None)
    follow_up_end_zh = (
        "至出院"
        if coordinates["observation_duration"] == "hospital_followup_time_hours"
        else ""
    )

    if option == "landmark_24h":
        if not landmark_followup_axis_available(outcome):
            raise PlanDecisionError(
                "plan_decision_option_not_applicable",
                "No owner materializes the follow-up axis a landmark on this outcome needs.",
                details={"decision_code": code, "option_id": option, "outcome": outcome},
            )
        if not fixed_24h_landmark:
            raise PlanDecisionError(
                "plan_decision_option_not_applicable",
                "A 24-hour landmark requires a design read over a "
                "StudyContext-bound 24-hour exposure window that does not "
                "close its timing with an estimator of its own.",
                details={
                    "decision_code": code,
                    "option_id": option,
                    "primary_exposure": coordinates["exposure_materialized"],
                },
            )
        cohort = dict(study.get("cohort") or {})
        cohort.update(
            {
                "label": "入 ICU 后 24 小时仍存活的 ICU stay",
                "review_scope": (
                    "纳入入 ICU 后 24 小时仍存活的 ICU stay；"
                    "以第 24 小时作为 landmark 起点。"
                ),
            }
        )
        sensitivity = {
            "spec_id": "landmark_24h",
            "axis": "timing",
            "strategy": "landmark",
            "execution_variables": [
                coordinates["event_time"],
                coordinates["observation_duration"],
            ],
            "landmark_hours": 24,
            "require_alive_at_landmark": True,
            "exclude_negative_event_times": True,
            "event_time_variable": coordinates["event_time"],
            "observation_duration_variable": coordinates["observation_duration"],
            "observation_duration_unit": coordinates["observation_duration_unit"],
        }
        current_design = study.get("analysis_design")
        current_design = (
            current_design if isinstance(current_design, Mapping) else {}
        )
        association_design = {
            "analysis_family": "association_study",
            "analysis_unit": "icu_stay",
            "variance_estimator": "model_based",
        }
        if (
            current_design.get("variance_estimator") == "cluster_robust"
            and current_design.get("cluster_unit") == "patient"
        ):
            association_design.update(
                {
                    "variance_estimator": "cluster_robust",
                    "cluster_unit": "patient",
                }
            )
        return CompiledPlanDecision(
            patch={
                "question": (
                    f"{str(study.get('question') or '').strip()} "
                    "主要关联估计采用预先设定的 24 小时 landmark，"
                    "限定于该时点仍存活的 ICU stay。"
                ).strip(),
                "purpose": (
                    f"{str(study.get('purpose') or '').strip()} "
                    "主要关联估计从第 24 小时开始随访，以对齐暴露判定机会。"
                ).strip(),
                "cohort": cohort,
                "outcome": str(
                    study.get("outcome")
                    or f"{outcome_zh}（第 24 小时起{follow_up_end_zh}）"
                ),
                "primary_exposure": str(
                    study.get("primary_exposure")
                    or f"入 ICU 后 0–24 小时{exposure_zh}"
                ),
                "execution_concepts": execution,
                "analysis_goal": (
                    f"{str(study.get('analysis_goal') or '').strip()} "
                    "主要调整关联采用 24 小时 landmark 并排除 landmark 前死亡；"
                    "结果适用于入 ICU 后 24 小时仍存活者。"
                ).strip(),
                # The timing choice closes an observational association
                # design, not just its prose description.  Persist the typed
                # launch contract atomically so the next Planner run can
                # consume the user's decision without asking the model to
                # reconstruct it.  A later repeated-stay decision may upgrade
                # the variance estimator while preserving this family.  When
                # repeated-stay dependence was already confirmed, retain that
                # compatible typed choice instead of silently downgrading it
                # while leaving its confirmation receipt behind.
                "analysis_design": association_design,
                "export_format": "parquet",
                "sensitivity_specs": configuration.replace_sensitivity(
                    axis="timing", replacement=sensitivity
                ),
                "confirmations": configuration.merge_confirmations(
                    feature_time_window=True,
                    extraction_completed=True,
                    export_format=True,
                    plan_timing_landmark_24h=True,
                    plan_timing_descriptive_only=False,
                    plan_timing_time_varying=False,
                ),
            },
            display_label_en="Use the recommended 24-hour landmark",
            display_label_zh="已采用推荐的 24 小时 landmark",
            next_action="replan",
        )

    if option == "descriptive_only":
        exposure_display = (
            f"入 ICU 后 0–24 小时{exposure_zh}"
            if fixed_24h_landmark
            else exposure_zh
        )
        descriptive_execution = dict(execution)
        descriptive_execution["covariates"] = []
        return CompiledPlanDecision(
            patch={
                "outcome": outcome_zh,
                "primary_exposure": exposure_display,
                "execution_concepts": descriptive_execution,
                "analysis_goal": "描述暴露与结局分布，不估计时间对齐后的关联",
                # This click changes the scientific family, so it must also
                # close the typed launch contract.  Leaving only prose in
                # ``analysis_goal`` made the next replan fail before the
                # Research Agent could see the user's decision.  Counts-only
                # descriptive work has no independence-sensitive estimator;
                # do not carry a stale cluster/model variance choice forward
                # from the superseded association plan.
                "analysis_design": {
                    "analysis_family": "descriptive_epidemiology",
                    "analysis_unit": "icu_stay",
                    "variance_estimator": "none_counts_only",
                },
                "covariates": [],
                "covariate_selection": "exact",
                "covariate_authority": "user",
                "covariate_rationales": {},
                "covariate_temporal_roles": {},
                "covariate_operationalizations": {},
                "export_format": "parquet",
                "sensitivity_specs": configuration.replace_sensitivity(
                    axis="timing", replacement=None
                ),
                "confirmations": configuration.merge_confirmations(
                    feature_time_window=True,
                    extraction_completed=True,
                    export_format=True,
                    plan_timing_landmark_24h=False,
                    plan_timing_descriptive_only=True,
                    plan_timing_time_varying=False,
                    plan_repeated_stays_clustered=False,
                    plan_adjustment_set_confirmed=False,
                ),
            },
            display_label_en=f"Keep {exposure_en} and {outcome_en} descriptive",
            display_label_zh="已选择仅作描述性分析",
            next_action="replan",
        )

    if option == "time_varying_reextract":
        # A time-varying exposure is the timestamped series itself, not the
        # superseded window summary.
        exposure_en, exposure_zh = _reader_labels(exposure)
        sensitivity = {
            "spec_id": "time_varying_exposure",
            "axis": "timing",
            "strategy": "time_varying",
            "execution_variables": [exposure],
        }
        return CompiledPlanDecision(
            patch={
                "outcome": outcome_zh,
                "primary_exposure": f"带时间戳的{exposure_zh}",
                "execution_concepts": {
                    "outcome": outcome,
                    "primary_exposure": exposure,
                },
                "analysis_goal": f"{exposure_zh}的时变暴露关联分析",
                "sensitivity_specs": configuration.replace_sensitivity(
                    axis="timing", replacement=sensitivity
                ),
                "confirmations": configuration.merge_confirmations(
                    plan_timing_landmark_24h=False,
                    plan_timing_descriptive_only=False,
                    plan_timing_time_varying=True,
                    extraction_completed=False,
                ),
            },
            display_label_en=f"Re-extract timestamped {exposure_en}",
            display_label_zh="已选择重新提取时变暴露数据",
            next_action="reextract",
        )

    raise PlanDecisionError(
        "plan_decision_option_unknown",
        "The selected option is not available for this scientific review decision.",
        details={"decision_code": code, "option_id": option},
    )


__all__ = [
    "AGENT_POST_BASELINE_LANDMARK_SPEC_ID",
    "CompiledAgentPlanConfiguration",
    "CompiledPlanDecision",
    "PlanDecisionError",
    "REPEATED_STAYS_SYSTEM_DEFAULT",
    "repeated_stays_planning_default",
    "agent_plan_configuration_available",
    "compile_agent_plan_configuration",
    "compile_plan_decision",
    "decision_is_resolved",
    "endpoint_decision_options",
    "pending_authorization_questions",
    "landmark_unavailable_timing_question",
    "plan_decision_context",
    "proposed_adjustment_set",
    "landmark_timing_specification",
    "post_baseline_landmark_configuration",
    "question_landmark_configuration",
    "record_post_baseline_landmark",
    "repeated_stays_system_default_route",
    "unlisted_first_stay_setting",
    "unlisted_question_population",
    "unselected_question_conditions",
    "question_population_conflict",
]
