"""Compile reviewed plan decisions into typed StudyContext updates.

The browser must never turn a UI action into a synthetic paragraph for the LLM
to reinterpret.  This owner compiles either a genuine whole-plan review action
or a structured Agent-plan decision.  Internal method choices remain
system-owned and never become extra instructions the researcher must write.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import hmac
import json
import re
from pathlib import Path
from typing import Any, Dict, Literal, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from easyicu.research_agent.canonical_json import canonical_sha256
from easyicu.research_agent.contracts.trajectory_design import (
    TrajectoryDesignError,
    executable_trajectory_coordinates,
    normalize_trajectory_design,
)
from easyicu.research_agent.planning.analysis_types import canonical_analysis_family
from easyicu.research_agent.planning.progressive_contract import fit_explanatory_text
from easyicu.research_agent.planning.question_requirements import (
    DEFAULT_HANDLING_CONFIRMATION_KEY,
    DEFAULT_HANDLING_OPTION_ID,
    QUESTION_REQUIREMENT_CAPABILITY_GAP_DECISION,
    QUESTION_REQUIREMENT_NOT_COVERED_DECISION,
)
from easyicu.research_agent.research_context.concept_hints import classify_variable
from easyicu.research_agent.schema import AggregationRule, EndpointSpec, ResearchContext
from easyicu.webserver import primary_cohort
from easyicu.webserver.study_scientific_configuration import (
    GENERIC_MORTALITY_LABEL,
    ScientificConfiguration,
    ScientificConfigurationError,
    stated_mortality_scope,
)


from easyicu.webserver.typed_choices import confirm_choice, forward_choice, revise_option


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
    revision_draft: Dict[str, str] | None = None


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
TRAJECTORY_OWNER_DECISION = _TRAJECTORY_OWNER_FINDING
TRAJECTORY_WINDOW_OPTION = "typed_runtime_projection"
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

    if decision_code == CAPABILITY_GAP_CONFIRMATION_DECISION_CODE:
        confirmations = study.get("confirmations")
        return (
            isinstance(confirmations, Mapping)
            and confirmations.get(CAPABILITY_GAP_CONFIRMATION_KEY) is True
        )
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
    if decision_code == ROSTER_ARRANGEMENT_DECISION:
        return _roster_arrangement_decision_is_resolved(study)
    if decision_code == COVARIATE_OPERATIONALIZATION_DECISION:
        return _covariate_operationalization_decision_is_resolved(study)
    if decision_code == QUESTION_REQUIREMENT_NOT_COVERED_DECISION:
        confirmations = study.get("confirmations")
        return (
            isinstance(confirmations, Mapping)
            and confirmations.get(DEFAULT_HANDLING_CONFIRMATION_KEY) is True
        )
    if decision_code == QUESTION_REQUIREMENT_CAPABILITY_GAP_DECISION:
        confirmations = study.get("confirmations")
        return isinstance(confirmations, Mapping) and (
            confirmations.get(CAPABILITY_GAP_CONFIRMATION_KEY) is True
            or confirmations.get("plan_capability_analysis_only") is True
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


def review_finding_decision_codes(
    study: Mapping[str, Any], payloads: Mapping[str, Any]
) -> set[str]:
    """Decision codes owned by scientific findings or the bound requirement judgment."""
    from .question_requirement_notes import (
        REQUIREMENT_REVIEW_DECISION_CODES,
        has_requirement_records,
        reviewed_requirement_forward_decision,
    )

    scientific_review = payloads.get("scientific_plan_review.json")
    findings = scientific_review.get("findings") if isinstance(scientific_review, Mapping) else None
    codes = {
        str(item.get("code") or "")
        for item in findings or ()
        if isinstance(item, Mapping) and item.get("requires_user_authorization") is True
    }
    if has_requirement_records(payloads):
        codes.difference_update(REQUIREMENT_REVIEW_DECISION_CODES)
        forward = reviewed_requirement_forward_decision(study, payloads)
        if forward and any(
            option.get("kind") == "decision" for option in forward["decision_context"]["options"]
        ):
            codes.add(forward["code"])
    return codes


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
CAPABILITY_GAP_CONFIRMATION_DECISION_CODE = "CAPABILITY_GAP_CONFIRMATION_REQUIRED"
CAPABILITY_GAP_CONFIRMATION_KEY = "plan_capability_gap_confirmed"


_AUTHORIZATION_DECISION_SPECS: Mapping[str, Mapping[str, Any]] = {
    CAPABILITY_GAP_CONFIRMATION_DECISION_CODE: {
        "options": (
            {
                "option_id": "confirm_capability_gap_continue",
                "kind": "decision",
                "confirmation_key": CAPABILITY_GAP_CONFIRMATION_KEY,
                "label_en": "Confirm capability gap and continue without that analysis",
                "label_zh": "确认能力缺口并继续不含该项分析的计划",
                "effect_en": (
                    "Record that you confirmed this capability gap and regenerate the "
                    "plan without that unsupported analysis."
                ),
                "effect_zh": (
                    "记录您已确认该能力缺口，并重新生成不包含该项不受支持分析的研究计划。"
                ),
                "requirement_en": "The final report will explicitly record the omitted analysis as a limitation.",
                "requirement_zh": "最终报告将明确说明该项省略分析的局限。",
                "display_label_en": "Capability gap confirmed (continue without that analysis)",
                "display_label_zh": "已确认能力缺口（继续不含该项分析的计划）",
                "next_action": "replan",
            },
            {
                "option_id": "change_research_question",
                "kind": "prefill",
                "label_en": "Change the research question",
                "label_zh": "修改研究问题",
                "effect_en": (
                    "Put a prefilled request in the message box to revise the research "
                    "question around supported analyses."
                ),
                "effect_zh": (
                    "在输入框填入修订研究问题的请求，核对后发送以调整为受支持的分析。"
                ),
                "requirement_en": "Nothing is sent automatically; review and edit the request first.",
                "requirement_zh": "不会自动发送，请先核对并编辑后发送。",
                "draft_en": (
                    "Please revise the research question to remove or reframe the "
                    "unsupported analysis requirement, then generate a fresh plan: "
                ),
                "draft_zh": (
                    "请按以下内容修改研究问题，去掉或调整当前不支持的分析要求，然后重新生成计划："
                ),
            },
            {
                "option_id": "regenerate_plan",
                "kind": "prefill",
                "label_en": "Regenerate the plan",
                "label_zh": "重新生成计划",
                "effect_en": (
                    "Put a prefilled request in the message box to generate a fresh "
                    "candidate plan for this study."
                ),
                "effect_zh": (
                    "在输入框填入重新生成候选研究计划的请求，核对后发送。"
                ),
                "requirement_en": "Nothing is sent automatically; review before sending.",
                "requirement_zh": "不会自动发送，请核对后发送。",
                "draft_en": (
                    "Generate a fresh candidate plan for this study and verify whether "
                    "every question requirement can be answered by the available families."
                ),
                "draft_zh": (
                    "请为本研究重新生成一份候选计划，并核对各项问题要求是否可由当前分析模板回答。"
                ),
            },
        ),
    },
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
    QUESTION_REQUIREMENT_CAPABILITY_GAP_DECISION: {
        "options": (
            {
                "option_id": "confirm_capability_gap_continue",
                "kind": "decision",
                "confirmation_key": CAPABILITY_GAP_CONFIRMATION_KEY,
                "label_en": "Confirm capability gap and continue with recorded limitation",
                "label_zh": "确认能力缺口并记录局限后继续",
                "effect_en": (
                    "Record your confirmation of this host capability gap and regenerate "
                    "an approvable plan on the supported analyses with the omitted "
                    "requirement stated as a study limitation."
                ),
                "effect_zh": (
                    "记录您已确认这项宿主能力缺口，保留受支持的分析重新生成可批准计划，"
                    "并在报告中明确写明无法执行的题面要求作为研究局限。"
                ),
                "requirement_en": "The plan review and final report will explicitly record the capability gap.",
                "requirement_zh": "计划审阅与最终报告将明确记录该项能力缺口。",
                "display_label_en": "Capability gap confirmed (limitation recorded)",
                "display_label_zh": "已确认能力缺口（已记录局限）",
                "next_action": "replan",
            },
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
                    "Counts toward analysis completion only; manuscript authority stays "
                    "withheld and the report states the capability gap."
                ),
                "requirement_zh": (
                    "仅计入分析完成，不授予成稿/发表授权，且报告会明确说明该能力缺口。"
                ),
                "display_label_en": "Downgrade to analysis results only (capability gap recorded)",
                "display_label_zh": "降级为只要分析结果（已记录能力缺口）",
                "next_action": "replan",
            },
            {
                "option_id": "change_research_question",
                "kind": "prefill",
                "label_en": "Revise the research question around supported analyses",
                "label_zh": "按当前支持的能力修改研究问题",
                "effect_en": (
                    "Put a prefilled request in the message box to revise or narrow "
                    "the research question around supported host capabilities."
                ),
                "effect_zh": (
                    "在输入框填入调整或收窄研究问题以适配当前受支持分析能力的请求。"
                ),
                "requirement_en": "Nothing is sent automatically; review and edit before sending.",
                "requirement_zh": "不会自动发送，请先核对并补充所需修改。",
                "draft_en": (
                    "Please revise the research question to remove or reframe the "
                    "unsupported capability requirement, then generate a fresh plan: "
                ),
                "draft_zh": (
                    "请修订研究问题，移除或改写当前宿主不支持的分析要求，然后重新生成计划："
                ),
            },
        ),
    },
    QUESTION_REQUIREMENT_NOT_COVERED_DECISION: {
        "options": (
            {
                "option_id": DEFAULT_HANDLING_OPTION_ID,
                "kind": "decision",
                "confirmation_key": DEFAULT_HANDLING_CONFIRMATION_KEY,
                "label_en": "Adopt default handling and record the limitation",
                "label_zh": "采用默认处理并记录局限",
                "effect_en": (
                    "Keep the unanswered requirements visible as limitations and regenerate "
                    "a candidate for review as a partial answer."
                ),
                "effect_zh": (
                    "将未回答的要求明确记录为局限，并重新生成仅能部分回答问题的候选方案供审阅。"
                ),
                "requirement_en": (
                    "The plan review and report will explicitly state the recorded limitation."
                ),
                "requirement_zh": "计划审阅与报告将明确记录这项局限。",
                "display_label_en": "Adopt default handling (limitation recorded)",
                "display_label_zh": "采用默认处理（已记录局限）",
                "next_action": "replan",
            },
            {
                "option_id": "regenerate_plan",
                "kind": "prefill",
                "label_en": "Regenerate the plan",
                "label_zh": "重新生成计划",
                "effect_en": (
                    "Put a prefilled request in the message box to revise or clarify "
                    "the unanswered requirement before regenerating the plan."
                ),
                "effect_zh": (
                    "在输入框填入修订或澄清未覆盖要求的请求，核对后发送以重新生成计划。"
                ),
                "requirement_en": "Nothing is sent automatically; review and edit the request first.",
                "requirement_zh": "不会自动发送，请先核对并补充所需修改。",
                "draft_en": (
                    "Please revise the research plan for review so it addresses the "
                    "unanswered question requirements: "
                ),
                "draft_zh": (
                    "请修订并重新生成研究计划，以覆盖尚未回答的题面要求："
                ),
            },
        ),
    },
    "ROSTER_ARRANGEMENT_CHOICE": {
        "options": (
            {
                "option_id": "analyse_both",
                "kind": "decision",
                "confirmation_key": "plan_roster_arrangement_analyse_both",
                "next_action": "replan",
                "label_en": "Analyse both columns separately",
                "label_zh": "两列分别分析",
                "effect_en": (
                    "Keep both related columns and run parallel analyses rather "
                    "than omitting one."
                ),
                "effect_zh": "保留两列并在计划中分别进行平行分析，不省略其中任何一列。",
                "display_label_en": "Analyse both columns separately",
                "display_label_zh": "已选择两列分别分析",
            },
            {
                "option_id": "primary_and_secondary",
                "kind": "decision",
                "confirmation_key": "plan_roster_arrangement_primary_and_secondary",
                "next_action": "replan",
                "label_en": "Keep the first primary and the second secondary",
                "label_zh": "保留第一列为主要、第二列为次要",
                "effect_en": (
                    "Keep the first column as primary and analyse the second as a "
                    "separate secondary comparison."
                ),
                "effect_zh": "保留第一列为主分析，将第二列作为独立的次要比较分析。",
                "display_label_en": "Keep first primary and second secondary",
                "display_label_zh": "已选择一主一次安排",
            },
            {
                "option_id": "use_first_only",
                "kind": "decision",
                "confirmation_key": "plan_roster_arrangement_use_first_only",
                "next_action": "replan",
                "label_en": "Use the first column only",
                "label_zh": "仅使用第一列",
                "effect_en": "Analyse only the first column and omit the second.",
                "effect_zh": "仅分析第一列，不再纳入第二列。",
                "display_label_en": "Use the first column only",
                "display_label_zh": "已选择仅使用第一列",
            },
            {
                "option_id": "use_second_only",
                "kind": "decision",
                "confirmation_key": "plan_roster_arrangement_use_second_only",
                "next_action": "replan",
                "label_en": "Use the second column only",
                "label_zh": "仅使用第二列",
                "effect_en": "Switch the analysis to the second column only.",
                "effect_zh": "改为仅分析第二列。",
                "display_label_en": "Use the second column only",
                "display_label_zh": "已选择仅使用第二列",
            },
        ),
    },
    "COVARIATE_OPERATIONALIZATION_REQUIRED": {
        "options": (
            {
                "option_id": "regenerate_plan_revise_covariates",
                "kind": "prefill",
                "label_en": "Revise covariates and regenerate plan",
                "label_zh": "调整协变量并重新生成计划",
                "effect_en": (
                    "Prefill a request in the message box to update the adjustment "
                    "covariates to materialized columns and regenerate the plan."
                ),
                "effect_zh": "在输入框中预填修改调整协变量并重新生成计划的请求。",
                "draft_en": (
                    "Revise the exact covariate bindings to match materialized columns "
                    "in this export and regenerate the plan: "
                ),
                "draft_zh": "请将精确协变量调整为当前导出中已物化的列并重新生成计划：",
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
        "question_zh": "所选主模型在已封存的队列上无法有效评估（缺失过多或可评估行不足）。请选择如何修订研究。",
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
        "question_zh": "人群入选条件或其记录窗口不能证明在计划的时间零点之前就已确定。请选择如何对齐入选条件与时间零点。",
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
        "question_zh": "所需的概念、ICD 来源、基线项目、亚组或调整变量在已绑定的数据源中不可用或未核实。请选择如何修订研究。",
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
        "question_zh": "所请求的纵向轨迹、时变运行、亚组路径、患者分组或数据准备在本研究中没有可执行的负责步骤。请选择受支持的替代方案。",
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
        "question_zh": "所请求的描述性置信区间方法在这个队列上无法绑定，否则会违反单位独立性。请选择如何继续。",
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
        "question_zh": "在修订保护下，计划无法自动加入所请求的发生率或覆盖步骤。请选择如何修订计划。",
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
    "unsealed_survival_owner": {
        "question_en": (
            "The landmark survival analysis owner is not yet sealed for this study. "
            "Supply the fixed-horizon survival coordinates or switch to a supported binary design."
        ),
        "question_zh": "地标生存分析的负责步骤尚未封存。请提供固定时间范围的生存分析坐标，或改用受支持的二分类设计。",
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
    "unsealed_trajectory_owner": {
        "question_en": (
            "The longitudinal trajectory owner is not yet sealed for this study. "
            "Declare fixed-window longitudinal trajectory coordinates or switch to a supported design."
        ),
        "question_zh": "纵向轨迹的负责步骤尚未封存。请声明固定窗口的纵向轨迹坐标，或改用受支持的设计。",
        "options": (
            revise_option(
                "narrow_research_question", "Narrow the research question", "缩小研究问题范围",
                "Revise the primary aim to use an executable analysis on the registered source: ",
                "请将主要研究目标调整为可在已登记数据源上执行的分析：",
            ),
            {
                "option_id": "seal_fixed_window_trajectory_design",
                "kind": "prefill",
                "label_en": "Specify fixed-window longitudinal trajectory coordinates",
                "label_zh": "指定固定时间窗纵向轨迹变量与窗口",
                "effect_en": (
                    "Put a prefilled request in the message box to declare the longitudinal "
                    "trajectory variables, fixed observation window, and grid width so the "
                    "host can seal the longitudinal trajectory owner."
                ),
                "effect_zh": (
                    "在输入框填入纵向轨迹变量、固定观察窗与网格步长的设置请求，以便宿主封存纵向轨迹组件。"
                ),
                "requirement_en": "Seals the fixed-window longitudinal trajectory owner before regenerating the plan.",
                "requirement_zh": "封存固定时间窗纵向轨迹组件后再重新生成计划。",
                "draft_en": (
                    "For the longitudinal trajectory clustering design, seal the fixed-window "
                    "trajectory coordinates, observation window, and grid step as follows: "
                ),
                "draft_zh": (
                    "纵向轨迹聚类请按以下固定时间窗轨迹变量、观察窗口与时间网格设置并重新生成计划："
                ),
            },
            {
                "option_id": "switch_to_cross_sectional_phenotyping_or_association",
                "kind": "prefill",
                "label_en": "Switch to cross-sectional phenotyping or a supported association design",
                "label_zh": "改用横断面分型或受支持的关联设计",
                "effect_en": (
                    "Put a prefilled request in the message box to revise the study to "
                    "cross-sectional phenotyping or a fixed-window association design."
                ),
                "effect_zh": (
                    "在输入框填入改为横断面临床分型或固定窗口关联设计的请求。"
                ),
                "requirement_en": "Uses a verified runtime owner without relaxing scientific trajectory gates.",
                "requirement_zh": "改用经核验的可执行组件，不放松纵向轨迹科学门槛。",
                "draft_en": (
                    "Revise the study design to use cross-sectional phenotyping on early-ICU "
                    "summary measurements (or a fixed-window association design) instead of "
                    "unsealed longitudinal trajectory clustering, then regenerate the plan."
                ),
                "draft_zh": (
                    "请将研究设计改为基于 ICU 早期汇总指标的横断面临床分型（或固定窗口关联分析），"
                    "不使用未封存的纵向轨迹聚类，然后重新生成计划。"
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
    # Unsealed survival / longitudinal trajectory runtime owners
    "SURVIVAL_LANDMARK_OWNER_NOT_SEALED": "unsealed_survival_owner",
    "TRAJECTORY_LONGITUDINAL_OWNER_NOT_SEALED": "unsealed_trajectory_owner",
}

_AUTHORIZATION_DECISION_SPECS = {
    **_AUTHORIZATION_DECISION_SPECS,
    **{
        code: {
            "action_pattern": pattern,
            "question_en": _CLASS_A_FORWARD_ACTION_PATTERNS[pattern]["question_en"],
            **({"question_zh": _CLASS_A_FORWARD_ACTION_PATTERNS[pattern]["question_zh"]}
               if _CLASS_A_FORWARD_ACTION_PATTERNS[pattern].get("question_zh") else {}),
            "options": _CLASS_A_FORWARD_ACTION_PATTERNS[pattern]["options"],
        }
        for code, pattern in _CLASS_A_BLOCKER_PATTERN_BY_CODE.items()
    },
}


# These choices close the named finding on the existing plan or source.
_AUTHORIZATION_RECOMMENDATIONS = {
    CAPABILITY_GAP_CONFIRMATION_DECISION_CODE: (
        "confirm_capability_gap_continue",
        "The source cannot verify this requested analysis. The remaining analyses can be planned with that limitation.",
        "当前数据源无法核验这项分析。记录局限后，可规划其余分析。",
    ),
    QUESTION_REQUIREMENT_CAPABILITY_GAP_DECISION: (
        "confirm_capability_gap_continue",
        "The supported parts of the question can proceed with the capability gap recorded.",
        "记录能力缺口后，可继续处理研究问题中受支持的部分。",
    ),
    QUESTION_REQUIREMENT_NOT_COVERED_DECISION: (
        DEFAULT_HANDLING_OPTION_ID,
        "The current plan answers part of the question. The unanswered requirements will stay visible for review.",
        "当前计划只能回答部分问题。未回答的要求会保留供审核。",
    ),
    "ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE": (
        "analysis_results_only",
        "The current inputs support the primary comparison but lack an independent sensitivity analysis.",
        "当前输入支持主比较，但无法提供独立的敏感性分析。",
    ),
    "ROBUSTNESS_AXES_TOO_NARROW": (
        "analysis_results_only",
        "The data support the main estimate with a narrower set of robustness checks.",
        "数据支持主估计，但稳健性检验的范围有限。",
    ),
    "UNADJUSTED_ASSOCIATION_NOT_ARTICLE_GRADE": (
        "keep_descriptive_only",
        "The candidate has no confirmed adjustment set. It can report an unadjusted comparison at descriptive scope.",
        "候选计划没有已确认的调整集，可在描述性范围内报告未调整比较。",
    ),
    "ADJUSTMENT_RATIONALE_OR_TIMING_UNBOUND": (
        "accept_adjustment_limitation",
        "The proposed adjustment lacks a verified rationale or baseline timing; the revised plan can record that limitation.",
        "拟议调整缺少已核验的理由或基线时点，修订后的计划可记录这项局限。",
    ),
    "POPULATION_SCOPE_AMENDMENT_DECLARED": (
        "accept_population_scope_amendment",
        "The candidate specifies the amended cohort and can report the descriptive result for that population.",
        "候选计划已界定修订后的人群，可报告该人群的描述性结果。",
    ),
    "COMPLETE_CASE_SENSITIVITY_REPEATS_PRIMARY": (
        "analysis_results_only",
        "The complete-case analysis uses the primary model again. The primary analysis remains available.",
        "完全病例分析重复使用主模型。主分析仍可执行。",
    ),
    "SCIENTIFIC_CAPABILITY_NOT_REPORTABLE": (
        "downgrade_to_analysis_results_only",
        "The current capability supports analysis results at the analysis-only tier.",
        "当前能力仅支持分析结果交付。",
    ),
    "ROSTER_ARRANGEMENT_CHOICE": (
        "primary_and_secondary",
        "Keep the question's first variable primary and evaluate the additional variables separately when supported.",
        "保留题面首列变量为主要变量，其余变量在数据支持时分别评估。",
    ),
}


def _registered_choice_context(code: str) -> Dict[str, Any]:
    options = _projected_authorization_options(code)
    if not options:
        return {}
    context: Dict[str, Any] = {"options": options}
    if default := _AUTHORIZATION_RECOMMENDATIONS.get(code):
        context.update(confirm_choice(*default))
    elif all(option["kind"] == "prefill" for option in options):
        context["forward_action"] = options[0]["option_id"]
    return context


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


class CapabilityGapConfirmationDecision(BaseModel):
    """Typed pre-plan confirmation card when a reported capability gap is unverifiable."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    decision_code: Literal["CAPABILITY_GAP_CONFIRMATION_REQUIRED"] = (
        CAPABILITY_GAP_CONFIRMATION_DECISION_CODE
    )
    scientific_configuration_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    requirement: str = Field(pattern=r"^[a-z][a-z0-9_]{2,79}$")
    concept: str | None = Field(default=None, pattern=r"^[a-z][a-z0-9_]{0,63}$")
    element: str | None = Field(default=None, pattern=r"^[a-z][a-z0-9_]{0,79}$")
    verification: Literal["unverifiable", "verified"] = "unverifiable"
    options: tuple[Dict[str, Any], ...] = Field(min_length=1, max_length=6)
    recommended_option_id: str | None = None
    recommendation_reason: dict[str, str] | None = None
    confirm_action: str | None = None
    card_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


_CAPABILITY_GAP_LABELS = {
    "levels_from_thresholds_unavailable": ("Grouping by thresholds", "按阈值分组"),
    "longitudinal_representation_unavailable": ("Longitudinal measurements", "纵向测量"),
    "multiple_sources_required": ("Analysis across multiple data sources", "跨数据源分析"),
    "estimand_unsupported": ("Requested estimand", "题面要求的估计目标"),
    "design_element_unsupported": ("Requested design element", "题面要求的设计要素"),
}
_CAPABILITY_GAP_ELEMENT_LABELS = {
    "population": ("population", "研究人群"),
    "exposure": ("exposure", "暴露"),
    "outcome": ("outcome", "结局"),
    "timing": ("timing", "时间设计"),
    "comparison": ("comparison", "比较方案"),
    "analysis": ("analysis", "分析方法"),
}


def capability_gap_requirement_item(card: CapabilityGapConfirmationDecision) -> Dict[str, Any]:
    """Name a pre-plan gap from the validated card's typed coordinates."""
    en, zh = _CAPABILITY_GAP_LABELS.get(
        card.requirement, (card.requirement.replace("_", " "), card.requirement)
    )
    if card.element in _CAPABILITY_GAP_ELEMENT_LABELS:
        element_en, element_zh = _CAPABILITY_GAP_ELEMENT_LABELS[card.element]
        en, zh = f"{en} ({element_en})", f"{zh}（{element_zh}）"
    if card.concept:
        concept_en, concept_zh = _reader_labels(card.concept)
        en, zh = f"{en} · {concept_en}", f"{zh} · {concept_zh}"
    label_en, full_label_en = fit_explanatory_text(en, 120)
    label_zh, full_label_zh = fit_explanatory_text(zh, 120)
    return {
        "id": card.requirement,
        "kind": card.requirement,
        "label_en": label_en,
        "label_zh": label_zh,
        **({"full_label_en": full_label_en} if full_label_en else {}),
        **({"full_label_zh": full_label_zh} if full_label_zh else {}),
        **({"element": card.element} if card.element else {}),
        **({"concept": card.concept} if card.concept else {}),
    }


def _capability_gap_card_digest(body: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(
            body,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def capability_gap_stop_decision(
    study: Mapping[str, Any],
    *,
    code: str,
    typed_failure: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Build a signed user-facing decision card for an unverifiable capability-gap stop."""

    if (
        code != "research_pipeline_progressive_compile_failed"
        or typed_failure.get("reason_code") != "progressive_capability_gap_confirmation_required"
        or typed_failure.get("question_required") is not True
        or decision_is_resolved(study, CAPABILITY_GAP_CONFIRMATION_DECISION_CODE)
    ):
        return None
    from easyicu.webserver import study_contexts

    raw_requirement = str(typed_failure.get("cause_code") or "").strip()
    requirement = (
        raw_requirement
        if re.fullmatch(r"[a-z][a-z0-9_]{2,79}", raw_requirement)
        else "design_element_unsupported"
    )
    raw_concepts = typed_failure.get("concepts")
    first_concept = (
        str(raw_concepts[0]).strip()
        if isinstance(raw_concepts, Sequence)
        and not isinstance(raw_concepts, (str, bytes))
        and raw_concepts
        else ""
    )
    concept = (
        first_concept
        if re.fullmatch(r"[a-z][a-z0-9_]{0,63}", first_concept)
        else None
    )
    raw_element = str(typed_failure.get("element") or "").strip()
    element = (
        raw_element
        if re.fullmatch(r"[a-z][a-z0-9_]{0,79}", raw_element)
        else None
    )
    body: Dict[str, Any] = {
        "decision_code": CAPABILITY_GAP_CONFIRMATION_DECISION_CODE,
        "scientific_configuration_sha256": study_contexts.scientific_configuration_sha256(
            dict(study)
        ),
        "requirement": requirement,
        "concept": concept,
        "element": element,
        "verification": "unverifiable",
        **_registered_choice_context(CAPABILITY_GAP_CONFIRMATION_DECISION_CODE),
    }
    card = CapabilityGapConfirmationDecision(
        **body, card_sha256=_capability_gap_card_digest(body)
    )
    return card.model_dump(mode="json")


def pending_capability_gap_decision(
    study: Mapping[str, Any], payloads: Mapping[str, Any]
) -> CapabilityGapConfirmationDecision | None:
    """Validate a persisted capability-gap confirmation card against the current study."""

    if decision_is_resolved(study, CAPABILITY_GAP_CONFIRMATION_DECISION_CODE):
        return None
    manifest = payloads.get("source_run_manifest.json")
    if not isinstance(manifest, Mapping) or manifest.get("status") != "plan_decision_pending":
        return None
    try:
        card = CapabilityGapConfirmationDecision.model_validate(
            manifest.get("plan_decision")
        )
    except ValidationError:
        return None
    from easyicu.webserver import study_contexts

    if card.scientific_configuration_sha256 != study_contexts.scientific_configuration_sha256(
        dict(study)
    ):
        return None
    if list(card.options) != _projected_authorization_options(
        CAPABILITY_GAP_CONFIRMATION_DECISION_CODE
    ):
        return None
    body = card.model_dump(mode="json", exclude={"card_sha256"})
    recommendation = confirm_choice(*_AUTHORIZATION_RECOMMENDATIONS[CAPABILITY_GAP_CONFIRMATION_DECISION_CODE])
    supplied = {key: body[key] for key in recommendation}
    if all(value is None for value in supplied.values()):
        # Existing stop cards sealed the same actions before presentation fields
        # were added. Validate those bytes before supplying current display copy.
        body = {key: value for key, value in body.items() if key not in recommendation}
    elif supplied != recommendation:
        return None
    if not hmac.compare_digest(card.card_sha256, _capability_gap_card_digest(body)):
        return None
    return card.model_copy(update=recommendation)


def capability_gap_stop_result(wrapper_dir: Path) -> dict[str, Any] | None:
    """Return a persisted capability-gap decision as a completed plan-only job result."""

    try:
        manifest = json.loads(
            (wrapper_dir / "source_run_manifest.json").read_text(encoding="utf-8")
        )
        if not isinstance(manifest, dict) or manifest.get("status") != "plan_decision_pending":
            return None
        card = CapabilityGapConfirmationDecision.model_validate(
            manifest.get("plan_decision")
        )
        gate = json.loads((wrapper_dir / "quality_gate.json").read_text(encoding="utf-8"))[
            "gate"
        ]
    except (OSError, ValueError, KeyError):
        return None
    return {
        "run_id": manifest["run_id"],
        "project_dir": str(wrapper_dir),
        "status": "plan_decision_pending",
        "gate": gate,
        "plan_decision": card.model_dump(mode="json"),
        "human_review_pending": False,
        "analysis_started": False,
        "uploads": 0,
    }


def _requested_endpoint_coordinates(study: Mapping[str, Any], *, scope_only: bool = False) -> Dict[str, Any]:
    from easyicu.webserver.research_launch_scientific import (
        _metadata_only_planning_coordinates,
        study_design_family,
    )
    from easyicu.webserver.research_pipeline_run_errors import ResearchPipelineRunError

    source = study.get("data_source")
    database = str(source.get("database") or "").strip() if isinstance(source, Mapping) else ""
    if not database:
        return {}
    configured = ScientificConfiguration.inspect(study).executable_target_outcome()
    try:
        coordinates = _metadata_only_planning_coordinates(
            question=str(study.get("question") or ""), database=database,
            configured_outcome=configured,
            stated_exposure=None if scope_only else str(study.get("primary_exposure") or ""),
            stated_exposure_concept=None if scope_only else study.get("primary_exposure_concept"),
            export_path=source.get("path"), analysis_family=study_design_family(study),
            study=study, outcome_scope_only=scope_only,
        )
    except (KeyError, ValueError):
        return {}
    except ResearchPipelineRunError:
        if not scope_only:
            raise
        return {"recorded_outcome_events": frozenset()}
    if scope_only:
        return coordinates
    if configured and coordinates.get("target_outcome") != configured:
        return {"target_outcome": configured, "endpoint": None}
    return coordinates


PRIMARY_OUTCOME_CONFIRMATION = "study_primary_outcome_confirmation_required"
PRIMARY_OUTCOME_SCOPE = "study_primary_outcome_scope_required"
PRIMARY_OUTCOME_SCOPE_EDIT = "study_primary_outcome_scope_edit_required"
CONFIRM_RECOMMENDED_OUTCOME = "confirm_recommended_outcome"

def is_mortality_scope_answer(text: str) -> bool:
    return bool(re.search(r"\b(?:deaths?|mortality|case[-\s]+fatality)\b|死亡|病死", text, re.I))


class OutcomeScopeOption(BaseModel):
    concept: str
    label_en: str
    label_zh: str
    horizon_days: int | None = None
    time_origin: str | None = None


class PrimaryOutcomeConfirmation(BaseModel):
    code: Literal[
        "study_primary_outcome_confirmation_required", "study_primary_outcome_scope_required",
    ]
    outcome: str
    scope_options: list[OutcomeScopeOption] = Field(default_factory=list)
    recommended_concept: str | None = None
    recommendation_reason: dict[str, str] | None = None
    capability_record: Literal["database_capability", "export_column_metadata"] | None = None
    forward_action: Literal["confirm_recommended_outcome", "begin_local_selection"] | None = None
    composer_prefill: dict[str, str] = Field(
        default_factory=lambda: {"en": "Primary outcome: ", "zh": "主要结局："},
    )


def _mortality_scope_capability(
    study: Mapping[str, Any], concepts: tuple[str, ...],
) -> tuple[set[str], Literal["database_capability", "export_column_metadata"]]:
    from easyicu.research_agent.concept_availability import explain_concept_availability

    source = study.get("data_source")
    database = str(source.get("database") or "").strip() if isinstance(source, Mapping) else ""
    available = {
        concept for concept in concepts
        if database and explain_concept_availability(concept=concept, database=database).available
    }
    if isinstance(source, Mapping) and source.get("path"):
        recorded = _requested_endpoint_coordinates(study, scope_only=True).get("recorded_outcome_events")
        if recorded is not None:
            return available & recorded, "export_column_metadata"
    return available, "database_capability"


def primary_outcome_confirmation(study: Mapping[str, Any]) -> PrimaryOutcomeConfirmation | None:
    """Offer a source-supported mortality definition for explicit confirmation."""
    from easyicu.outcome_availability import (
        FIXED_HORIZON_MORTALITY_ENDPOINTS,
        ICU_DEATH,
        stated_mortality_horizons,
        stated_mortality_settings,
    )
    from easyicu.webserver.study_intent import explicit_outcome_concepts

    configuration = ScientificConfiguration.inspect(study)
    label = configuration.pending_primary_outcome()
    if not label:
        return None
    if not GENERIC_MORTALITY_LABEL.fullmatch(label):
        return PrimaryOutcomeConfirmation(code=PRIMARY_OUTCOME_CONFIRMATION, outcome=label)

    fixed = FIXED_HORIZON_MORTALITY_ENDPOINTS
    episode_deaths = {"death": ("in-hospital death", "院内死亡"), ICU_DEATH: ("ICU death", "ICU 死亡")}
    mortality_concepts = (*episode_deaths, *fixed)
    available, capability_record = _mortality_scope_capability(study, mortality_concepts)
    question = str(study.get("question") or "")
    stated = explicit_outcome_concepts(question)
    settings = stated_mortality_settings(question)
    horizons = stated_mortality_horizons(question)
    outcome = configuration.executable_target_outcome()
    already_bound = outcome in available and label == study.get("outcome")
    scope_in_question = len(stated) == 1 and stated[0] in available and (
        (len(settings) == 1 and not horizons and stated[0] in ("death", ICU_DEATH))
        or (not settings and len(horizons) == 1 and stated[0] in fixed)
    )
    if already_bound or scope_in_question:
        # Planning reads the bound scope or proposes the one the question states.
        return PrimaryOutcomeConfirmation(code=PRIMARY_OUTCOME_CONFIRMATION, outcome=label)

    options = []
    for concept in mortality_concepts:
        if concept not in available:
            continue
        en, zh = episode_deaths[concept] if concept in episode_deaths else _reader_labels(concept)
        endpoint = fixed.get(concept)
        options.append(OutcomeScopeOption(
            concept=concept,
            label_en=en,
            label_zh=zh,
            horizon_days=endpoint.horizon_days if endpoint else None,
            time_origin=endpoint.time_origin if endpoint else None,
        ))
    recommended = next((option for option in options if option.concept in episode_deaths), None)
    return PrimaryOutcomeConfirmation(
        code=PRIMARY_OUTCOME_SCOPE, outcome=label, scope_options=options,
        recommended_concept=recommended.concept if recommended else None,
        recommendation_reason={
            "en": f"Recommended because the selected data records {recommended.label_en}.",
            "zh": f"所选数据记录了{recommended.label_zh}，因此推荐此定义。",
        } if recommended else None,
        capability_record=capability_record,
        forward_action=CONFIRM_RECOMMENDED_OUTCOME if recommended else "begin_local_selection",
    )


def compile_primary_outcome_confirmation(
    study: Mapping[str, Any], *, option_id: str = "", outcome_text: str = "",
) -> dict[str, Any]:
    """Compile a researcher's explicit response against the current offer."""
    card = primary_outcome_confirmation(study)
    if card is None:
        raise PlanDecisionError("study_primary_outcome_confirmation_stale", "Reload the current study setup.")
    label = outcome_text or card.outcome
    if card.code == PRIMARY_OUTCOME_SCOPE:
        recommendation_prefix = f"{CONFIRM_RECOMMENDED_OUTCOME}:"
        accepts_recommendation = not outcome_text and option_id.startswith(recommendation_prefix)
        wanted = stated_mortality_scope(outcome_text) if outcome_text else (
            option_id.removeprefix(recommendation_prefix) if accepts_recommendation else option_id
        )
        selected = next((row for row in card.scope_options if row.concept == wanted), None)
        if accepts_recommendation and (selected is None or wanted != card.recommended_concept):
            raise PlanDecisionError(
                PRIMARY_OUTCOME_SCOPE, "The recommendation changed. Review the current definition.",
                details={"outcome_confirmation": card.model_dump(mode="json")},
            )
        if selected is None:
            repeated_confirmation = option_id == "confirm" or GENERIC_MORTALITY_LABEL.fullmatch(outcome_text)
            raise PlanDecisionError(
                PRIMARY_OUTCOME_SCOPE if repeated_confirmation else PRIMARY_OUTCOME_SCOPE_EDIT,
                "Choose a supported mortality definition or state a different outcome scope.",
                details={"outcome_confirmation": card.model_dump(mode="json")},
            )
        label = outcome_text or selected.label_en
    else:
        if option_id != "confirm":
            raise PlanDecisionError(
                "study_primary_outcome_confirmation_stale", "Reload the current study setup.",
            )
        selected = None

    patch: dict[str, Any] = {"outcome": label, "unconfirmed_outcome": ""}
    execution = dict(study.get("execution_concepts") or {})
    if selected is not None:
        execution["outcome"] = selected.concept
        patch["confirmed_outcome_scope"] = {
            "concept": selected.concept,
            "definition": selected.label_en,
            "confirmed_by": "researcher",
            "basis": "recommended_from_source_capability" if accepts_recommendation else "researcher_selection",
            "capability_record": card.capability_record,
            "reason": (
                card.recommendation_reason["en"] if card.recommendation_reason and accepts_recommendation
                else "The researcher selected a definition available in the selected data."
            ),
        }
    elif label != study.get("outcome"):
        execution.pop("outcome", None)
    if selected is not None or execution != (study.get("execution_concepts") or {}):
        patch["execution_concepts"] = execution
    return patch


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


def _decision_option(option_id: str, en: str, zh: str, effect_en: str, effect_zh: str) -> Dict[str, str]:
    return {
        "option_id": option_id, "kind": "decision", "label_en": en, "label_zh": zh,
        "effect_en": effect_en, "effect_zh": effect_zh,
    }


def _legacy_choice_context(plan: Mapping[str, Any], code: str, study: Mapping[str, Any]) -> Dict[str, Any]:
    if code == _ENDPOINT_DECISION:
        rows = endpoint_decision_options(study)
        options = [
            _decision_option(row["concept"], row["label_en"], row["label_zh"],
                             "Use as the primary outcome.", "设为主要结局。")
            for row in rows
        ]
        context: Dict[str, Any] = {"endpoint_options": rows}
        if len(options) == 1:
            return {
                **context, "options": options,
                **confirm_choice(options[0]["option_id"],
                                 "This is the only endpoint that matches the current question and data.",
                                 "这是当前问题和数据唯一可匹配的结局。"),
            }
        target = _requested_endpoint_coordinates(study).get("target_outcome")
        source = study.get("data_source")
        if not options and not target and not (isinstance(source, Mapping) and source.get("database")):
            return {}
        revise = revise_option(
            "define_primary_endpoint", "Define the primary outcome", "定义主要结局",
            "Use this primary outcome definition for the research question: ",
            "请采用以下主要结局定义：",
        )
        return {
            **context, "options": [*options, revise], "forward_action": revise["option_id"],
            "endpoint_definition_unavailable": bool(not options and target),
        }
    if code == "ADJUSTMENT_SET_NOT_USER_CONFIRMED":
        if covariates := proposed_adjustment_set(plan):
            option = "accept_proposed_adjustment"
            return {
                "options": [_decision_option(
                    option, "Confirm the proposed baseline adjustment set", "确认拟议的基线调整集",
                    ", ".join(covariates), "、".join(covariates),
                )],
                **confirm_choice(option, "The reviewed plan specifies this exact baseline roster.",
                                 "已审阅的计划明确列出了该基线调整集。"),
            }
        return forward_choice(revise_option(
            "specify_adjustment_inputs", "Specify baseline adjustment variables", "指定基线调整变量",
            "Revise the plan using these baseline adjustment variables: ", "请按以下基线调整变量修订计划：",
        ))
    if code == "REPEATED_STAY_IDENTITY_UNAVAILABLE":
        return forward_choice(revise_option(
            "prepare_verified_patient_grouping", "Prepare data with verified patient grouping", "准备含已核验患者分组的数据",
            "Prepare the data with verified patient grouping or a verified first-stay indicator for this cohort.",
            "为该队列准备含已核验患者分组或首次入住指标的数据。",
        ))
    if code == "REQUIRED_SENSITIVITY_IS_PROTOCOL_ONLY":
        option = "keep_executable_sensitivities"
        try:
            compile_plan_decision(decision_code=code, option_id=option, study=study, agent_plan=plan)
        except PlanDecisionError:
            return forward_choice(revise_option(
                "revise_sensitivity_specification", "Supply an executable sensitivity specification", "补充可执行的敏感性分析方案",
                "Revise the plan to preserve these confirmed sensitivity analyses with executable inputs: ",
                "请修订计划，为以下已确认的敏感性分析补充可执行输入：",
            ))
        return {
            "options": [_decision_option(option, "Keep the confirmed sensitivity analyses", "保留已确认的敏感性分析",
                                         "Regenerate the plan with the saved sensitivity specification.",
                                         "根据已保存的敏感性分析方案重新生成计划。")],
            **confirm_choice(option, "The study already specifies an executable sensitivity strategy.",
                             "研究已指定可执行的敏感性分析策略。"),
        }
    return {}


def _timing_choice_context(outcome: str, exposure_kind: str, fixed_landmark: bool) -> Dict[str, Any]:
    available = timing_options_available(outcome, exposure_kind)
    options = []
    if fixed_landmark and "landmark_24h" in available:
        options.append(_decision_option(
            "landmark_24h", "Use a 24-hour landmark", "采用 24 小时 landmark",
            "Start follow-up once the fixed exposure window has closed.",
            "在固定暴露窗结束时开始随访。",
        ))
    if "descriptive_only" in available:
        options.append(_decision_option(
            "descriptive_only", "Keep a descriptive analysis", "保留描述性分析",
            "Report exposure and outcome distributions within the supported scope.",
            "在可支持的范围内报告暴露与结局的分布。",
        ))
    if "time_varying_reextract" in available:
        options.append(_decision_option(
            "time_varying_reextract", "Re-extract for a time-varying analysis", "重新提取数据以开展时变分析",
            "Prepare governed treatment and outcome timestamps.", "准备受治理的治疗和结局时间戳。",
        ))
    if fixed_landmark and "landmark_24h" in available:
        return {"options": options, **confirm_choice(
            "landmark_24h", "The verified follow-up axis can start after the specified exposure window.",
            "已核验的随访时轴可在指定暴露窗结束后开始。",
        )}
    if "descriptive_only" in available and exposure_kind == "grouped":
        return {"options": options, **confirm_choice(
            "descriptive_only", "The data provide closed exposure groups for a descriptive comparison.",
            "数据提供定义明确的暴露分组，可作描述性比较。",
        )}
    revise = revise_option(
        "bind_time_aligned_data", "Prepare data with aligned exposure and follow-up", "准备暴露与随访时点对齐的数据",
        "Revise the study or prepare data with verified exposure timing and aligned outcome follow-up: ",
        "请修订研究或准备包含已核验暴露时点和对应结局随访的数据：",
    )
    return {"options": [*options, revise], "forward_action": revise["option_id"]}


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
        if proposed is not None:
            return proposed.model_dump(mode="json")
    if context := _legacy_choice_context(plan, code, study or {}):
        return context
    if code in _AUTHORIZATION_DECISION_SPECS:
        spec = _AUTHORIZATION_DECISION_SPECS[code]
        context = _registered_choice_context(code)
        if pattern := spec.get("action_pattern"):
            context["action_pattern"] = pattern
        return context
    if code != _TIMING_FINDING:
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
    fixed_landmark = _fixed_24h_landmark_candidate(plan, study)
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
        **_timing_choice_context(
            coordinates["outcome"], exposure_kind, fixed_landmark,
        ),
        "timing_profile": (
            "fixed_24h_landmark"
            if fixed_landmark and landmark_followup_axis_available(coordinates["outcome"])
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
    from easyicu.databases.profiles import normalize_database_key
    from easyicu.research_agent.planning.question_requirements import source_icu_population_database

    question = str(study.get("question") or "")
    if not question.strip():
        return []
    source = study.get("data_source")
    design = study.get("analysis_design")
    database = None
    if isinstance(source, Mapping) and isinstance(design, Mapping) and design.get("analysis_unit") == "icu_stay":
        try:
            database = normalize_database_key(str(source.get("database") or ""))
        except KeyError:
            pass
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
        and (database is None or source_icu_population_database(head) != database)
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


def runtime_configuration_review(
    payloads: Mapping[str, Any],
) -> tuple[Mapping[str, Any] | None, list[str]]:
    """Read the runtime compiler's inputs from the immutable scientific review."""
    review = payloads.get("scientific_plan_review.json")
    facts = review.get("facts") if isinstance(review, Mapping) else None
    if not isinstance(facts, Mapping):
        return None, []
    buckets = facts.get("remediation_buckets")
    codes = buckets.get("runtime_capability") if isinstance(buckets, Mapping) else None
    return facts, codes if isinstance(codes, list) else []


def trajectory_runtime_default(payloads: Mapping[str, Any], runtime_codes: Sequence[str]) -> bool:
    """Recommend sealing the supported trajectory design only if it owns every blocker."""
    review = payloads.get("scientific_plan_review.json")
    if not isinstance(review, Mapping) or review.get("approval_allowed") is not False:
        return False
    blockers = [
        finding for finding in review.get("findings") or ()
        if isinstance(finding, Mapping) and finding.get("severity") == "blocker"
    ]
    return (
        any(finding.get("code") == _TRAJECTORY_OWNER_FINDING for finding in blockers)
        and all(
            finding.get("code") in runtime_codes and not finding.get("requires_user_authorization")
            for finding in blockers
        )
    )


def trajectory_runtime_card(
    *, study: Mapping[str, Any], run: Mapping[str, Any], payloads: Mapping[str, Any],
    compiled: CompiledAgentPlanConfiguration | None = None,
) -> dict[str, Any] | None:
    """Offer the plan's verified fixed-window estimand without adopting it."""
    from easyicu.webserver.study_contexts import scientific_configuration_sha256

    revision = study.get("revision")
    review = payloads.get("scientific_plan_review.json")
    plan = payloads.get("agent_plan.json")
    run_id = run.get("run_id")
    if (
        type(revision) is not int or revision < 1
        or not isinstance(run_id, str) or not run_id
        or study.get("trajectory_design")
        or not isinstance(plan, Mapping) or canonical_analysis_family(plan.get("analysis_type")) != "trajectory_clustering"
        or not isinstance(review, Mapping)
        or not re.fullmatch(r"[a-f0-9]{64}", str(review.get("plan_sha256") or ""))
        or not any(
            isinstance(step, Mapping) and step.get("planned_analysis_role") == "primary"
            for step in plan.get("steps") or ()
        )
        or any(finding.get("requires_user_authorization") for finding in review.get("findings") or ()
               if isinstance(finding, Mapping))
    ):
        return None
    facts, codes = runtime_configuration_review(payloads)
    if not trajectory_runtime_default(payloads, codes):
        return None
    study_digest = scientific_configuration_sha256(dict(study))
    if run.get("scientific_configuration_sha256") != study_digest:
        return None
    if compiled is None:
        try:
            compiled = compile_agent_plan_configuration(
                study=study, agent_plan=plan, runtime_finding_codes=codes,
                review_facts=facts, patient_cluster_available=True,
                first_stay_coordinate_available=True if _first_stay_restriction_bound(study) else None,
            )
        except PlanDecisionError:
            return None
    design = compiled.patch["trajectory_design"]
    start, end, grid = (design[key] for key in _TRAJECTORY_WINDOW_FIELDS)
    names_en, names_zh = zip(*(_reader_labels(concept) for concept in design["coordinate_concepts"]))
    window = (facts["trajectory_representation"].get("trajectory_window") or {})
    basis = {
        "en": "The trajectory owner can model the reviewed variables on this fixed grid.",
        "zh": "轨迹分析组件可以在该固定网格上对已审阅变量建模。",
    }
    if window.get("source") != "question":
        basis = {
            "en": "The trajectory owner can use this proposed window and grid to define the primary estimand.",
            "zh": "轨迹分析组件可用此建议窗口和网格界定主要估计目标。",
        }
    estimand = {
        "en": f"The proposed estimand is trajectory classes for {', '.join(names_en)}, "
              f"from {start:g} h to {end:g} h after ICU admission on a {grid:g} h grid. "
              "The time grid replaces the candidate plan's single value per stay.",
        "zh": f"拟议估计目标为{'、'.join(names_zh)}的轨迹类别，"
              f"按 ICU 入科后 {start:g} 至 {end:g} 小时、每 {grid:g} 小时一个时间格界定。"
              "时间网格将替代候选方案中每次住院的单个值。",
    }
    option = TRAJECTORY_WINDOW_OPTION
    body = {
        "study_revision": revision,
        "estimand": estimand,
        "options": [{
            **_decision_option(
                option, "Use the reviewed fixed-window trajectory design", "采用已审阅的固定窗轨迹设计",
                estimand["en"], estimand["zh"],
            ),
            "recommended": True,
        }],
        **confirm_choice(option, basis["en"], basis["zh"]),
    }
    return {
        **body, "card_sha256": canonical_sha256({
            "card": body, "run_id": run_id, "study": study_digest,
            "review": review, "trajectory_design": design,
        }),
    }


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
    if spec.get("question_zh") and not str(finding.get("authorization_question") or "").strip():
        row["question_zh"] = str(spec["question_zh"])[:1_200]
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


def _compile_population_missing_policy_choice(
    *, study: Mapping[str, Any], option_id: str,
    decision_card: Mapping[str, Any] | None, card_sha256: str | None,
) -> CompiledPlanDecision:
    from easyicu.research_agent.planning.population_spec import POPULATION_MISSING_POLICY_OPTIONS

    if not isinstance(decision_card, Mapping) or not card_sha256 or card_sha256 != decision_card.get("card_sha256"):
        raise PlanDecisionError("plan_decision_card_mismatch", "The population review changed. Reload it before choosing.")
    if option_id not in POPULATION_MISSING_POLICY_OPTIONS:
        raise PlanDecisionError("plan_decision_option_unknown", "Choose one of the reviewed missing-value policies.")
    confirmations = ScientificConfiguration.inspect(study).merge_confirmations()
    for keys in decision_card["confirmation_keys"]:
        for key in keys.values():
            confirmations.pop(key, None)
        confirmations[keys[option_id]] = True
    option = next(row for row in decision_card["options"] if row["option_id"] == option_id)
    return CompiledPlanDecision(
        patch={"confirmations": confirmations}, display_label_en=option["label_en"], display_label_zh=option["label_zh"],
        next_action="replan",
    )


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
    from .population_spec_review import POPULATION_DECISION

    if code == POPULATION_DECISION:
        return _compile_population_missing_policy_choice(
            study=study, option_id=option, decision_card=decision_card, card_sha256=card_sha256,
        )
    if code == COVARIATE_OPERATIONALIZATION_DECISION:
        return _compile_covariate_operationalization_decision(
            option_id=option,
            study=study,
            decision_card=decision_card,
            card_sha256=card_sha256,
        )
    if code == ROSTER_ARRANGEMENT_DECISION:
        return _compile_roster_arrangement_decision(
            option_id=option,
            study=study,
            agent_plan=agent_plan,
            decision_card=decision_card,
            card_sha256=card_sha256,
        )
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
        primary_requirement = _primary_requirement(agent_plan) or {}
        recorded_rationales = (
            dict(primary_requirement.get("covariate_rationales") or {})
            if isinstance(primary_requirement, Mapping)
            else {}
        )
        recorded_roles = (
            dict(primary_requirement.get("covariate_temporal_roles") or {})
            if isinstance(primary_requirement, Mapping)
            else {}
        )
        rationales = {
            covariate: (
                "入 ICU 时已确定的基线人口学因素，可能同时关联主要暴露与结局。"
                if covariate in {"age", "sex"}
                else (
                    str(recorded_rationales[covariate]).strip()
                    if str(recorded_rationales.get(covariate) or "").strip()
                    else "候选计划提出的基线混杂因素；仅在研究时间零点前可用时纳入调整。"
                )
            )
            for covariate in covariates
        }
        temporal_roles = {
            covariate: (
                str(recorded_roles[covariate])
                if recorded_roles.get(covariate)
                in {"baseline_static", "at_or_before_time_zero"}
                else "baseline_static"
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
                "covariate_temporal_roles": temporal_roles,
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
        if code == CAPABILITY_GAP_CONFIRMATION_DECISION_CODE and decision_card is not None:
            expected_sha = str(decision_card.get("card_sha256") or "")
            if (
                len(expected_sha) != 64
                or not hmac.compare_digest(str(card_sha256 or ""), expected_sha)
            ):
                raise PlanDecisionError(
                    "plan_decision_source_superseded",
                    "The capability-gap decision changed; reload its current card before choosing it.",
                    details={"decision_code": code},
                )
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


# ---------------------------------------------------------------------------
# Covariate operationalization & roster arrangement typed plan decisions
# ---------------------------------------------------------------------------

COVARIATE_OPERATIONALIZATION_DECISION = "COVARIATE_OPERATIONALIZATION_REQUIRED"
COVARIATE_OMISSION_OPTION = "remove_unoperationalizable_covariates"
COVARIATE_REVISION_OPTION = "regenerate_plan_revise_covariates"
ROSTER_ARRANGEMENT_DECISION = "ROSTER_ARRANGEMENT_CHOICE"
COVARIATE_OPERATIONALIZATION_CONFIRMED_KEY = "plan_covariate_operationalization_confirmed"
COVARIATE_DROPPED_LIMITATION_KEY = "plan_covariate_dropped_limitation_recorded"

_ROSTER_ARRANGEMENT_CONFIRMATION_KEYS: Dict[str, str] = {
    "analyse_both": "plan_roster_arrangement_analyse_both",
    "primary_and_secondary": "plan_roster_arrangement_primary_and_secondary",
    "use_first_only": "plan_roster_arrangement_use_first_only",
    "use_second_only": "plan_roster_arrangement_use_second_only",
}


def _canonical_card_sha256(payload: Mapping[str, Any]) -> str:
    import hashlib
    import json

    body = {k: v for k, v in payload.items() if k != "card_sha256"}
    encoded = json.dumps(
        body,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def host_derived_covariate_bindings_for_card(
    bindings: Sequence[Mapping[str, Any]],
) -> list[Dict[str, Any]]:
    """Project host-derived covariate bindings onto the plan card for user review."""

    rows: list[Dict[str, Any]] = []
    for raw in bindings or ():
        if not isinstance(raw, Mapping):
            continue
        declared = str(raw.get("declared") or "").strip()
        materialized = str(raw.get("materialized") or "").strip()
        if not declared or not materialized:
            continue
        source = str(raw.get("source") or "host_derived").strip() or "host_derived"
        basis = str(raw.get("resolution_basis") or "host_derived").strip() or "host_derived"
        user_reviewed = bool(raw.get("user_reviewed") is True)
        rows.append(
            {
                "declared": declared,
                "materialized": materialized,
                "source": source,
                "resolution_basis": basis,
                "user_reviewed": user_reviewed,
                "note_en": (
                    f"Host-derived binding: {declared} -> {materialized} "
                    f"({basis}; review before plan approval)."
                ),
                "note_zh": (
                    f"主机自动绑定：{declared} -> {materialized}"
                    f"（依据：{basis}；批准计划前请核对）。"
                ),
            }
        )
    return rows


def build_covariate_operationalization_decision_card(
    *,
    missing_covariates: Sequence[str],
    candidate_columns: Mapping[str, Sequence[str]],
    resolution_status: Mapping[str, str] | None = None,
    declared_covariates: Sequence[str] = (),
    operationalizations: Mapping[str, str] | None = None,
    default_columns: Mapping[str, str] | None = None,
    unoperationalizable_primary_roles: Sequence[str] = (),
    column_collision: bool = False,
) -> Dict[str, Any]:
    """Build a signed typed decision card when exact covariates lack a 1-to-1 column."""

    missing = list(dict.fromkeys(
        str(item).strip() for item in missing_covariates if str(item or "").strip()
    ))
    target = missing[0] if missing else ""
    declared = [str(item).strip() for item in declared_covariates if str(item or "").strip()]
    blocked_roles = [
        role for role in ("primary_exposure", "outcome")
        if role in unoperationalizable_primary_roles
    ]
    normalized_candidates: Dict[str, list[str]] = {}
    for cov in missing:
        raw_cols = candidate_columns.get(cov) if isinstance(candidate_columns, Mapping) else ()
        cols: list[str] = []
        for col in raw_cols or ():
            cleaned = str(col or "").strip()
            if cleaned and cleaned not in cols:
                cols.append(cleaned)
        normalized_candidates[cov] = cols

    normalized_status: Dict[str, str] = {}
    for cov in missing:
        status_val = (
            str(resolution_status.get(cov) or "").strip()
            if isinstance(resolution_status, Mapping)
            else ""
        )
        if not status_val:
            status_val = "absent" if not normalized_candidates.get(cov) else "ambiguous"
        normalized_status[cov] = status_val

    options: list[Dict[str, Any]] = []
    defaults = {
        cov: column for cov, column in (default_columns or {}).items()
        if column in normalized_candidates.get(cov, ())
    } if isinstance(default_columns, Mapping) and not (column_collision or blocked_roles) else {}
    default_option_id = None
    if target in declared and not blocked_roles:
        for col in normalized_candidates.get(target, ()):
            option_id = f"bind_column__{target}__{col}"
            if col == defaults.get(target):
                default_option_id = option_id
            options.append(
                {
                    "option_id": option_id,
                    "kind": "decision",
                    "action": "bind_column",
                    "covariate": target,
                    "column": col,
                    "label_en": f"Bind {target} to {col}" + (
                        " (registered default)" if option_id == default_option_id else ""
                    ),
                    "label_zh": f"将 {target} 绑定到列 {col}" + (
                        "（已注册的默认操作）" if option_id == default_option_id else ""
                    ),
                    "effect_en": (
                        f"Record user-reviewed binding {target} -> {col} in "
                        "covariate_operationalizations and regenerate the plan."
                    ),
                    "effect_zh": f"记录研究者核对的列绑定 {target} -> {col} 并重新生成计划。",
                }
            )
    if missing and not blocked_roles and set(missing).issubset(declared):
        omitted = [target] if column_collision else missing
        names_en, names_zh = ", ".join(omitted), "、".join(omitted)
        options.append(
            {
                "option_id": COVARIATE_OMISSION_OPTION,
                "kind": "decision",
                "action": "drop_covariate",
                "omitted_covariates": omitted,
                "label_en": "Remove covariates and record a limitation",
                "label_zh": "移除协变量并记录局限",
                "effect_en": (
                    f"Remove {names_en} from the adjustment set and generate a "
                    "new plan for review. The report will state this limitation."
                ),
                "effect_zh": f"从调整集中移除 {names_zh}，并生成新计划供审核。报告将说明这一局限。",
            }
        )
    options.append(
        {
            "option_id": COVARIATE_REVISION_OPTION,
            "kind": "decision",
            "action": "revise_study",
            "label_en": "Revise the question or covariates",
            "label_zh": "修改研究问题或协变量",
            "effect_en": "Open a draft to specify what should change before generating a new plan.",
            "effect_zh": "打开草稿，填写修改内容后再生成新计划。",
            "draft_en": "Revise the research question or adjustment covariates as follows: ",
            "draft_zh": "请按以下内容修改研究问题或调整协变量：",
        }
    )

    if blocked_roles:
        question_text = (
            "The primary exposure or outcome cannot be operationalized on the "
            "bound data. Revise the study before generating a new plan."
        )
    elif target and normalized_candidates.get(target):
        question_text = (
            f"Exact covariate '{target}' needs a reviewed binding to a materialized column."
        )
    elif target:
        question_text = (
            f"The bound export has no usable column binding for {', '.join(missing)}."
        )
    else:
        question_text = (
            "An exact covariate requires a user-reviewed materialized-column binding."
        )

    card: Dict[str, Any] = {
        "schema_version": "easyicu.covariate_operationalization_card/1",
        "decision_code": COVARIATE_OPERATIONALIZATION_DECISION,
        "target_covariate": target,
        "missing_covariates": missing,
        "declared_covariates": declared,
        "candidate_columns": normalized_candidates,
        "resolution_status": normalized_status,
        "previous_operationalizations": {
            name: operationalizations[name] for name in missing
            if operationalizations and operationalizations.get(name)
        },
        "unoperationalizable_primary_roles": blocked_roles,
        "column_collision": column_collision,
        "question": question_text,
        "options": options,
        **({"default_columns": defaults} if defaults else {}),
        **({"default_option_id": default_option_id} if default_option_id else {}),
    }
    if default_option_id:
        card.update(confirm_choice(
            default_option_id, "This source registers the column as the default binding for the requested covariate.",
            "当前数据源将该列登记为所请求协变量的默认绑定。",
        ))
    else:
        card.update(forward_action=COVARIATE_REVISION_OPTION)
    card["card_sha256"] = _canonical_card_sha256(card)
    return card


def _unoperationalizable_primary_roles(
    study: Mapping[str, Any],
    missing: Sequence[str],
    reported_roles: Sequence[str],
) -> list[str]:
    configuration = ScientificConfiguration.inspect(study)
    raw_operations = study.get("covariate_operationalizations")
    operationalizations = raw_operations if isinstance(raw_operations, Mapping) else {}
    names = {name.casefold() for name in missing}
    names.update(str(operationalizations.get(name) or "").casefold() for name in missing)
    names.discard("")
    return [
        role
        for role, executable in (
            ("primary_exposure", configuration.executable_primary_exposure()),
            ("outcome", configuration.executable_target_outcome()),
        )
        if role in reported_roles
        or str(study.get(role) or "").casefold() in names
        or (executable and executable.casefold() in names)
    ]


def _covariate_operationalization_decision_is_resolved(study: Mapping[str, Any]) -> bool:
    confirmations = study.get("confirmations")
    if not isinstance(confirmations, Mapping):
        return False
    return bool(
        confirmations.get(COVARIATE_OPERATIONALIZATION_CONFIRMED_KEY) is True
        or confirmations.get(COVARIATE_DROPPED_LIMITATION_KEY) is True
    )


def _compile_covariate_operationalization_decision(
    *,
    option_id: str,
    study: Mapping[str, Any],
    decision_card: Mapping[str, Any] | None,
    card_sha256: str | None,
) -> CompiledPlanDecision:
    if not isinstance(decision_card, Mapping) or not decision_card:
        raise PlanDecisionError(
            "plan_decision_card_missing",
            "A covariate operationalization choice requires its signed decision card.",
            details={"decision_code": COVARIATE_OPERATIONALIZATION_DECISION},
        )
    expected_sha = str(decision_card.get("card_sha256") or "").strip()
    requires_sha = option_id in {COVARIATE_OMISSION_OPTION, COVARIATE_REVISION_OPTION}
    if expected_sha != _canonical_card_sha256(decision_card) or (
        (card_sha256 or requires_sha) and card_sha256 != expected_sha
    ):
        raise PlanDecisionError(
            "plan_decision_card_mismatch",
            "The covariate operationalization decision card is stale; refresh before applying.",
            details={
                "decision_code": COVARIATE_OPERATIONALIZATION_DECISION,
                "expected_card_sha256": expected_sha,
            },
        )
    raw_options = decision_card.get("options")
    options = [row for row in (raw_options or ()) if isinstance(row, Mapping)]
    chosen = next(
        (row for row in options if str(row.get("option_id") or "") == option_id),
        None,
    )
    if chosen is None:
        raise PlanDecisionError(
            "plan_decision_option_unknown",
            "The selected covariate operationalization option is not on this decision card.",
            details={
                "decision_code": COVARIATE_OPERATIONALIZATION_DECISION,
                "option_id": option_id,
            },
        )
    if str(chosen.get("kind") or "") == "prefill":
        raise PlanDecisionError(
            "plan_decision_requires_study_revision",
            "This option prefills a revision request instead of recording a column binding.",
            details={
                "decision_code": COVARIATE_OPERATIONALIZATION_DECISION,
                "option_id": option_id,
            },
        )

    action = str(chosen.get("action") or "").strip()
    target_cov = str(chosen.get("covariate") or "").strip()
    configuration = ScientificConfiguration.inspect(study)

    if action == "bind_column":
        column = str(chosen.get("column") or "").strip()
        candidate_map = decision_card.get("candidate_columns")
        allowed_cols = (
            [str(item or "").strip() for item in (candidate_map.get(target_cov) or ())]
            if isinstance(candidate_map, Mapping)
            else []
        )
        if not target_cov or not column or column not in allowed_cols:
            raise PlanDecisionError(
                "plan_decision_option_unknown",
                "Cannot bind a covariate to a column outside the verified candidate list.",
                details={
                    "decision_code": COVARIATE_OPERATIONALIZATION_DECISION,
                    "option_id": option_id,
                    "covariate": target_cov,
                    "column": column,
                },
            )
        existing_ops = study.get("covariate_operationalizations")
        updated_ops = dict(existing_ops) if isinstance(existing_ops, Mapping) else {}
        updated_ops[target_cov] = column
        return CompiledPlanDecision(
            patch={
                "covariate_operationalizations": updated_ops,
                "confirmations": configuration.merge_confirmations(
                    **{COVARIATE_OPERATIONALIZATION_CONFIRMED_KEY: True}
                ),
            },
            display_label_en=f"Bind {target_cov} to {column}",
            display_label_zh=f"已将 {target_cov} 绑定到 {column}",
            next_action="replan",
        )

    if action == "revise_study":
        return CompiledPlanDecision(
            patch={},
            display_label_en=str(chosen["label_en"]),
            display_label_zh=str(chosen["label_zh"]),
            next_action="revise_study",
            revision_draft={"en": str(chosen["draft_en"]), "zh": str(chosen["draft_zh"])},
        )

    if action == "drop_covariate":
        from easyicu.research_agent.planning.adjustment_authority import (
            COVARIATE_OPERATIONALIZATION_OMISSIONS,
        )

        omitted = tuple(chosen.get("omitted_covariates") or ())
        missing = tuple(decision_card.get("missing_covariates") or ())
        roles = decision_card.get("unoperationalizable_primary_roles") or ()
        roster = configuration.covariates()
        if (
            configuration.covariate_selection() != "exact"
            or not omitted
            or not set(omitted).issubset(set(missing) & set(roster))
            or _unoperationalizable_primary_roles(study, missing, roles)
        ):
            raise PlanDecisionError(
                "plan_decision_option_not_applicable",
                "Only unresolved adjustment covariates can be omitted from the bound roster.",
            )
        execution = dict(study.get("execution_concepts") or {})
        execution["covariates"] = [name for name in roster if name not in omitted]
        status = decision_card["resolution_status"]
        omissions = dict(study.get(COVARIATE_OPERATIONALIZATION_OMISSIONS) or {})
        omissions.update({name: status[name] for name in omitted})
        return CompiledPlanDecision(
            patch={
                "covariates": [name for name in (study.get("covariates") or roster) if name not in omitted],
                "execution_concepts": execution,
                **{
                    field: {
                        name: value for name, value in (study.get(field) or {}).items()
                        if name not in omitted
                    }
                    for field in (
                        "covariate_rationales", "covariate_temporal_roles",
                        "covariate_operationalizations",
                    )
                },
                COVARIATE_OPERATIONALIZATION_OMISSIONS: omissions,
                "confirmations": configuration.merge_confirmations(
                    **{
                        COVARIATE_DROPPED_LIMITATION_KEY: True,
                        COVARIATE_OPERATIONALIZATION_CONFIRMED_KEY: True,
                    }
                ),
            },
            display_label_en=str(chosen["label_en"]),
            display_label_zh=str(chosen["label_zh"]),
            next_action="replan",
        )

    raise PlanDecisionError(
        "plan_decision_option_unknown",
        "The selected covariate operationalization action is not supported.",
        details={
            "decision_code": COVARIATE_OPERATIONALIZATION_DECISION,
            "option_id": option_id,
        },
    )


def pending_covariate_operationalization_question(
    study: Mapping[str, Any],
    payloads: Mapping[str, Any] | None,
) -> Dict[str, Any] | None:
    """Project an unresolved covariate-operationalization stop as a typed card question."""

    if not isinstance(payloads, Mapping):
        return None
    detail: Mapping[str, Any] | None = None
    card_raw: Mapping[str, Any] | None = None

    qg = payloads.get("quality_gate.json")
    if isinstance(qg, Mapping):
        gate = qg.get("gate") if isinstance(qg.get("gate"), Mapping) else qg
        reason = str(gate.get("reason") or gate.get("code") or "").strip()
        gate_detail = gate.get("detail") if isinstance(gate.get("detail"), Mapping) else (
            gate.get("details") if isinstance(gate.get("details"), Mapping) else None
        )
        if reason == "web_covariate_operationalization_required" or (
            isinstance(gate_detail, Mapping)
            and (
                gate_detail.get("reason_code") == "web_covariate_operationalization_required"
                or gate_detail.get("decision_code") == COVARIATE_OPERATIONALIZATION_DECISION
            )
        ):
            detail = gate_detail or {}

    if detail is None:
        manifest = payloads.get("source_run_manifest.json")
        if isinstance(manifest, Mapping):
            err = manifest.get("error") if isinstance(manifest.get("error"), Mapping) else manifest
            if str(err.get("code") or "").strip() == "web_covariate_operationalization_required":
                err_details = err.get("details")
                detail = err_details if isinstance(err_details, Mapping) else {}

    if detail is None:
        sci_review = payloads.get("scientific_plan_review.json")
        findings = (
            sci_review.get("findings")
            if isinstance(sci_review, Mapping)
            else None
        )
        if isinstance(findings, Sequence) and not isinstance(findings, (str, bytes)):
            for item in findings:
                if (
                    isinstance(item, Mapping)
                    and str(item.get("code") or "").strip()
                    == COVARIATE_OPERATIONALIZATION_DECISION
                ):
                    ctx = item.get("decision_context")
                    detail = ctx if isinstance(ctx, Mapping) else item
                    break

    if detail is None:
        return None

    if isinstance(detail.get("decision_card"), Mapping):
        card_raw = detail["decision_card"]
    elif detail.get("decision_code") == COVARIATE_OPERATIONALIZATION_DECISION and isinstance(
        detail.get("options"), Sequence
    ):
        card_raw = detail

    missing_source = (
        card_raw.get("missing_covariates")
        if isinstance(card_raw, Mapping) and card_raw.get("missing_covariates")
        else detail.get("missing_operationalizations") or detail.get("colliding_covariates")
    )
    if not isinstance(missing_source, Sequence) or isinstance(missing_source, (str, bytes)):
        missing_source = ()
    missing = [
        str(item or "").strip()
        for item in (missing_source or ())
        if str(item or "").strip()
    ]
    configuration = ScientificConfiguration.inspect(study)
    try:
        exact = configuration.covariate_selection() == "exact"
        study_covs = list(configuration.covariates())
    except ScientificConfigurationError:
        exact, study_covs = False, []
    study_ops = study.get("covariate_operationalizations")
    study_ops = study_ops if isinstance(study_ops, Mapping) else {}
    previous_ops = (card_raw or detail).get("previous_operationalizations")
    if not isinstance(previous_ops, Mapping):
        # Older stops did not record the unresolved binding. The original
        # configuration digest proves an existing binding was part of that stop.
        run_context = payloads.get("run_context.json")
        recorded_sha = (
            run_context.get("scientific_configuration_sha256")
            if isinstance(run_context, Mapping) else None
        )
        if recorded_sha:
            from easyicu.webserver.study_contexts import scientific_configuration_sha256

            if recorded_sha == scientific_configuration_sha256(study):
                previous_ops = study_ops
    reported_roles = detail.get("unoperationalizable_primary_roles") or (
        card_raw or {}
    ).get("unoperationalizable_primary_roles") or ()
    blocked_roles = _unoperationalizable_primary_roles(study, missing, reported_roles)
    still_missing = [
        cov for cov in missing
        if (not exact or cov in study_covs)
        and (
            study_ops.get(cov) == previous_ops.get(cov)
            if isinstance(previous_ops, Mapping)
            else not study_ops.get(cov) or study_ops[cov] == cov
        )
    ]
    if missing and not still_missing and not blocked_roles:
        return None

    candidate_columns = (
        card_raw.get("candidate_columns")
        if isinstance(card_raw, Mapping) and isinstance(card_raw.get("candidate_columns"), Mapping)
        else (
            detail.get("candidate_columns")
            if isinstance(detail.get("candidate_columns"), Mapping)
            else {}
        )
    )
    resolution_status = (
        card_raw.get("resolution_status")
        if isinstance(card_raw, Mapping) and isinstance(card_raw.get("resolution_status"), Mapping)
        else (
            detail.get("resolution_status")
            if isinstance(detail.get("resolution_status"), Mapping)
            else {}
        )
    )
    card = build_covariate_operationalization_decision_card(
        missing_covariates=still_missing,
        candidate_columns=candidate_columns,
        resolution_status=resolution_status,
        declared_covariates=study_covs if exact else (),
        operationalizations=study_ops,
        default_columns=(card_raw or {}).get("default_columns"),
        unoperationalizable_primary_roles=blocked_roles,
        column_collision=(
            (card_raw or detail).get("column_collision") is True
            or bool(detail.get("colliding_covariates"))
        ),
    )
    return {
        "code": COVARIATE_OPERATIONALIZATION_DECISION,
        "question": str(card.get("question") or ""),
        "evidence": (
            f"Unresolved exact covariates: {', '.join(still_missing)}."
            if still_missing else ""
        ),
        "remediation": (
            "Revise the research question or adjustment covariates."
            if blocked_roles else "Choose how to revise the adjustment configuration."
        ),
        "decision_context": card,
    }


def build_roster_arrangement_options(
    *,
    primary_column: str,
    additional_columns: Sequence[str],
    role: str = "exposure",
) -> list[Dict[str, Any]]:
    """Build typed card options for arranging two or more related columns."""

    first = str(primary_column or "").strip()
    extras = [str(item or "").strip() for item in additional_columns if str(item or "").strip()]
    second = extras[0] if extras else ""
    others_en = ", ".join(extras)
    others_zh = "、".join(extras)
    subject_en = "covariates" if role == "covariate" else "exposures"
    subject_zh = "协变量" if role == "covariate" else "暴露变量"
    return [
        {
            "option_id": "analyse_both",
            "kind": "decision",
            "label_en": f"Analyse both ({first} and {others_en})",
            "label_zh": f"两者都分别分析（{first} 与 {others_zh}）",
            "effect_en": (
                f"Keep both related {subject_en} ({first} and {others_en}) and "
                "analyse them in parallel."
            ),
            "effect_zh": f"保留两个相关{subject_zh}（{first} 与 {others_zh}）并分别进行平行分析。",
        },
        {
            "option_id": "primary_and_secondary",
            "kind": "decision",
            "label_en": f"Keep {first} primary and {others_en} secondary",
            "label_zh": f"保留 {first} 为主要、{others_zh} 为次要",
            "effect_en": (
                f"Keep {first} as primary and analyse {others_en} separately as secondary."
            ),
            "effect_zh": f"保留 {first} 为主分析，将 {others_zh} 作为独立的次要分析。",
        },
        {
            "option_id": "use_first_only",
            "kind": "decision",
            "label_en": f"Use {first} only",
            "label_zh": f"仅使用 {first}",
            "effect_en": f"Analyse {first} only and omit {others_en}.",
            "effect_zh": f"仅分析 {first}，不再纳入 {others_zh}。",
        },
        {
            "option_id": "use_second_only",
            "kind": "decision",
            "label_en": f"Use {second} only" if second else "Use the second column only",
            "label_zh": f"仅使用 {second}" if second else "仅使用第二列",
            "effect_en": (
                f"Switch to analysing {second} only and omit {first}."
                if second
                else "Switch to analysing the second column only."
            ),
            "effect_zh": (
                f"改为仅分析 {second}，不再纳入 {first}。"
                if second
                else "改为仅分析第二列。"
            ),
        },
    ]


def _roster_arrangement_decision_is_resolved(study: Mapping[str, Any]) -> bool:
    confirmations = study.get("confirmations")
    if not isinstance(confirmations, Mapping):
        return False
    return any(
        confirmations.get(key) is True
        for key in _ROSTER_ARRANGEMENT_CONFIRMATION_KEYS.values()
    )


def _roster_source_concepts(study: Mapping[str, Any]) -> frozenset[str] | None:
    from fastapi import HTTPException

    from easyicu.webserver.catalog import _registered_source_concepts

    source = study.get("data_source")
    if not isinstance(source, Mapping):
        return None
    try:
        return _registered_source_concepts(dict(source))
    except (HTTPException, OSError, ValueError):
        return None


def pending_roster_arrangement_question(
    study: Mapping[str, Any],
    payloads: Mapping[str, Any] | None = None,
    *,
    review_summary: Mapping[str, Any] | None = None,
) -> Dict[str, Any] | None:
    """Return the unresolved typed roster/exposure arrangement question, or None."""

    if _roster_arrangement_decision_is_resolved(study):
        return None

    primary = ""
    additional: list[str] = []
    question_text = ""
    evidence_text = ""
    role = "exposure"

    def _extract_choice(choice: Mapping[str, Any], *, quote: str = "") -> None:
        nonlocal primary, additional, question_text, evidence_text, role
        p = str(choice.get("primary_exposure") or choice.get("primary") or choice.get("primary_column") or "").strip()
        raw_add = (
            choice.get("additional_exposures")
            if choice.get("additional_exposures") is not None
            else (
                choice.get("additional")
                if choice.get("additional") is not None
                else choice.get("additional_columns")
            )
        )
        add = [
            str(item or "").strip()
            for item in (raw_add or ())
            if str(item or "").strip() and str(item or "").strip() != p
        ]
        if p and add:
            primary = p
            additional = add
            question_text = str(choice.get("question") or "").strip()
            evidence_text = str(quote or "").strip()
            raw_role = str(choice.get("role") or "").strip()
            if raw_role in {"exposure", "covariate"}:
                role = raw_role

    if isinstance(payloads, Mapping):
        for key in ("question_requirements_review.json", "question_requirements.json"):
            qr = payloads.get(key)
            if not isinstance(qr, Mapping):
                continue
            judged = qr.get("judged")
            if not isinstance(judged, Sequence) or isinstance(judged, (str, bytes)):
                continue
            for item in judged:
                if not isinstance(item, Mapping):
                    continue
                if str(item.get("disposition") or "") != "not_covered":
                    continue
                choice = item.get("exposure_choice")
                if isinstance(choice, Mapping):
                    _extract_choice(choice, quote=str(item.get("quote") or ""))
                    if primary and additional:
                        break
            if primary and additional:
                break

        if not (primary and additional):
            sci = payloads.get("scientific_plan_review.json")
            findings = sci.get("findings") if isinstance(sci, Mapping) else None
            if isinstance(findings, Sequence) and not isinstance(findings, (str, bytes)):
                for item in findings:
                    if (
                        isinstance(item, Mapping)
                        and str(item.get("code") or "").strip() == ROSTER_ARRANGEMENT_DECISION
                    ):
                        ctx = item.get("decision_context")
                        if isinstance(ctx, Mapping):
                            _extract_choice(ctx, quote=str(item.get("evidence") or ""))
                            if not question_text:
                                question_text = str(item.get("question") or "").strip()
                            break

    if not (primary and additional) and isinstance(review_summary, Mapping):
        arr = review_summary.get("exposure_arrangement")
        if isinstance(arr, Mapping):
            _extract_choice(arr)
        if not (primary and additional):
            qr_rows = review_summary.get("question_requirements")
            if isinstance(qr_rows, Sequence) and not isinstance(qr_rows, (str, bytes)):
                for row in qr_rows:
                    if isinstance(row, Mapping) and isinstance(row.get("exposure_choice"), Mapping):
                        _extract_choice(row["exposure_choice"], quote=str(row.get("quote") or ""))
                        if primary and additional:
                            break

    if not primary or not additional:
        return None

    options = build_roster_arrangement_options(
        primary_column=primary,
        additional_columns=additional,
        role=role,
    )
    limitation = None
    readings = []
    source = study.get("data_source")
    if role == "exposure" and isinstance(source, Mapping) and source.get("path"):
        from easyicu.webserver.research_launch_scientific import (
            checked_stated_variables,
            source_authority_export_path,
        )

        try:
            readings = checked_stated_variables(
                [], question=evidence_text, source={**source, "path": source_authority_export_path(study)},
                operational_columns=(primary, *additional),
            )
        except (OSError, ValueError):
            readings = []
        missing = [row["variable"] for row in readings if row["source_status"] == "unavailable"]
        if missing:
            limitation = {"reason_code": "exposure_arrangement_source_unavailable", "missing_concepts": missing}
            available_options = {
                option for option, column in (("use_first_only", primary), ("use_second_only", additional[0]))
                if column not in missing
            }
            options = [option for option in options if option["option_id"] in available_options]
            question_text = f"The bound data source cannot supply {', '.join(missing)} for this exposure analysis."
    decision_context: Dict[str, Any] = {
        "decision_code": ROSTER_ARRANGEMENT_DECISION,
        "role": role,
        "primary_column": primary,
        "additional_columns": additional,
        "options": options,
    }
    if limitation is not None:
        decision_context["limitation"] = limitation
    available = (
        frozenset(row["variable"] for row in readings if row["source_status"] == "available")
        if readings
        else _roster_source_concepts(study)
    )
    if available is not None and primary not in available:
        revise = revise_option(
            "prepare_primary_exposure", "Prepare data for the primary variable", "准备主要变量的数据",
            "Prepare a source with a verified input for the primary variable: ",
            "请准备可核验主要变量输入的数据源：",
        )
        decision_context.update(options=[*options, revise], forward_action=revise["option_id"])
    elif limitation is not None:
        decision_context.update(confirm_choice(
            "use_first_only",
            "The source supports the primary exposure. Confirm to omit the unavailable exposures.",
            "当前数据源支持主要暴露。确认后将省略数据源无法提供的暴露。",
        ))
    elif role == "exposure":
        all_available = available is not None and all(column in available for column in additional)
        arrangement = next(row for row in options if row["option_id"] == "primary_and_secondary")
        arrangement.update(
            label_en=f"Keep {primary} primary and use the additional exposures for sensitivity analyses",
            label_zh=f"保留 {primary} 为主要暴露，其余暴露用于敏感性分析",
            effect_en="Evaluate the alternative exposures in sensitivity analyses once their inputs and analysis are verified.",
            effect_zh="核验其他暴露的输入与分析方案后，将其用于敏感性分析。",
        )
        decision_context.update(confirm_choice(
            "primary_and_secondary",
            f"The question names {primary} first. The source records the other exposures for separate sensitivity planning."
            if all_available else
            f"The question names {primary} first. Sensitivity analyses using the other exposures need verified inputs and an analysis method.",
            f"题面首先列出 {primary}。数据源记录了其他暴露，可分别规划敏感性分析。"
            if all_available else
            f"题面首先列出 {primary}。其他暴露的敏感性分析需要核验输入和分析方法。",
        ))
    else:
        decision_context.update(confirm_choice(*_AUTHORIZATION_RECOMMENDATIONS[ROSTER_ARRANGEMENT_DECISION]))
    decision_context["card_sha256"] = _canonical_card_sha256(decision_context)
    others = ", ".join(additional)
    return {
        "code": ROSTER_ARRANGEMENT_DECISION,
        "question": question_text
        or f"How should {primary} and {others} be arranged in the analysis plan?",
        "evidence": evidence_text
        or f"The question names related columns {primary} and {others}.",
        "remediation": "Review the source or select an available exposure." if limitation else (
            "Choose whether to analyse both, keep the first primary and the second "
            "secondary, or use one column only."
        ),
        "decision_context": decision_context,
    }


_ARRANGEMENT_AMBIGUOUS_PATTERNS = (
    re.compile(r"\b(?:either|whatever|up\s+to\s+you|you\s+decide|whichever|not\s+sure|maybe)\b", re.IGNORECASE),
    re.compile(r"\b(?:ok|okay|yes|yeah|yep|sure|fine|sounds\s+good|go\s+ahead)\s*[.!?]*$", re.IGNORECASE),
    re.compile(r"(?:都可以|都行|随便|你决定|你来定|无所谓|看你|不确定)"),
    re.compile(r"^(?:好|好的|行|可以|同意|确认|嗯)[。！!？?\s]*$"),
)
_EXCLUSIVE_EN = re.compile(r"\b(?:only|just|solely|exclusively)\b", re.IGNORECASE)
_EXCLUSIVE_ZH = re.compile(r"(?:仅|只|只要|只需|单用|单独)")


def match_roster_arrangement_chat_reply(
    message: str,
    *,
    primary: str,
    additional: Sequence[str] = (),
) -> str | None:
    """Strictly match an unambiguous EN/ZH chat reply to one arrangement option_id.

    Returns ``None`` on generic assent, hedging, multi-option replies, or
    unrecognized prose so an ambiguous answer records nothing.
    """

    text = re.sub(r"\s+", " ", str(message or "").strip())
    if not text:
        return None
    if any(pattern.search(text) for pattern in _ARRANGEMENT_AMBIGUOUS_PATTERNS):
        return None

    lowered = text.lower()
    first = str(primary or "").strip().lower()
    extras = [str(item or "").strip().lower() for item in additional if str(item or "").strip()]
    second = extras[0] if extras else ""

    matched: set[str] = set()

    # Option: primary_and_secondary
    if (
        re.search(
            r"\b(?:primary\s+and\s+secondary|first\s+(?:as\s+)?primary\b.*\bsecond(?:ary)?)\b",
            lowered,
        )
        or re.search(r"(?:一主一次|主要.{0,12}次要|前者为主|主分析.{0,12}次要)", text)
    ):
        matched.add("primary_and_secondary")

    # Option: analyse_both
    if (
        re.search(
            r"\b(?:analy[sz]e|run|include|keep|use|model|test)\s+both\b|\bboth\s+(?:together|separately|exposures|columns|variables|covariates)\b|^both$",
            lowered,
        )
        or re.search(r"(?:两者都|两个都|两列都|都分析|同时分析|一起分析|分别分析)", text)
    ):
        matched.add("analyse_both")

    # Option: use_first_only
    mentions_first_name = bool(first and re.search(rf"(?<![a-z0-9_]){re.escape(first)}(?![a-z0-9_])", lowered))
    mentions_second_name = bool(
        second and re.search(rf"(?<![a-z0-9_]){re.escape(second)}(?![a-z0-9_])", lowered)
    )
    has_exclusive = bool(_EXCLUSIVE_EN.search(lowered) or _EXCLUSIVE_ZH.search(text))

    if (
        re.search(
            r"\b(?:(?:use|analy[sz]e|keep|run)\s+)?(?:the\s+)?(?:first|primary)(?:\s+(?:one|column|exposure|covariate))?\s+only\b|\bonly\s+(?:use\s+|analy[sz]e\s+)?(?:the\s+)?(?:first|primary)\b",
            lowered,
        )
        or re.search(r"(?:仅|只)(?:使用|分析|保留|用)?(?:第?一列?|前者|主暴露|主要暴露)", text)
        or (has_exclusive and mentions_first_name and not mentions_second_name)
    ):
        matched.add("use_first_only")

    # Option: use_second_only
    if (
        re.search(
            r"\b(?:(?:use|analy[sz]e|keep|run)\s+)?(?:the\s+)?second(?:\s+(?:one|column|exposure|covariate))?\s+only\b|\bonly\s+(?:use\s+|analy[sz]e\s+)?(?:the\s+)?second\b",
            lowered,
        )
        or re.search(r"(?:仅|只)(?:使用|分析|保留|用)?(?:第?二列?|后者)", text)
        or (has_exclusive and mentions_second_name and not mentions_first_name)
    ):
        matched.add("use_second_only")

    # Reject disjunctions like "X or Y" unless cleanly unambiguous (already excluded if >1 matched).
    if len(matched) == 1 and (
        re.search(r"\bor\b", lowered) or ("或者" in text) or ("还是" in text)
    ):
        return None
    if len(matched) != 1:
        return None
    return next(iter(matched))


def _compile_roster_arrangement_decision(
    *,
    option_id: str,
    study: Mapping[str, Any],
    agent_plan: Mapping[str, Any],
    decision_card: Mapping[str, Any] | None,
    card_sha256: str | None,
) -> CompiledPlanDecision:
    if isinstance(decision_card, Mapping) and decision_card:
        expected_sha = str(decision_card.get("card_sha256") or "").strip()
        if card_sha256 and expected_sha and card_sha256 != expected_sha:
            raise PlanDecisionError(
                "plan_decision_card_mismatch",
                "The arrangement decision card is stale; refresh before applying.",
                details={
                    "decision_code": ROSTER_ARRANGEMENT_DECISION,
                    "expected_card_sha256": expected_sha,
                },
            )
    if option_id not in _ROSTER_ARRANGEMENT_CONFIRMATION_KEYS or (
        isinstance(decision_card, Mapping)
        and decision_card.get("limitation")
        and not any(
            option.get("option_id") == option_id for option in decision_card.get("options", ())
        )
    ):
        raise PlanDecisionError(
            "plan_decision_option_unknown",
            "The selected option is not available for this arrangement decision.",
            details={
                "decision_code": ROSTER_ARRANGEMENT_DECISION,
                "option_id": option_id,
            },
        )

    configuration = ScientificConfiguration.inspect(study)
    confirmations_update = {
        key: (opt == option_id)
        for opt, key in _ROSTER_ARRANGEMENT_CONFIRMATION_KEYS.items()
    }
    patch: Dict[str, Any] = {
        "confirmations": configuration.merge_confirmations(**confirmations_update),
    }

    role = str(
        (decision_card.get("role") if isinstance(decision_card, Mapping) else None)
        or "exposure"
    ).strip()
    primary_col = str(
        (decision_card.get("primary_column") if isinstance(decision_card, Mapping) else None)
        or ""
    ).strip()
    raw_add = (
        decision_card.get("additional_columns")
        if isinstance(decision_card, Mapping)
        else ()
    )
    additional_cols = [
        str(item or "").strip() for item in (raw_add or ()) if str(item or "").strip()
    ]
    second_col = additional_cols[0] if additional_cols else ""

    if option_id == "use_second_only" and second_col:
        if role == "covariate":
            existing_covs = [
                str(item or "").strip()
                for item in (study.get("covariates") or ())
                if str(item or "").strip() and str(item or "").strip() != primary_col
            ]
            if second_col not in existing_covs:
                existing_covs.append(second_col)
            execution = (
                dict(study.get("execution_concepts") or {})
                if isinstance(study.get("execution_concepts"), Mapping)
                else {}
            )
            execution["covariates"] = existing_covs
            patch["covariates"] = existing_covs
            patch["execution_concepts"] = execution
        else:
            execution = (
                dict(study.get("execution_concepts") or {})
                if isinstance(study.get("execution_concepts"), Mapping)
                else {}
            )
            execution["primary_exposure"] = second_col
            execution.pop("primary_exposure_aggregation", None)
            patch["primary_exposure"] = second_col
            patch["execution_concepts"] = execution
    elif option_id == "use_first_only" and role == "covariate" and additional_cols:
        drop_set = set(additional_cols)
        existing_covs = [
            str(item or "").strip()
            for item in (study.get("covariates") or ())
            if str(item or "").strip() and str(item or "").strip() not in drop_set
        ]
        execution = (
            dict(study.get("execution_concepts") or {})
            if isinstance(study.get("execution_concepts"), Mapping)
            else {}
        )
        execution["covariates"] = existing_covs
        patch["covariates"] = existing_covs
        patch["execution_concepts"] = execution

    labels = {
        "analyse_both": (
            f"Analyse both ({primary_col} and {', '.join(additional_cols)})"
            if primary_col and additional_cols
            else "Analyse both columns separately",
            f"已选择两者都分别分析（{primary_col} 与 {'、'.join(additional_cols)}）"
            if primary_col and additional_cols
            else "已选择两列分别分析",
        ),
        "primary_and_secondary": (
            f"Keep {primary_col} primary and {', '.join(additional_cols)} secondary"
            if primary_col and additional_cols
            else "Keep first primary and second secondary",
            f"已选择保留 {primary_col} 为主要、{'、'.join(additional_cols)} 为次要"
            if primary_col and additional_cols
            else "已选择一主一次安排",
        ),
        "use_first_only": (
            f"Use {primary_col} only" if primary_col else "Use the first column only",
            f"已选择仅使用 {primary_col}" if primary_col else "已选择仅使用第一列",
        ),
        "use_second_only": (
            f"Use {second_col} only" if second_col else "Use the second column only",
            f"已选择仅使用 {second_col}" if second_col else "已选择仅使用第二列",
        ),
    }
    label_en, label_zh = labels[option_id]
    return CompiledPlanDecision(
        patch=patch,
        display_label_en=label_en,
        display_label_zh=label_zh,
        next_action="replan",
    )


def recorded_roster_arrangement_decision(
    study: Mapping[str, Any],
    *,
    primary: str,
    additional: Sequence[str],
    source_run_id: str,
) -> Dict[str, Any] | None:
    """Project a recorded typed roster-arrangement confirmation for plan judgement."""

    confirmations = study.get("confirmations")
    if not isinstance(confirmations, Mapping):
        return None
    active = [
        opt
        for opt, key in _ROSTER_ARRANGEMENT_CONFIRMATION_KEYS.items()
        if confirmations.get(key) is True
    ]
    if len(active) != 1:
        return None
    chosen = active[0]
    first = str(primary or "").strip()
    extras = [str(item or "").strip() for item in additional if str(item or "").strip()]
    run_id = str(source_run_id or "").strip()
    if not first or not extras or not run_id:
        return None
    if chosen == "analyse_both":
        return {
            "schema_version": "easyicu.exposure-arrangement-decision/1",
            "source": "researcher_choice",
            "option": "analyse_both",
            "primary": first,
            "additional": extras,
            "source_run_id": run_id,
        }
    if chosen == "primary_and_secondary":
        return {
            "schema_version": "easyicu.exposure-arrangement-decision/1",
            "source": "researcher_choice",
            "option": "primary_and_secondary",
            "primary": first,
            "additional": extras,
            "source_run_id": run_id,
        }
    if chosen == "use_first_only":
        return {
            "schema_version": "easyicu.exposure-arrangement-decision/1",
            "source": "researcher_choice",
            "option": "only_primary",
            "primary": first,
            "additional": extras,
            "source_run_id": run_id,
        }
    if chosen == "use_second_only":
        second = extras[0]
        return {
            "schema_version": "easyicu.exposure-arrangement-decision/1",
            "source": "researcher_choice",
            "option": "only_primary",
            "primary": second,
            "additional": [first, *extras[1:]],
            "source_run_id": run_id,
        }
    return None


def extract_roster_arrangement_pair(
    payloads: Mapping[str, Any] | None = None,
    *,
    review_summary: Mapping[str, Any] | None = None,
) -> tuple[str, tuple[str, ...]] | None:
    """Recover ``(primary, additional)`` columns from a run's arrangement evidence."""

    def _pair(choice: Mapping[str, Any]) -> tuple[str, tuple[str, ...]] | None:
        primary = str(
            choice.get("primary_exposure")
            or choice.get("primary")
            or choice.get("primary_column")
            or ""
        ).strip()
        raw_add = (
            choice.get("additional_exposures")
            if choice.get("additional_exposures") is not None
            else (
                choice.get("additional")
                if choice.get("additional") is not None
                else choice.get("additional_columns")
            )
        )
        additional = tuple(
            dict.fromkeys(
                str(item or "").strip()
                for item in (raw_add or ())
                if str(item or "").strip() and str(item or "").strip() != primary
            )
        )
        return (primary, additional) if primary and additional else None

    if isinstance(payloads, Mapping):
        for key in ("question_requirements_review.json", "question_requirements.json"):
            qr = payloads.get(key)
            judged = qr.get("judged") if isinstance(qr, Mapping) else None
            if not isinstance(judged, Sequence) or isinstance(judged, (str, bytes)):
                continue
            for item in judged:
                if not isinstance(item, Mapping):
                    continue
                choice = item.get("exposure_choice")
                if isinstance(choice, Mapping):
                    found = _pair(choice)
                    if found is not None:
                        return found
        sci = payloads.get("scientific_plan_review.json")
        findings = sci.get("findings") if isinstance(sci, Mapping) else None
        if isinstance(findings, Sequence) and not isinstance(findings, (str, bytes)):
            for item in findings:
                if (
                    isinstance(item, Mapping)
                    and str(item.get("code") or "").strip() == ROSTER_ARRANGEMENT_DECISION
                ):
                    ctx = item.get("decision_context")
                    if isinstance(ctx, Mapping):
                        found = _pair(ctx)
                        if found is not None:
                            return found

    if isinstance(review_summary, Mapping):
        arr = review_summary.get("exposure_arrangement")
        if isinstance(arr, Mapping):
            found = _pair(arr)
            if found is not None:
                return found
        qr_val = review_summary.get("question_requirements")
        qr_rows = qr_val.get("items") if isinstance(qr_val, Mapping) else qr_val
        if isinstance(qr_rows, Sequence) and not isinstance(qr_rows, (str, bytes)):
            for row in qr_rows:
                if isinstance(row, Mapping) and isinstance(row.get("exposure_choice"), Mapping):
                    found = _pair(row["exposure_choice"])
                    if found is not None:
                        return found
    return None


def pending_roster_arrangement_card(
    study: Mapping[str, Any],
    payloads: Mapping[str, Any] | None = None,
    *,
    review_summary: Mapping[str, Any] | None = None,
) -> Dict[str, Any] | None:
    """Project an unresolved roster-arrangement question as an authorization card entry."""

    normalized_summary = review_summary
    if isinstance(review_summary, Mapping) and isinstance(
        review_summary.get("question_requirements"), Mapping
    ):
        qr_items = review_summary["question_requirements"].get("items")
        if isinstance(qr_items, Sequence) and not isinstance(qr_items, (str, bytes)):
            normalized_summary = {
                **dict(review_summary),
                "question_requirements": list(qr_items),
            }
    question = pending_roster_arrangement_question(
        study, payloads, review_summary=normalized_summary,
    )
    if question is None:
        return None
    return {**question, "requires_user_authorization": True}


def system_roster_confirmation(
    code: str, option: str, card: Mapping[str, Any] | None, digest: str | None,
) -> None:
    """Accept only the current exposure card's bound, non-narrowing default."""
    if (
        code != ROSTER_ARRANGEMENT_DECISION or not card or card.get("role") != "exposure"
        or not digest or not hmac.compare_digest(digest, str(card.get("card_sha256") or ""))
        or option not in {"primary_and_secondary", "analyse_both"}
        or option != card.get("recommended_option_id") or option != card.get("confirm_action")
        or not any(row.get("option_id") == option for row in card.get("options") or ())
    ):
        raise PlanDecisionError(
            "plan_decision_system_default_invalid", "Select the current recommended exposure arrangement.",
        )


def covariate_operationalization_stop_decision(
    study: Mapping[str, Any],
    *,
    code: str,
    exc: BaseException | None = None,
    details: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Build or extract the signed decision card for a covariate-operationalization stop."""

    if code not in {
        "web_covariate_operationalization_required",
        "web_covariate_operationalization_ambiguous",
    }:
        return None
    raw_details: Mapping[str, Any] | None = details if isinstance(details, Mapping) else None
    if raw_details is None and exc is not None:
        for candidate in (exc, getattr(exc, "__cause__", None), getattr(exc, "__context__", None)):
            exc_details = getattr(candidate, "details", None)
            if isinstance(exc_details, Mapping) and (
                isinstance(exc_details.get("decision_card"), Mapping)
                or exc_details.get("missing_operationalizations")
                or exc_details.get("colliding_covariates")
                or exc_details.get("unoperationalizable_primary_roles")
            ):
                raw_details = exc_details
                break
    if not isinstance(raw_details, Mapping):
        return None
    pending = pending_covariate_operationalization_question(
        study,
        {"quality_gate.json": {"gate": {
            "reason": code,
            "detail": {
                **raw_details,
                "decision_code": COVARIATE_OPERATIONALIZATION_DECISION,
            },
        }}},
    )
    return pending["decision_context"] if pending is not None else None


def covariate_operationalization_stop_result(wrapper_dir: Path) -> dict[str, Any] | None:
    """Return a persisted covariate-operationalization stop as a plan_decision_pending result."""

    try:
        manifest = json.loads(
            (wrapper_dir / "source_run_manifest.json").read_text(encoding="utf-8")
        )
        if not isinstance(manifest, dict) or manifest.get("status") != "plan_decision_pending":
            return None
        card = manifest.get("plan_decision")
        if (
            not isinstance(card, Mapping)
            or card.get("decision_code") != COVARIATE_OPERATIONALIZATION_DECISION
            or not card.get("card_sha256")
        ):
            return None
        gate = json.loads((wrapper_dir / "quality_gate.json").read_text(encoding="utf-8"))[
            "gate"
        ]
    except (OSError, ValueError, KeyError):
        return None
    return {
        "run_id": manifest["run_id"],
        "project_dir": str(wrapper_dir),
        "status": "plan_decision_pending",
        "gate": gate,
        "plan_decision": dict(card),
        "human_review_pending": False,
        "analysis_started": False,
        "uploads": 0,
    }


def pending_covariate_operationalization_card(
    study: Mapping[str, Any],
    payloads: Mapping[str, Any] | None,
) -> Dict[str, Any] | None:
    """Project an unresolved covariate-operationalization stop card as an authorization item."""

    question = pending_covariate_operationalization_question(study, payloads)
    if question is None and isinstance(payloads, Mapping):
        manifest = payloads.get("source_run_manifest.json")
        if (
            isinstance(manifest, Mapping)
            and manifest.get("status") == "plan_decision_pending"
            and isinstance(manifest.get("plan_decision"), Mapping)
            and manifest["plan_decision"].get("decision_code")
            == COVARIATE_OPERATIONALIZATION_DECISION
        ):
            question = pending_covariate_operationalization_question(
                study,
                {
                    **payloads,
                    "quality_gate.json": {
                        "gate": {
                            "reason": "web_covariate_operationalization_required",
                            "detail": {
                                "decision_code": COVARIATE_OPERATIONALIZATION_DECISION,
                                "decision_card": manifest["plan_decision"],
                            },
                        }
                    }
                },
            )
    if question is None:
        return None
    return {**question, "requires_user_authorization": True}


__all__ = [
    "AGENT_POST_BASELINE_LANDMARK_SPEC_ID",
    "COVARIATE_DROPPED_LIMITATION_KEY",
    "COVARIATE_OPERATIONALIZATION_CONFIRMED_KEY",
    "COVARIATE_OPERATIONALIZATION_DECISION",
    "CAPABILITY_GAP_CONFIRMATION_DECISION_CODE",
    "CAPABILITY_GAP_CONFIRMATION_KEY",
    "CapabilityGapConfirmationDecision",
    "CompiledAgentPlanConfiguration",
    "CompiledPlanDecision",
    "PlanDecisionError",
    "REPEATED_STAYS_SYSTEM_DEFAULT",
    "ROSTER_ARRANGEMENT_DECISION",
    "repeated_stays_planning_default",
    "agent_plan_configuration_available",
    "build_covariate_operationalization_decision_card",
    "build_roster_arrangement_options",
    "capability_gap_stop_decision",
    "capability_gap_stop_result",
    "compile_agent_plan_configuration",
    "compile_plan_decision",
    "covariate_operationalization_stop_decision",
    "covariate_operationalization_stop_result",
    "decision_is_resolved",
    "endpoint_decision_options",
    "extract_roster_arrangement_pair",
    "host_derived_covariate_bindings_for_card",
    "match_roster_arrangement_chat_reply",
    "pending_authorization_questions",
    "pending_covariate_operationalization_card",
    "pending_covariate_operationalization_question",
    "pending_roster_arrangement_card",
    "pending_roster_arrangement_question",
    "pending_capability_gap_decision",
    "landmark_unavailable_timing_question",
    "plan_decision_context",
    "proposed_adjustment_set",
    "recorded_roster_arrangement_decision",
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
